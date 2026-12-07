#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Run AEVS (Anchor-Extraction-Verification-Supplement, github.com/yyz-nbt/AEVS) on the GO-KGC
test texts, one category at a time with the category's relations as AEVS's schema, and write
its triples as predictions that evaluation/evaluate.py scores like GO-KGC's.

    git clone https://github.com/yyz-nbt/AEVS.git ../AEVS
    python benchmarks/aevs/run_aevs.py --aevs ../AEVS \
        --server_info server_registry/server_info_<JOB>.json \
        --source data/go-kgc/data/test.jsonl --out baselines/AEVS_Qwen3-8B
    python evaluation/evaluate.py --predictions baselines/AEVS_Qwen3-8B/test_predictions.jsonl \
        --source data/go-kgc/data/test.jsonl --output_dir results/AEVS_Qwen3-8B/independent_test

The model: --server_info (a server started with serving/vllm/serve_vllm.sh or
serving/llamacpp/serve_gguf.sh; served at http://<node>:<port>/v1) or --base_url and --model
(any OpenAI-compatible API; the key from OPENAI_API_KEY). AEVS's code is used as it is,
imported from --aevs; this script only feeds it and collects what it writes:

  - input: per category, the category's test texts, one per line, and a schema CSV with one
    row per relation of the category's ontology (the relations GO-KGC's prompt gets). AEVS's
    schema is a list of relations with a definition; the definition is AEVS's own WebNLG one
    when it has the relation (schemas/webnlg_schema.csv), otherwise written from the name, and
    either way followed by the relation's domain and range, which GO-KGC's prompt also has.
  - settings: AEVS's defaults (temperature 0.3, max 2,000 tokens, deduplication threshold 0.9,
    with the schema). For Qwen3 models, thinking is turned off in every request (as for
    GO-KGC and the base models); --thinking leaves the model's default.
  - output: AEVS's verified triples (stage 3). Their anchor words come from AEVS's grounded
    extraction (stage 2) of the same triple. AEVS predicts no types, so subject_type and
    object_type are empty: typing and structural similarity are not comparable, triples,
    anchors and schema conformance of the relations are.

Categories run in parallel (--workers); a category whose AEVS run finished is skipped when the
script runs again. Every category's AEVS output and log are kept in <out>/runs/<category>/.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import textwrap
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUNNER = textwrap.dedent('''
    import json, os, sys
    sys.path.insert(0, os.environ["AEVS_DIR"])
    import llm_utils
    if os.environ.get("AEVS_NO_THINKING") == "1":
        _chat = llm_utils.LLMClient.chat
        def chat(self, messages, json_mode=True, max_tokens=None, temperature=None):
            # the same request as AEVS's, plus Qwen3's switch for thinking
            kwargs = {"model": self.config.model, "messages": messages,
                      "temperature": temperature or self.config.temperature,
                      "max_tokens": max_tokens or self.config.max_tokens,
                      "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                r = self.client.chat.completions.create(**kwargs)
                return r.choices[0].message.content
            except Exception as e:
                raise RuntimeError(f"API call failed: {e}")
        llm_utils.LLMClient.chat = chat
    from config import PathConfig
    from pipeline import AEVSPipeline, PipelineConfig
    paths = PathConfig(input_file="input.txt", schema_file="schema.csv", output_dir="aevs_out",
                       experiment_name="")
    stats = AEVSPipeline(paths, PipelineConfig(use_schema=True, dedup_threshold=0.9,
                                               save_intermediate=True)).run()
    json.dump({**stats, "output_dir": paths.output_dir, "prefix": paths.file_prefix},
              open("done.json", "w"))
''')


def words(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.replace("_", " "))
    return s.lower()


def definition(rel, aevs_defs):
    dom = "|".join(rel["domain"]) or "Thing"
    rng = "|".join(rel["range"]) or "Thing"
    base = aevs_defs.get(rel["name"]) or f"The {words(rel['name'])} of the subject entity is the object."
    return f"{base} (domain: {dom}; range: {rng})"


def server(a):
    if a.server_info:
        info = json.loads(Path(a.server_info).read_text())
        name = info.get("served_name") or info.get("served_model_name") or info.get("model")
        return f"http://{info['node']}:{info['port']}", name
    if not (a.base_url and a.model):
        sys.exit("give --server_info, or --base_url and --model")
    return a.base_url, a.model


def wait_for(base_url, minutes):
    """Wait until the server answers /v1/models (a vLLM server needs a few minutes to load)."""
    import time
    import urllib.request
    url = base_url.rstrip("/") + ("/models" if base_url.rstrip("/").endswith("/v1") else "/v1/models")
    end = time.time() + 60 * minutes
    while True:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if time.time() > end:
            sys.exit(f"no answer from {url} after {minutes} minutes")
        time.sleep(20)


def run_category(cat, texts, schema_rows, a, base_url, model, aevs_dir):
    wd = Path(a.out) / "runs" / cat
    if (wd / "done.json").exists():
        return cat, "skipped (done)"
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "input.txt").write_text("\n".join(t.replace("\n", " ") for t in texts) + "\n", encoding="utf-8")
    with open(wd / "schema.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(schema_rows)
    (wd / "aevs_runner.py").write_text(RUNNER, encoding="utf-8")
    env = {**os.environ, "AEVS_DIR": str(aevs_dir), "OPENAI_BASE_URL": base_url, "OPENAI_MODEL": model,
           "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "EMPTY"),
           "AEVS_NO_THINKING": "0" if a.thinking else "1"}
    with open(wd / "aevs.log", "w", encoding="utf-8") as log:
        p = subprocess.run([sys.executable, "aevs_runner.py"], cwd=wd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return cat, "ok" if p.returncode == 0 and (wd / "done.json").exists() else f"FAILED (see {wd / 'aevs.log'})"


def collect(cat, indices, wd):
    """AEVS's stage-3 triples of one category, with stage-2 anchors, in GO-KGC's answer format."""
    done = json.loads((wd / "done.json").read_text())
    outdir = wd / done["output_dir"]
    s3 = json.loads((outdir / f"{done['prefix']}stage3_verified.json").read_text())
    s2p = outdir / f"{done['prefix']}stage2_extraction.json"
    s2 = json.loads(s2p.read_text()) if s2p.exists() else [{}] * len(s3)
    if len(s3) != len(indices):
        raise SystemExit(f"{cat}: AEVS returned {len(s3)} results for {len(indices)} texts")
    rows = []
    for idx, v, ex in zip(indices, s3, s2):
        ground = {}
        for t in ex.get("triplets", []) or []:
            key = (t.get("subject"), t.get("relation"), t.get("object"))
            ground.setdefault(key, t)
        triplets, anchors = [], {}
        for t in v.get("triplets", []):
            g = ground.get((t["subject"], t["relation"], t["object"]), {})

            def anchor(role, kind):
                gi = g.get(f"{role}_grounding") or {}
                text = gi.get("anchor_text") or gi.get("text") or t[role]
                anchors[(text, kind)] = {"anchor_text": text, "anchor_type": kind}
                return {"anchor_text": text, "anchor_type": kind}
            obj_kind = "literal" if re.fullmatch(r"[\d.,\-+ ]+|\d{4}(-\d\d){0,2}", t["object"].strip()) else "entity"
            triplets.append({"subject_grounding": anchor("subject", "entity"), "subject": t["subject"],
                             "subject_type": "",
                             "relation_grounding": anchor("relation", "relation"), "relation": t["relation"],
                             "object_grounding": anchor("object", obj_kind), "object": t["object"],
                             "object_type": ""})
        rows.append({"index": idx, "category": cat,
                     "prediction": json.dumps({"anchors": list(anchors.values()), "triplets": triplets},
                                              ensure_ascii=False),
                     "finish_reason": "stop" if v.get("success", True) else "error", "model": "AEVS"})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aevs", required=True, help="the cloned AEVS repository")
    ap.add_argument("--source", default="data/go-kgc/data/test.jsonl", help="GO-KGC texts with their ontology")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--server_info", help="server info file of serve_vllm.sh / serve_gguf.sh")
    ap.add_argument("--base_url", help="an OpenAI-compatible API, without --server_info")
    ap.add_argument("--model", help="the model name, with --base_url")
    ap.add_argument("--workers", type=int, default=8, help="categories run at the same time (default 8)")
    ap.add_argument("--categories", nargs="*", help="only these categories")
    ap.add_argument("--limit", type=int, help="only the first N texts per category (a test run)")
    ap.add_argument("--thinking", action="store_true", help="leave Qwen3's thinking at the model's default")
    ap.add_argument("--wait", type=int, default=60, metavar="MIN",
                    help="wait up to MIN minutes for the server to answer (default 60; 0: do not wait)")
    a = ap.parse_args()

    aevs_dir = Path(a.aevs).resolve()
    if not (aevs_dir / "pipeline.py").exists():
        sys.exit(f"{aevs_dir} is not the AEVS repository (no pipeline.py)")
    aevs_defs = {}
    wf = aevs_dir / "schemas" / "webnlg_schema.csv"
    if wf.exists():
        aevs_defs = {r[0]: r[1] for r in csv.reader(open(wf, encoding="utf-8")) if len(r) >= 2}
    if a.server_info and not Path(a.server_info).exists():
        import time
        for _ in range(a.wait * 3):            # serve_vllm.sh writes it when the job starts
            if Path(a.server_info).exists():
                break
            time.sleep(20)
    base_url, model = server(a)
    if a.wait:
        wait_for(base_url, a.wait)

    by_cat, rels = defaultdict(list), {}
    for line in open(a.source, encoding="utf-8"):
        r = json.loads(line)
        cat = r["ontology"]["category"]
        if a.categories and cat not in a.categories:
            continue
        by_cat[cat].append((r["index"], r["input_text"]))
        rels[cat] = r["ontology"]["relations"]
    if a.limit:
        by_cat = {c: v[:a.limit] for c, v in by_cat.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    schema_rows = {c: [[x["name"], definition(x, aevs_defs)] for x in rels[c]] for c in by_cat}
    n_def = sum(x["name"] in aevs_defs for c in rels for x in rels[c])
    print(f"{sum(len(v) for v in by_cat.values())} texts in {len(by_cat)} categories; model {model} at "
          f"{base_url}; {n_def} of {sum(len(v) for v in rels.values())} relation definitions from AEVS")

    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_category, c, [t for _, t in v], schema_rows[c], a, base_url, model, aevs_dir)
                for c, v in sorted(by_cat.items())]
        status = dict(f.result() for f in futs)
    failed = [c for c, s in status.items() if s.startswith("FAILED")]
    for c in failed:
        print(f"{c}: {status[c]}", file=sys.stderr)

    rows = []
    for c, v in sorted(by_cat.items()):
        if c not in failed:
            rows += collect(c, [i for i, _ in v], out / "runs" / c)
    pf = out / "test_predictions.jsonl"
    with open(pf, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} predictions -> {pf}" + (f"; {len(failed)} categories failed: run again" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
