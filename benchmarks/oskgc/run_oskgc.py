#!/usr/bin/env python3
"""Run a model with OSKGC's joint-extraction prompt (github.com/HeraclesWang/OSKGC) on the OSKGC
test texts, through an OpenAI-compatible server, and write the answers in OSKGC's own format
(LLM_response/<model>/joint_<selection>_<model>/<category>.json), which oskgc_to_gokgc.py
converts for evaluation/evaluate.py.

    git clone https://github.com/HeraclesWang/OSKGC.git ../OSKGC
    python benchmarks/oskgc/run_oskgc.py --oskgc ../OSKGC \\
        --server_info server_registry/server_info_<JOB>.json --selection sbert \\
        --out baselines/OSKGC_answers/Qwen3-8B/joint_sbert_Qwen3-8B
    python benchmarks/oskgc/oskgc_to_gokgc.py --answers baselines/OSKGC_answers/Qwen3-8B/joint_sbert_Qwen3-8B \\
        --source data/go-kgc/data/test.jsonl --out baselines/OSKGC/Qwen3-8B_joint_sbert

The prompt, the example and the ontology are built by OSKGC's own code, imported from --oskgc
(utils/prompt_utils.py create_joint_prompt, utils/data_processing.py): the category's ontology
schema (entity types, relations, hierarchy) and one training example, the most similar by
SBERT (OSKGC's example/<category>.json, Rank_1; --selection sbert) or a random one with OSKGC's
seed per file (--selection random). The request is as OSKGC's local models get it: the system
message "You are an expert in natural language processing.", at most 256 new tokens, and the
model's own sampling settings. For Qwen3 models thinking is turned off, as for every model in
the GO-KGC evaluation (--thinking leaves the model's default).

Note on OSKGC's code: its joint extraction reads the SBERT examples only when example_selection
is "example"; the value "sbert" of its config.yaml falls through to random selection. This
script uses the SBERT examples for --selection sbert, which is what the published sbert runs
describe.
"""
import argparse
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SYSTEM = "You are an expert in natural language processing."


def server(a):
    if a.server_info:
        info = json.loads(Path(a.server_info).read_text())
        name = info.get("served_name") or info.get("served_model_name") or info.get("model")
        return f"http://{info['node']}:{info['port']}/v1", name
    if not (a.base_url and a.model):
        sys.exit("give --server_info, or --base_url and --model")
    b = a.base_url.rstrip("/")
    return (b if b.endswith("/v1") else b + "/v1"), a.model


def wait_for(base_url, minutes):
    import time
    import urllib.request
    end = time.time() + 60 * minutes
    while True:
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=10) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if time.time() > end:
            sys.exit(f"no answer from {base_url}/models after {minutes} minutes")
        time.sleep(20)


def prompts_for(osk, test_file, selection, limit, dp, pu):
    """(id, text, prompt) of one test file, built as OSKGC's joint/extraction.py builds them."""
    cat = test_file.stem
    train_file = osk / "benchmark/data/train" / test_file.name
    schema = dp.parse_ontology_schema(str(osk / "benchmark/ontology" / f"{cat}.json"))
    entries = ET.parse(test_file).getroot().find("entries").findall("entry")[: limit or None]
    out = []
    for entry in entries:
        eid, text = entry.attrib["id"], entry.find("text").text
        if selection == "sbert":
            train_id = dp.select_example_from_json(str(osk / "example" / f"{cat}.json"), eid)
            ex_text, ex_out = dp.get_train_data_by_id(str(train_file), train_id)
        else:
            random.seed(dp.get_seed_from_filename(test_file.name))
            train = [e for e in ET.parse(train_file).getroot().find("entries").findall("entry")
                     if "train" in e.attrib["id"]]
            ex = random.choice(train)
            ex_text = ex.find("text").text
            ex_out = ", ".join(
                f"[{t.find('sub').text.replace('_', ' ')}, {t.find('rel').text}, {t.find('obj').text.replace('_', ' ')}]:"
                f"({s.find('sub').text}, {s.find('rel').text}, {s.find('obj').text})"
                for t, s in zip(ex.find("triples").findall("triple"), ex.find("schemas").findall("schema")))
        out.append((eid, text, pu.create_joint_prompt(text, ex_text, ex_out, schema)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oskgc", required=True, help="the cloned OSKGC repository")
    ap.add_argument("--out", required=True, help="answer folder (one <category>.json per test file)")
    ap.add_argument("--selection", choices=["sbert", "random"], default="sbert")
    ap.add_argument("--server_info", help="server info file of serve_vllm.sh / serve_gguf.sh")
    ap.add_argument("--base_url", help="an OpenAI-compatible API, without --server_info")
    ap.add_argument("--model", help="the model name, with --base_url")
    ap.add_argument("--max_tokens", type=int, default=256, help="as OSKGC (default 256)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--categories", nargs="*", help="only these test files (e.g. 1_Airport)")
    ap.add_argument("--limit", type=int, help="only the first N texts per category (a test run)")
    ap.add_argument("--thinking", action="store_true", help="leave Qwen3's thinking at the model's default")
    ap.add_argument("--wait", type=int, default=60, metavar="MIN", help="wait up to MIN minutes for the server")
    a = ap.parse_args()

    osk = Path(a.oskgc).resolve()
    if not (osk / "utils" / "prompt_utils.py").exists():
        sys.exit(f"{osk} is not the OSKGC repository (no utils/prompt_utils.py)")
    sys.path.insert(0, str(osk))
    from utils import data_processing as dp, prompt_utils as pu   # OSKGC's own code
    from openai import OpenAI

    if a.server_info and not Path(a.server_info).exists():
        import time
        for _ in range(a.wait * 3):
            if Path(a.server_info).exists():
                break
            time.sleep(20)
    base_url, model = server(a)
    if a.wait:
        wait_for(base_url, a.wait)
    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    extra = {} if a.thinking else {"chat_template_kwargs": {"enable_thinking": False}}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((osk / "benchmark/data/test").glob("*.xml"))
    if a.categories:
        files = [f for f in files if f.stem in a.categories]

    def ask(prompt):
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=model, max_tokens=a.max_tokens, extra_body=extra or None,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                return r.choices[0].message.content or ""
            except Exception as e:                      # as OSKGC: three tries
                if attempt == 2:
                    print(f"request failed: {e}", file=sys.stderr)
                    return ""
                import time
                time.sleep(5 * (attempt + 1))

    total = 0
    for f in files:
        target = out / f"{f.stem}.json"
        if target.exists():
            continue                                    # finished earlier
        items = prompts_for(osk, f, a.selection, a.limit, dp, pu)
        answers = {}
        with ThreadPoolExecutor(a.concurrency) as ex:
            futs = {ex.submit(ask, p): (eid, text) for eid, text, p in items}
            for fu in as_completed(futs):
                answers[futs[fu][0]] = (futs[fu][1], fu.result())
        recs = [{"id": eid, "input_text": answers[eid][0], "response": answers[eid][1]} for eid, _, _ in items]
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(recs, ensure_ascii=False, indent=4), encoding="utf-8")
        tmp.rename(target)
        total += len(recs)
        print(f"{f.stem:28s} {len(recs):4d} texts", flush=True)
    print(f"{total} answers -> {out}")


if __name__ == "__main__":
    main()
