#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Turn GO-KGC's answers on the TekGen prompts into Text2KGBench system outputs, and write the
evaluation config for Text2KGBench's own run_eval.py.

    python benchmarks/text2kgbench/tekgen_to_t2k.py \
        --predictions predictions/Qwen3-8B-GO-KGC_tekgen/tekgen_test_predictions.jsonl \
        --tekgen ../Text2KGBench/data/wikidata_tekgen --schemas tekgen/schemas \
        --out tekgen/Qwen3-8B-GO-KGC

writes to --out:
    llm_responses/ont_<onto>_llm_responses.jsonl  one row per test sentence, in the format of
                         Text2KGBench's baselines: {"id", "response", "triples": [[s, r, o], ...]}
    eval_config.json     the config for run_eval.py (absolute paths; scores in eval_metrics/)
    conversion.md        how many answers were parsed, empty, cut off or missing, and how many
                         triples had a relation outside the ontology or a date reformatted

For every triple, the subject and object are the model's canonical values (pronouns and
other references resolved to the entity, as in GO-KGC's graphs); --anchors uses the words
in the text instead. The relation is mapped back from the prompt's camelCase name to
TekGen's label, with spaces as underscores as run_eval.py expects ("country of origin" ->
country_of_origin); a relation the ontology does not have is kept as the model wrote it,
so it counts as a relation hallucination. Dates of date relations are written as TekGen's
gold writes them, "08 May 1923" (a year alone as "01 January 1923"); --keep_dates leaves
them as the model wrote them. A sentence without a usable answer gets no triples, so it
scores 0 like any other miss (run_eval.py averages over all gold sentences).
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from go_kgc.pipeline import parse_extraction  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tekgen_oneshot import parse_t2k_line  # noqa: E402

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MONTH_NO = {m.lower(): i for i, m in enumerate(MONTHS, 1)}
MONTH_NO.update({m[:3].lower(): i for i, m in enumerate(MONTHS, 1)})
MONTH_RE = "|".join(sorted(MONTH_NO, key=len, reverse=True))


def tekgen_date(value):
    """'1923-05-08', '8 May 1923', 'May 8, 1923', '1923-05', 'May 1923', '1923' ->
    TekGen's '08 May 1923', '00 May 1923', '01 January 1923'; None if it is not a date."""
    v = value.strip().rstrip(".")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", v)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        return f"{d:02d} {MONTHS[mo - 1]} {y}" if 1 <= mo <= 12 else None
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", v)
    if m and 1 <= int(m[2]) <= 12:
        return f"00 {MONTHS[int(m[2]) - 1]} {m[1]}"
    m = re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_RE})\.?,?\s+(\d{{4}})", v, re.I)
    if m:
        return f"{int(m[1]):02d} {MONTHS[MONTH_NO[m[2].lower()] - 1]} {m[3]}"
    m = re.fullmatch(rf"({MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", v, re.I)
    if m:
        return f"{int(m[2]):02d} {MONTHS[MONTH_NO[m[1].lower()] - 1]} {m[3]}"
    m = re.fullmatch(rf"({MONTH_RE})\.?,?\s+(\d{{4}})", v, re.I)
    if m:
        return f"00 {MONTHS[MONTH_NO[m[1].lower()] - 1]} {m[2]}"
    m = re.fullmatch(r"(?:c\.\s*)?(\d{4})", v)
    if m:
        return f"01 January {m[1]}"
    return None


def text_of(x):
    return x.get("text", x.get("name", "")) if isinstance(x, dict) else ("" if x is None else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="+", default=[],
                    help="the inference client's predictions file(s) for the TekGen prompts")
    ap.add_argument("--oracle", action="store_true",
                    help="write the gold triples as the system output instead: the highest scores "
                         "run_eval.py can give (sentences without gold triples score 0, and some gold "
                         "relations are not in the ontology)")
    ap.add_argument("--tekgen", required=True, help="Text2KGBench's data/wikidata_tekgen folder")
    ap.add_argument("--schemas", required=True, help="the schemas/ folder written by tekgen_prompts.py")
    ap.add_argument("--out", required=True, help="output folder for this model")
    ap.add_argument("--split", choices=["test", "unseen"], default="test")
    ap.add_argument("--anchors", action="store_true", help="use the anchor words, not the canonical values")
    ap.add_argument("--keep_dates", action="store_true", help="do not rewrite dates in TekGen's format")
    ap.add_argument("--format", choices=["gokgc", "t2k"], default="gokgc",
                    help="the answers' format: GO-KGC's JSON (default), or Text2KGBench's "
                         "relation(subject,object) lines (tekgen_oneshot.py t2k); t2k answers are "
                         "taken as written, relations and dates unchanged")
    a = ap.parse_args()
    if not a.predictions and not a.oracle:
        ap.error("give --predictions, or --oracle")

    src, out = Path(a.tekgen).resolve(), Path(a.out).resolve()
    schemas = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in Path(a.schemas).glob("ont_*.json")}
    if not schemas:
        sys.exit(f"no schemas in {a.schemas}; run tekgen_prompts.py first")
    preds = {}
    for f in a.predictions:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if "prediction" in r:
                    preds[r["index"]] = r
    gt_dir = src / "ground_truth" if a.split == "test" else src / "unseen_sentences" / "ground_truth"

    c = Counter()
    (out / "llm_responses").mkdir(parents=True, exist_ok=True)
    (out / "eval_metrics").mkdir(parents=True, exist_ok=True)
    onto_list = []
    for oid, sch in sorted(schemas.items(), key=lambda kv: int(kv[0].split("_")[1])):
        rel_label = sch["relation_label"]
        date_rels = {r["name"] for r in sch["schema"]["relations"] if r["range"] == ["xsd:date"]}
        gfiles = sorted(gt_dir.glob(f"{oid}_*.jsonl"))
        if not gfiles:
            continue
        short = oid[len("ont_"):]                         # run_eval.py's ontology id, e.g. 1_movie
        onto_list.append(short)
        rows = []
        for gf in gfiles:
            for line in open(gf, encoding="utf-8"):
                if not line.strip():
                    continue
                grow = json.loads(line)
                sid = grow["id"]
                c["sentences"] += 1
                if a.oracle:
                    triples = [[x["sub"], x["rel"].replace(" ", "_"), x["obj"]] for x in grow["triples"]]
                    c["triples"] += len(triples)
                    rows.append({"id": sid, "response": "", "triples": triples})
                    continue
                p = preds.get(sid)
                triples, response = [], ""
                if p is None:
                    c["missing"] += 1
                else:
                    response = p["prediction"] or ""
                    if p.get("finish_reason") == "length":
                        c["cut off"] += 1
                    seen = set()
                    if a.format == "t2k":
                        lines = re.sub(r"<think>.*?</think>", "", response, flags=re.S).splitlines()
                        for line in lines:
                            tr = parse_t2k_line(line)
                            if tr is None:
                                if line.strip():
                                    c["lines not parsed"] += 1
                                continue
                            if tr[1].replace(" ", "_") not in {v.replace(" ", "_") for v in rel_label.values()}:
                                c["relations outside the ontology"] += 1
                            tr = (tr[0], tr[1].replace(" ", "_"), tr[2])
                            if tr not in seen:
                                seen.add(tr)
                                triples.append(list(tr))
                        if not triples:
                            # a model trained on GO-KGC's format may answer in its JSON anyway:
                            # take those triples as written (relation names unchanged)
                            ans = parse_extraction(response)
                            for t in (ans or {}).get("triplets", []) or []:
                                if not isinstance(t, dict):
                                    continue
                                s, rel, o = text_of(t.get("subject")), text_of(t.get("relation")), text_of(t.get("object"))
                                if s and rel and o:
                                    rel = rel_label.get(rel, rel).replace(" ", "_")
                                    tr = (s, rel, o)
                                    if tr not in seen:
                                        seen.add(tr)
                                        triples.append(list(tr))
                            if triples:
                                c["answers in GO-KGC JSON (read as such)"] += 1
                        if not triples:
                            c["no triples"] += 1
                        c["triples"] += len(triples)
                        rows.append({"id": sid, "response": response, "triples": triples})
                        continue
                    ans = parse_extraction(response)
                    if ans is None:
                        c["unparseable"] += 1
                    for t in (ans or {}).get("triplets", []) or []:
                        if not isinstance(t, dict):
                            continue
                        if a.anchors:
                            s = text_of(t.get("subject_grounding", {}).get("anchor_text"))
                            o = text_of(t.get("object_grounding", {}).get("anchor_text"))
                        else:
                            s, o = text_of(t.get("subject")), text_of(t.get("object"))
                        rel = text_of(t.get("relation"))
                        if not (s and rel and o):
                            c["incomplete triples"] += 1
                            continue
                        if rel in rel_label:
                            label = rel_label[rel]
                        else:
                            label = rel
                            c["relations outside the ontology"] += 1
                        if not a.keep_dates and (rel in date_rels or t.get("object_type") == "xsd:date"):
                            d = tekgen_date(o)
                            if d and d != o:
                                o = d
                                c["dates rewritten"] += 1
                        tr = (s, label.replace(" ", "_"), o)
                        if tr not in seen:
                            seen.add(tr)
                            triples.append(list(tr))
                    if not triples:
                        c["no triples"] += 1
                c["triples"] += len(triples)
                rows.append({"id": sid, "response": response, "triples": triples})
        with open(out / "llm_responses" / f"{oid}_llm_responses.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if not onto_list:
        sys.exit(f"no ground truth found in {gt_dir}")
    gt_pat = (f"{gt_dir}/ont_$$onto$$_ground_truth.jsonl" if a.split == "test"
              else f"{gt_dir}/ont_$$onto$$_unseen_ground_truth.jsonl")
    config = {"onto_list": onto_list,
              "path_patterns": {
                  "sys": f"{out}/llm_responses/ont_$$onto$$_llm_responses.jsonl",
                  "gt": gt_pat,
                  "onto": f"{src}/ontologies/$$onto$$_ontology.json",
                  "output": f"{out}/eval_metrics/ont_$$onto$$_llm_stats.jsonl"},
              "avg_out_file": f"{out}/eval_metrics/ont_llm_avg_stats.jsonl"}
    if a.split == "test":
        config["path_patterns"]["selected_ids"] = f"{src}/manually_verified_sentences/selected_ont_$$onto$$.txt"
    (out / "eval_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lines = ["# TekGen: GO-KGC answers -> Text2KGBench", "",
             ("Oracle: the gold triples. " if a.oracle else
              f"Predictions: {', '.join(f'`{p}`' for p in a.predictions)}. ") + "Subjects and objects: "
             f"{'anchor words' if a.anchors else 'canonical values'}; dates "
             f"{'as written by the model' if a.keep_dates else 'in TekGen format'}.", "",
             "| | Count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c.items()]
    (out / "conversion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(f"{k}: {v}" for k, v in c.items()))
    if c["missing"]:
        print(f"WARNING: {c['missing']} sentences have no prediction; they score 0", file=sys.stderr)
    print(f"-> {out}/llm_responses/, {out}/eval_config.json")


if __name__ == "__main__":
    main()