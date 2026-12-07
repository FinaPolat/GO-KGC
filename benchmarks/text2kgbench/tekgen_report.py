#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Tabulate Text2KGBench scores (run_eval.py's ont_llm_avg_stats.jsonl) next to the benchmark's
own baselines.

    python benchmarks/text2kgbench/tekgen_report.py \
        --system "GO-KGC 8B"=tekgen/Qwen3-8B-GO-KGC \
        --system "GO-KGC 8B Q4_K_M"=tekgen/Qwen3-8B-GO-KGC-Q4_K_M \
        --tekgen ../Text2KGBench/data/wikidata_tekgen --out tekgen/results.md

For every system: the averages over all test sentences (run_eval.py's "global": the mean of
the ten ontologies' means) and over the manually verified sentences (the mean of the ten
ontologies' "selected_test_cases" means), and the same per ontology. --tekgen adds the
baselines that Text2KGBench ships (Vicuna-13B, Alpaca-LoRA-13B) from their own score files.
Scores in %; P, R, F1 and ontology conformance (OC): higher is better; subject, relation and
object hallucination (SH, RH, OH): lower is better.
"""
import argparse
import json
import sys
from pathlib import Path

KEYS = [("avg_f1", "F1"), ("avg_precision", "P"), ("avg_recall", "R"), ("avg_onto_conf", "OC"),
        ("avg_sub_halluc", "SH"), ("avg_rel_halluc", "RH"), ("avg_obj_halluc", "OH")]


def load(avg_file):
    """{(onto or "global", type): {metric: value}} from an avg stats file. run_eval.py appends,
    so a file that was written twice holds two runs: keep the last value of each key."""
    out = {}
    for line in open(avg_file, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[(r.get("onto", r.get("id")), r["type"])] = {k: float(r[k]) for k, _ in KEYS if k in r}
    alls = [v for (o, t), v in out.items() if t == "all_test_cases"]
    if ("global", "global") not in out and alls:   # older files (Alpaca-LoRA-13B) have no global line
        out[("global", "global")] = {k: sum(v[k] for v in alls) / len(alls) for k, _ in KEYS}
    sel = [v for (o, t), v in out.items() if t == "selected_test_cases"]
    if sel:   # run_eval.py reports no global average for the verified sentences: take the mean
        out[("global", "selected")] = {k: sum(v[k] for v in sel) / len(sel) for k, _ in KEYS}
    return out


def find_avg(path):
    p = Path(path)
    if p.is_file():
        return p
    cands = sorted(p.glob("eval_metrics/*avg*.jsonl")) + sorted(p.glob("*avg*.jsonl"))
    if not cands:
        sys.exit(f"no ont_llm_avg_stats file under {path}; run run_eval.py first")
    return cands[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", default=[], metavar="NAME=PATH",
                    help="a system's output folder (or its avg stats file); repeat for several")
    ap.add_argument("--tekgen", help="Text2KGBench's data/wikidata_tekgen folder, to add its baselines")
    ap.add_argument("--out", help="also write the tables to this Markdown file")
    a = ap.parse_args()

    systems = []
    if a.tekgen:
        b = Path(a.tekgen) / "baselines"
        for name in ("Vicuna-13B", "Alpaca-LoRA-13B"):
            f = sorted((b / name / "eval_metrics").glob("*avg*.jsonl"))
            if f:
                systems.append((f"{name} (Text2KGBench)", load(f[-1])))
    for s in a.system:
        name, _, path = s.partition("=")
        systems.append((name, load(find_avg(path))))
    if not systems:
        sys.exit("give at least one --system or --tekgen")

    def table(key, title):
        L = [f"### {title}", "", "| System | " + " | ".join(h for _, h in KEYS) + " |",
             "|---|" + "---|" * len(KEYS)]
        for name, sc in systems:
            v = sc.get(key)
            L.append(f"| {name} | " + " | ".join("--" if not v or k not in v else f"{100 * v[k]:.0f}"
                                                for k, _ in KEYS) + " |")
        return L + [""]

    L = ["# Text2KGBench, Wikidata-TekGen (test)", "",
         "Scores in %. P, R, F1, OC: higher is better; SH, RH, OH (hallucination): lower is better. "
         "Averages of the ontologies' per-sentence means, as run_eval.py reports them.", ""]
    L += table(("global", "global"), "All test sentences")
    L += table(("global", "selected"), "Manually verified sentences")
    ontos = sorted({o for _, sc in systems for (o, t) in sc if t == "all_test_cases"},
                   key=lambda o: int(o.split("_")[0]))
    L += ["### F1 per ontology, all test sentences", "",
          "| System | " + " | ".join(ontos) + " |", "|---|" + "---|" * len(ontos)]
    for name, sc in systems:
        L.append(f"| {name} | " + " | ".join(
            f"{100 * sc[(o, 'all_test_cases')]['avg_f1']:.0f}" if (o, "all_test_cases") in sc else "--"
            for o in ontos) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
