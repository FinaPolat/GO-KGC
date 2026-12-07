#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
How many of Text2KGBench's Wikidata-TekGen gold triples have a subject or object that does
not occur in their sentence.

    python benchmarks/text2kgbench/tekgen_gold_check.py --tekgen ../Text2KGBench/data/wikidata_tekgen
    python benchmarks/text2kgbench/tekgen_gold_check.py --tekgen ../Text2KGBench/data/wikidata_tekgen --examples 10 --out tekgen/gold_check.md

TekGen's sentences were paired with Wikidata triples automatically, so a gold triple is a
fact Wikidata has about the sentence's entities, which the sentence may or may not state:
"a video originally made in 1984 by Charlie Schmidt of his cat Fatso" has the gold triples
(Keyboard Cat, director, Charlie Schmidt) and (Keyboard Cat, cast member, Fatso the Cat).

A subject or object counts as occurring when it is a substring of the sentence after both are
lowercased and stripped of everything but letters and digits ("Bleach : Hell Verse" occurs in
"Bleach: Hell Verse (Japanese: ...)"). This is a check on the strings, not on the meaning:
an entity the sentence names differently (a pronoun, a short name, a date in other words)
counts as not occurring, although a reader would find it. Not occurring means that no system
can match the triple exactly by taking the words from the sentence. Reported for all test
sentences and for the manually verified ones, overall and per ontology.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def key(s):
    return re.sub(r"[\W_]+", "", str(s).lower())


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tekgen", required=True, help="Text2KGBench's data/wikidata_tekgen folder")
    ap.add_argument("--examples", type=int, default=5, help="examples to list per ontology (default 5)")
    ap.add_argument("--out", help="also write the report to this Markdown file")
    a = ap.parse_args()

    src = Path(a.tekgen)
    sent = {}
    for f in src.glob("test/ont_*_test.jsonl"):
        sent.update({r["id"]: r["sent"] for r in read_jsonl(f)})
    verified = set()
    for f in src.glob("manually_verified_sentences/*.txt"):
        verified |= {line.strip() for line in open(f, encoding="utf-8") if line.strip()}

    # counts[(onto, subset)] = [triples, subject missing, object missing, either, object a date]
    counts = defaultdict(lambda: [0, 0, 0, 0, 0])
    date = re.compile(r"\d\d \w* ?\d{3,4}")
    examples = defaultdict(list)
    for f in sorted(src.glob("ground_truth/ont_*_ground_truth.jsonl"), key=lambda p: int(p.name.split("_")[1])):
        onto = f.name[len("ont_"):-len("_ground_truth.jsonl")]
        for r in read_jsonl(f):
            s = key(sent.get(r["id"], ""))
            for t in r.get("triples", []):
                sub_out, obj_out = key(t["sub"]) not in s, key(t["obj"]) not in s
                for o in (onto, "all"):
                    for subset in ("all",) + (("verified",) if r["id"] in verified else ()):
                        c = counts[(o, subset)]
                        c[0] += 1
                        c[1] += sub_out
                        c[2] += obj_out
                        c[3] += sub_out or obj_out
                        c[4] += obj_out and bool(date.fullmatch(t["obj"].strip()))
                if (sub_out or obj_out) and r["id"] in verified and len(examples[onto]) < a.examples:
                    examples[onto].append((sent.get(r["id"], ""), t, sub_out, obj_out))
    if not counts:
        raise SystemExit(f"no ground truth under {src}")

    def pct(x, n):
        return f"{x} ({100 * x / n:.0f}%)" if n else "--"

    L = ["# Text2KGBench Wikidata-TekGen: gold triples not found in their sentence", "",
         "A subject or object is found when it is a substring of the sentence, both lowercased and "
         "with only letters and digits kept; see the script's description for what this check can "
         "and cannot tell.", "",
         "Wikidata writes dates as day month year ('20 July 2001', '00 June 1962' for a month, "
         "'01 January 2010' for a year), so a date object is found only if the sentence writes it "
         "the same way; the last column counts the objects not found that are such dates.", "",
         "| Ontology | Sentences | Gold triples | Subject not found | Object not found | Either not found "
         "| Object not found, a date |",
         "|---|---|---|---|---|---|---|"]
    ontos = sorted({o for o, _ in counts if o != "all"}, key=lambda o: int(o.split("_")[0])) + ["all"]
    for subset, title in (("all", "all test sentences"), ("verified", "manually verified sentences")):
        for o in ontos:
            n, s, ob, e, d = counts[(o, subset)]
            name = f"**all**" if o == "all" else o
            L.append(f"| {name} | {title} | {n} | {pct(s, n)} | {pct(ob, n)} | {pct(e, n)} | {pct(d, n)} |")
    L += ["", "## Examples (manually verified sentences)", ""]
    for o in ontos[:-1]:
        for sentence, t, so, oo in examples[o]:
            miss = " and ".join(x for x, m in (("subject", so), ("object", oo)) if m)
            L.append(f"- **{o}**: ({t['sub']}, {t['rel']}, {t['obj']}), {miss} not found in: *{sentence}*")
    text = "\n".join(L) + "\n"
    n, s, ob, e, d = counts[("all", "all")]
    nv, sv, obv, ev, dv = counts[("all", "verified")]
    print(f"all test sentences: {n} gold triples; subject not found {100 * s / n:.0f}%, object {100 * ob / n:.0f}%, "
          f"either {100 * e / n:.0f}% (objects not found that are dates: {100 * d / n:.0f}%)")
    if nv:
        print(f"manually verified:  {nv} gold triples; subject not found {100 * sv / nv:.0f}%, "
              f"object {100 * obv / nv:.0f}%, either {100 * ev / nv:.0f}% (dates: {100 * dv / nv:.0f}%)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
