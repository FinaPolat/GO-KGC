#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
How much Text2KGBench's DBpedia-WebNLG test overlaps with the GO-KGC dataset: the reason it is
not used to evaluate GO-KGC (see README.md).

    python benchmarks/text2kgbench/webnlg_overlap.py \
        --webnlg ../Text2KGBench/data/dbpedia_webnlg --gokgc data/go-kgc/data

Counts the Text2KGBench test sentences that appear in a GO-KGC split (as a whole text or as
one of its sentences; lower case, punctuation ignored), and those whose gold triples are also
triples of GO-KGC's train split. Entities are written as DBpedia IDs in Text2KGBench
("Arion_(comicsCharacter)") and as text in GO-KGC ("Arion"), so the triple counts are lower
bounds.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def text_key(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def triple_key(*xs):
    return tuple(re.sub(r"[\W_]+", "", str(x).lower()) for x in xs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webnlg", required=True, help="Text2KGBench's data/dbpedia_webnlg folder")
    ap.add_argument("--gokgc", default="data/go-kgc/data", help="the GO-KGC release's data/ folder")
    a = ap.parse_args()

    where, train_triples = {}, set()
    for split in ("train", "dev", "test"):
        for line in open(Path(a.gokgc) / f"{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            for s in [r["input_text"]] + re.split(r"(?<=[.!?])\s+", r["input_text"]):
                where.setdefault(text_key(s), set()).add(split)
            if split == "train":
                train_triples |= {triple_key(t.get("subject"), t.get("relation"), t.get("object"))
                                  for t in r["triplets"]}

    n, seen, facts = 0, Counter(), Counter()
    for f in sorted(Path(a.webnlg).glob("ground_truth/*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            n += 1
            hit = where.get(text_key(r["sent"]), set())
            for split in hit:
                seen[split] += 1
            seen["any split"] += bool(hit)
            k = [triple_key(t["sub"], t["rel"], t["obj"]) in train_triples for t in r["triples"]]
            if k:
                facts["all gold triples in GO-KGC train"] += all(k)
                facts["at least one gold triple in GO-KGC train"] += any(k)
            facts["no overlap at all (text or triples)"] += not hit and not any(k)

    print(f"Text2KGBench DBpedia-WebNLG test sentences: {n}")
    for k in ("train", "dev", "test", "any split"):
        print(f"  sentence in GO-KGC {k}: {seen[k]} ({seen[k] / n:.0%})")
    for k, v in facts.items():
        print(f"  {k}: {v} ({v / n:.0%})")


if __name__ == "__main__":
    main()
