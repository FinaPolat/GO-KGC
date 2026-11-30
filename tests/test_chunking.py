"""Round-trip test of go_kgc.chunking on annotated data.

    python tests/test_chunking.py dev_annotated_final.jsonl [--window 2 --stride 1]

1. Sentence splitting: how many gold anchors a sentence break cuts, with Punkt
   alone and with the repair rules.
2. Synthetic documents: the texts of each category are joined into one document.
   Each chunk "predicts" the gold triplets of the texts that lie inside it, with
   occurrences counted in the chunk text, the way the model counts them. After
   grounding and merging, every gold triplet must come back with its gold
   document spans, and no triplet may be duplicated.
"""
import argparse
import collections
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_kgc.anchor_checks import occurrences
from go_kgc.chunking import ROLES, Chunker, ground_triplets, merge_triplets, triple_key


def cut_anchors(records, split):
    n = 0
    for r in records:
        sents = split(r["input_text"])
        for a in r["anchors"]:
            for s, e in a["span"]:
                n += not any(ss <= s and e <= ee for ss, ee in sents)
    return n


def as_chunk_prediction(t, offset, chunk):
    """Gold triplet (document spans) -> model-style output for this chunk."""
    p = copy.deepcopy(t)
    for role in ROLES:
        g = p[f"{role}_grounding"]
        s, e = g["span"][0]
        first = g["anchor_text"].split(" ... ")[0]
        local = [s - chunk.start, s - chunk.start + len(first)]
        g["occurrence"] = occurrences(chunk.text, first).index(local) + 1
        g.pop("span")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    records = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    chunker = Chunker(args.window, args.stride)

    punkt = lambda t: list(chunker._punkt.span_tokenize(t))
    print(f"[1] gold anchors cut by a sentence break: Punkt {cut_anchors(records, punkt)}, "
          f"with repairs {cut_anchors(records, chunker.sentences)}")

    by_cat = collections.defaultdict(list)
    for r in records:
        by_cat[r["index"].rsplit("_", 2)[0]].append(r)

    c = collections.Counter()
    failures = []
    for cat, recs in by_cat.items():
        doc, placed = "", []                       # (record, offset)
        for r in recs:
            doc += (" " if doc else "")
            placed.append((r, len(doc)))
            doc += r["input_text"]
        gold = []
        for r, off in placed:
            for t in r["triplets"]:
                t = copy.deepcopy(t)
                for role in ROLES:
                    g = t[f"{role}_grounding"]
                    g["span"] = [[s + off, e + off] for s, e in g["span"]]
                gold.append((t, r, off))

        chunks = chunker.chunks(doc)
        assert all(doc[ch.start:ch.end] == ch.text for ch in chunks)
        results, covered = [], set()
        for ch in chunks:
            preds = []
            for t, r, off in gold:
                if ch.start <= off and off + len(r["input_text"]) <= ch.end:
                    preds.append(as_chunk_prediction(t, off, ch))
                    covered.add(r["index"])
            grounded, issues = ground_triplets(ch, preds)
            c["ground_issues"] += len(issues)
            results.append((ch, grounded))
        merged, _ = merge_triplets(results)
        c["documents"] += 1
        c["chunks"] += len(chunks)
        c["doc_chars_max"] = max(c["doc_chars_max"], len(doc))

        by_key = {triple_key(m): m for m in merged}
        c["merged_triplets"] += len(merged)
        c["distinct_gold_keys"] += len({triple_key(t) for t, r, _ in gold if r["index"] in covered})
        for t, r, off in gold:
            if r["index"] not in covered:
                c["gold_in_no_window"] += 1
                continue
            c["gold_checked"] += 1
            m = by_key.get(triple_key(t))
            want = {f"{role}_span": t[f"{role}_grounding"]["span"] for role in ROLES}
            if m and any(all(x[k] == v for k, v in want.items()) for x in m["mentions"]):
                c["gold_spans_recovered"] += 1
            else:
                failures.append((r["index"], t["subject"], t["relation"], t["object"]))

    print(f"[2] window={args.window} stride={args.stride}: {dict(c)}")
    for f in failures[:10]:
        print("    not recovered:", f)
    ok = (c["gold_spans_recovered"] == c["gold_checked"] and c["ground_issues"] == 0
          and c["merged_triplets"] == c["distinct_gold_keys"])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
