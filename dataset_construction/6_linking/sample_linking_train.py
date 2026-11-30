"""Sample a smaller linking training set that keeps all difficult cases.

Linking file:    train_linking_messages.jsonl from compile_linking_prompts.py
Candidates file: candidates_train_full.jsonl from generate_wikipedia_candidates.py
                 (gives gold_rank, is_coreferent and search_failed per mention).
                 Rows are matched on index + span (= mention_id).

Selection, in this order:
  1. none_target   every row whose answer is "None of the candidates" (label_type
                   nil_entity or gold_not_retrieved, incl. rows without candidates)
  2. ambiguous     every row whose gold page is not Wikipedia's first search result, so
                   the name alone points to the wrong page (gold_rank > 1). With
                   --descriptions, disambiguation pages are skipped when finding the first
                   result, as in the prompts.
  3. coreferent    only with --keep_coreferent: every row whose mention differs from the
                   entity name ("it" -> AIDAstella). Off by default: the linking prompt
                   already gives the resolved name, so these are rarely harder to link.
  4. regular       the rest, drawn at random (--seed) until --target rows are reached, with
                   at most --max_per_entity rows per gold entity (counting the rows already
                   chosen above), so frequent entities like countries do not dominate. If
                   the cap leaves too few rows, the remainder is filled without the cap.

The selected rows are written unchanged, in their original order, plus a
"sample_reason" field. A report goes to reports/<output stem>_report.txt and .json in
the output folder.

Only sample the training split: keep dev and test complete, with their real distribution.

Usage:
  python dataset_construction/6_linking/sample_linking_train.py \
      --linking      build/prompts/linking/train.jsonl \
      --candidates   data/go-kgc/candidates/candidates_train.jsonl \
      --descriptions data/go-kgc/kb/entities.json \
      --output       build/prompts/linking/train_sampled.jsonl \
      --target 3000
"""

import argparse
import collections
import json
from pathlib import Path
import os
import random

NONE_ANSWER = "None of the candidates"



def read_descriptions(path):
    """Candidate descriptions by page ID, from cand_descriptions_wp.json or the released
    kb/entities.json (title, long_description, sameAs, is_disambiguation): both are read with
    the pipeline's loader into the same fields (wikipedia_title, short_description,
    wikipedia_summary, wikidata_id, disambiguation)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # the go-kgc repository
    from go_kgc.candidates import DictionarySource
    return DictionarySource.__new__(DictionarySource)._read(str(path))

def read_jsonl_file(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return f"Wrote {len(rows)} rows to {path}"


def mention_key(index, span) -> str:
    """Same as mention_id in compile_linking_prompts.py: <index>@<start>-<end>."""
    return f"{index}@{'_'.join(f'{s}-{e}' for s, e in span)}"


def first_result_rank(cand_row: dict, descs: dict | None):
    """Rank (1-based) of the gold page among the search results, skipping disambiguation
    pages when descriptions are given; None if the gold page is not among them."""
    gold = cand_row.get("gold_pageid")
    if gold is None:
        return None
    rank = 0
    for c in cand_row.get("candidates", []):
        d = descs.get(str(c)) if descs is not None else None
        if descs is not None and (d is None or d.get("disambiguation")):
            continue
        rank += 1
        if str(c) == str(gold):
            return rank
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--linking", required=True, help="train_linking_messages.jsonl")
    ap.add_argument("--candidates", required=True, help="candidates_train_full.jsonl")
    ap.add_argument("--descriptions", default=None,
                    help="cand_descriptions_wp.json: skip disambiguation pages when deciding "
                         "whether the gold page is the first search result (recommended)")
    ap.add_argument("--output", required=True, help="Sampled linking file")
    ap.add_argument("--target", type=int, default=7000, help="Number of rows to keep")
    ap.add_argument("--max_per_entity", type=int, default=3,
                    help="Max rows per gold entity when filling with regular rows")
    ap.add_argument("--keep_coreferent", action="store_true",
                    help="Also keep every coreferent mention (off by default)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--report", default=None,
                    help="Path stem of the report files (default: <output folder>/reports/<output stem>_report)")
    args = ap.parse_args()
    if args.report is None:
        out_dir, out_name = os.path.split(os.path.splitext(args.output)[0])
        args.report = os.path.join(out_dir, "reports", out_name + "_report")

    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    for k, v in vars(args).items():
        log(f"{k}: {v}")

    rows = read_jsonl_file(args.linking)
    cands = {mention_key(c["index"], c["span"]): c for c in read_jsonl_file(args.candidates)}
    descs = None
    if args.descriptions:
        descs = read_descriptions(args.descriptions)
    log(f"Linking rows: {len(rows)} | candidate rows: {len(cands)}"
        + (f" | descriptions: {len(descs)}" if descs is not None else ""))

    # ---- classify every row
    unmatched = []
    reason = {}          # row position -> bucket
    is_coref = {}
    for i, r in enumerate(rows):
        c = cands.get(r["mention_id"])
        if c is None:
            unmatched.append(r["mention_id"])
        is_coref[i] = bool(c and c.get("is_coreferent"))
        if r["completion"] == NONE_ANSWER:
            reason[i] = "none_target"
        elif c is not None and (first_result_rank(c, descs) or 0) > 1:
            reason[i] = "ambiguous"
        elif args.keep_coreferent and is_coref[i]:
            reason[i] = "coreferent"
        else:
            reason[i] = "regular"
    if unmatched:
        log(f"Warning: {len(unmatched)} linking rows have no row in the candidates file "
            f"(treated as regular unless their answer is None), e.g. {unmatched[:5]}")

    available = collections.Counter(reason.values())
    entity = lambda i: rows[i].get("gold_pageid") or f"NIL:{rows[i]['mention_id']}"

    # ---- 1-3: keep all difficult rows
    chosen = [i for i in range(len(rows)) if reason[i] != "regular"]
    per_entity = collections.Counter(entity(i) for i in chosen)
    if len(chosen) > args.target:
        log(f"Note: {len(chosen)} difficult rows already exceed --target {args.target}; "
            f"all of them are kept and no regular rows are added")

    # ---- 4: fill with regular rows, capped per entity
    regular = [i for i in range(len(rows)) if reason[i] == "regular"]
    random.Random(args.seed).shuffle(regular)
    need = max(0, args.target - len(chosen))
    picked, rest = [], []
    for i in regular:
        if len(picked) == need:
            break
        if per_entity[entity(i)] < args.max_per_entity:
            picked.append(i)
            per_entity[entity(i)] += 1
        else:
            rest.append(i)
    uncapped = 0
    if len(picked) < need:                    # cap too strict: fill up without it
        remaining = [i for i in regular if i not in set(picked)]
        extra = remaining[:need - len(picked)]
        uncapped = len(extra)
        picked += extra
        log(f"Note: the per-entity cap left too few regular rows; {uncapped} were added without the cap")
    chosen = sorted(chosen + picked)

    # ---- write
    out_rows = [{**rows[i], "sample_reason": reason[i]} for i in chosen]
    selected = collections.Counter(reason[i] for i in chosen)

    def share(rs, pred):
        return sum(1 for r in rs if pred(r)) / max(len(rs), 1)

    none_before = share(rows, lambda r: r["completion"] == NONE_ANSWER)
    none_after = share(out_rows, lambda r: r["completion"] == NONE_ANSWER)
    ents_before = len({entity(i) for i in range(len(rows))})
    ents_after = len({entity(i) for i in chosen})
    coref_after = sum(is_coref[i] for i in chosen)
    label_after = collections.Counter(r["label_type"] for r in out_rows)
    cat = lambda r: r["index"].rsplit("_", 2)[0]
    cat_before = collections.Counter(cat(r) for r in rows)
    cat_after = collections.Counter(cat(r) for r in out_rows)

    log("")
    log(f"{'bucket':<14} {'available':>9} {'selected':>9}")
    for b in ("none_target", "ambiguous", "coreferent", "regular"):
        if available[b] or selected[b]:
            log(f"{b:<14} {available[b]:>9} {selected[b]:>9}")
    log(f"{'total':<14} {len(rows):>9} {len(out_rows):>9}")
    log("")
    log(f"'{NONE_ANSWER}' share: {none_before:.1%} -> {none_after:.1%}")
    log(f"Distinct gold entities: {ents_before} -> {ents_after}")
    log(f"Coreferent mentions in the sample: {coref_after}")
    log(f"Label types in the sample: {dict(sorted(label_after.items()))}")
    log(f"Categories: {len(cat_before)} -> {len(cat_after)}"
        + (f" (missing: {sorted(set(cat_before) - set(cat_after))})" if set(cat_before) - set(cat_after) else ""))
    log(write_jsonl(args.output, out_rows))

    report = {
        "settings": vars(args),
        "rows_in": len(rows),
        "rows_out": len(out_rows),
        "unmatched_rows": len(unmatched),
        "unmatched_examples": unmatched[:10],
        "buckets": {b: {"available": available[b], "selected": selected[b]}
                    for b in ("none_target", "ambiguous", "coreferent", "regular")},
        "regular_added_without_cap": uncapped,
        "none_share": {"before": round(none_before, 4), "after": round(none_after, 4)},
        "distinct_entities": {"before": ents_before, "after": ents_after},
        "coreferent_in_sample": coref_after,
        "label_type_in_sample": dict(sorted(label_after.items())),
        "rows_per_category": {k: {"before": cat_before[k], "after": cat_after[k]} for k in sorted(cat_before)},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"Report saved to {args.report}.txt and {args.report}.json")
    with open(args.report + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
