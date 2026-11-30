"""Compile entity-linking prompts from candidate lists + candidate descriptions.

Candidate file:   build/candidates/candidates_<split>.jsonl from generate_wikipedia_candidates.py,
                  one row per entity mention ("index", "span", "anchor_text", "mention",
                  "gold_pageid", "candidates" = ranked Wikipedia page IDs, ...)
Data file:        the dataset file of the same split (e.g. build/linked/dev_full.jsonl);
                  gives "input_text" and the entity types from the triplets. Matched on "index".
Descriptions:     build/kb/cand_descriptions_wp.json from generate_wp_cand_descriptions.py,
                  or the release's data/go-kgc/kb/entities.json (either format)

Each prompt shows the text with the mention marked as [[ ... ]], the mention as written, the
entity name it refers to, its type, and up to --top-k candidates, each with its Wikipedia page
ID, title and a short description. The model answers with one page ID copied from the list, or
exactly "None of the candidates".

Target (completion, and the same value in correct_answer):
  - the gold page ID, if it is among the shown candidates (the top --top-k, default 10, after
    removing disambiguation pages)
  - "None of the candidates" otherwise: the entity is NIL (no Wikipedia page), or search did
    not retrieve it in the top k.

Usage:
  python dataset_construction/6_linking/compile_linking_prompts.py \
      --candidates   data/go-kgc/candidates/candidates_dev.jsonl \
      --data         build/linked/dev_full.jsonl \
      --descriptions data/go-kgc/kb/entities.json \
      --output       build/prompts/linking/dev.jsonl

Output (--output): one row per mention with
  index, mention_id, messages, completion, correct_answer,
  label_type        in_candidates | nil_entity | gold_not_retrieved
  gold_pageid       gold Wikipedia page ID (string) or null
  gold_wikidata_id  gold Wikidata ID or null
  candidates        the shown candidate page IDs, in prompt order
  candidate_qids    their Wikidata IDs, same order (null = no item)

A report of the run (settings and counts, as printed at the end) is saved in a reports/ folder
next to the output, as reports/<output stem>_report.txt and .json (--report changes the stem).

Optional --full-output additionally writes a file with everything used to build the prompt
(input_text, anchor_text, span, mention, entity_type, gold IDs, shown candidates, label_type,
...), handy for error analysis.
"""

import argparse
import collections
import json
from pathlib import Path
import os
import random
import re
from string import Template


NONE_ANSWER = "None of the candidates"
MARK_OPEN, MARK_CLOSE = "[[", "]]"
TYPE_SEP = " / "          # separates several types of one mention

SYSTEM_PROMPT = """You are a knowledge graph construction assistant, expert in ontology-based information extraction, entity and relation recognition, coreference resolution, relation canonicalization, hierarchical type prediction, and entity linking. Use your expertise and follow the user instructions to complete the task and satisfy the output requirements."""

raw_user_prompt_template = """Entity linking: decide which Wikipedia entity a marked mention in a text refers to.

## INPUT
1. A text in which the mention is marked as [[ ... ]].
2. The mention as written in the text, and the name of the entity it refers to. These differ when the mention is a pronoun or another indirect reference (e.g. "it").
3. The entity type of the mention. If the entity plays several roles in the text, all its types are given, separated by " / " (e.g. "SoccerManager / SoccerPlayer"); they all describe the same entity.
4. A list of candidate Wikipedia entities. Each candidate has a Wikipedia page ID, a title and a short description.

## DECISION
- Use the surrounding text, the entity name and the type to decide.
- Titles with a qualifier in parentheses, e.g. "Labour Party (Argentina)", name one specific entity: check that the qualifier fits the text.
- Prefer the candidate whose description matches the role, place, time or domain implied by the text.
- If one of the candidates is the entity the mention refers to, choose it.
- If none of the candidates is that entity, answer "None of the candidates". Do not choose a candidate that is only related to the entity, or that merely shares its name.

## OUTPUT
Answer with exactly one of:
- the Wikipedia page ID of the chosen candidate, copied exactly from the list (digits only), or
- exactly: None of the candidates
No explanation, no other text.

Text:
$text

Mention as written: $anchor_text
Refers to: $mention
Entity type: $entity_type

Candidates:
$candidates

Answer:"""

USER_PROMPT_TEMPLATE = Template(raw_user_prompt_template)

FULL_KEYS = ("index", "mention_id", "input_text", "anchor_text", "span", "mention", "entity_type",
             "gold_pageid", "gold_wikidata_id", "candidates", "candidate_qids", "label_type",
             "messages", "completion", "correct_answer")
OUTPUT_KEYS = ("index", "mention_id", "messages", "completion", "correct_answer",
               "label_type", "gold_pageid", "gold_wikidata_id", "candidates", "candidate_qids")


# ---------------------------------------------------------------- I/O helpers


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


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return f"Wrote {len(rows)} rows to {path}"


# ---------------------------------------------------------------- data lookup

class DataStore:
    """index -> {"input_text", "types": {span_key: type string}} from the dataset file(s).

    The type is assigned per triplet, so one anchor can get different types in different
    triplets (e.g. "Paulo Sousa": SoccerManager as manager, SoccerPlayer as club member). All of
    them are kept, in order of first appearance, joined with " / "."""

    def __init__(self, data_files: list[str]):
        self.by_index = {}
        self.type_conflicts = 0
        for fp in data_files:
            for r in read_jsonl_file(fp):
                types = collections.defaultdict(list)
                for t in r.get("triplets", []):
                    for side in ("subject", "object"):
                        g = t.get(f"{side}_grounding") or {}
                        if g.get("anchor_type") == "entity" and t.get(f"{side}_type"):
                            types[span_key(g.get("span"))].append(t[f"{side}_type"])
                chosen = {}
                for k, ts in types.items():
                    distinct = list(dict.fromkeys(ts))     # unique, in order of first appearance
                    if len(distinct) > 1:
                        self.type_conflicts += 1
                    chosen[k] = TYPE_SEP.join(distinct)
                self.by_index[r["index"]] = {"input_text": r["input_text"], "types": chosen}
        self.message = f"Loaded {len(self.by_index)} records from {len(data_files)} data file(s)"


def span_key(span) -> str:
    return json.dumps(span)


def mark_mention(text: str, span) -> str:
    """Insert [[ ]] around every (start, end) pair of the span, right to left."""
    pairs = sorted((tuple(p) for p in span or []), reverse=True)
    for s, e in pairs:
        text = f"{text[:s]}{MARK_OPEN}{text[s:e]}{MARK_CLOSE}{text[e:]}"
    return text


# ---------------------------------------------------------------- candidates

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def short_description(desc: dict, max_chars: int) -> str:
    """Short description + the first sentence(s) of the intro, cut at max_chars."""
    short = (desc.get("short_description") or "").strip()
    summary = " ".join((desc.get("wikipedia_summary") or "").split())
    text = ""
    for sent in _SENT_END.split(summary):
        if not sent:
            continue
        if text and len(text) + 1 + len(sent) > max_chars:
            break
        text = f"{text} {sent}".strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "…"
    if short and text:
        return f"{short}. {text}" if not short.endswith(".") else f"{short} {text}"
    return short or text


def format_candidates(cands: list[str], descs: dict, max_chars: int) -> str:
    lines = []
    for pid in cands:
        d = descs.get(pid) or {}
        title = d.get("wikipedia_title") or "(unknown title)"
        text = short_description(d, max_chars)
        lines.append(f"ID: {pid} | {title}" + (f" | {text}" if text else ""))
    return "\n".join(lines) if lines else "(no candidates)"


def select_candidates(row: dict, descs: dict, top_k: int, keep_disambiguation: bool):
    """Ranked candidates without disambiguation pages (unless kept), cut to top_k."""
    out_p, out_q = [], []
    qids = row.get("candidate_qids") or [None] * len(row["candidates"])
    for pid, qid in zip(row["candidates"], qids):
        d = descs.get(str(pid))
        if d is None:
            continue                       # page no longer exists
        if d.get("disambiguation") and not keep_disambiguation:
            continue
        out_p.append(str(pid))
        out_q.append(qid or d.get("wikidata_id"))
        if len(out_p) == top_k:
            break
    return out_p, out_q


# ---------------------------------------------------------------- prompt

def build_prompt(text, anchor_text, mention, entity_type, candidates_block) -> list[dict]:
    user_content = USER_PROMPT_TEMPLATE.substitute(
        text=text, anchor_text=anchor_text, mention=mention,
        entity_type=entity_type, candidates=candidates_block,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="candidates_<split>.jsonl")
    ap.add_argument("--data", action="append", required=True,
                    help="Dataset file(s) with input_text and triplets; repeatable")
    ap.add_argument("--descriptions", required=True, help="cand_descriptions_wp.json")
    ap.add_argument("--output", required=True,
                    help="Prompt file: index, mention_id, messages, completion, correct_answer, label_type, "
                         "gold_pageid, gold_wikidata_id, candidates, candidate_qids")
    ap.add_argument("--full-output", default=None,
                    help="Optional extra file with all fields (for error analysis)")
    ap.add_argument("--top-k", type=int, default=10, help="Candidates shown per mention")
    ap.add_argument("--desc-chars", type=int, default=300,
                    help="Max characters of intro text per candidate")
    ap.add_argument("--keep-disambiguation", action="store_true",
                    help="Keep disambiguation pages among the candidates (dropped by default)")
    ap.add_argument("--shuffle-candidates", action="store_true",
                    help="Shuffle the shown candidates (for training, against position bias); "
                         "deterministic per mention")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--report", default=None,
                    help="Path stem of the report files "
                         "(default: <output folder>/reports/<output stem>_report)")
    args = ap.parse_args()
    if args.report is None:
        out_dir, out_name = os.path.split(os.path.splitext(args.output)[0])
        args.report = os.path.join(out_dir, "reports", out_name + "_report")

    lines = []                                   # everything printed, for the .txt report
    def log(msg=""):
        print(msg)
        lines.append(msg)

    for k, v in vars(args).items():
        log(f"{k}: {v}")

    rows = read_jsonl_file(args.candidates)
    log(f"Number of mentions: {len(rows)}")
    store = DataStore(args.data)
    log(store.message)
    descs = read_descriptions(args.descriptions)
    log(f"Loaded {len(descs)} candidate descriptions")

    records, missing_index, no_desc, labels = [], [], 0, collections.Counter()
    for m in rows:
        rec = store.by_index.get(m["index"])
        if rec is None:
            missing_index.append(m["index"])
            continue
        no_desc += sum(str(c) not in descs for c in m.get("candidates", []))

        cands, qids = select_candidates(m, descs, args.top_k, args.keep_disambiguation)
        if args.shuffle_candidates:
            rng = random.Random(f"{args.seed}|{m['index']}|{span_key(m['span'])}")
            order = list(range(len(cands)))
            rng.shuffle(order)
            cands, qids = [cands[i] for i in order], [qids[i] for i in order]

        gold = m.get("gold_pageid")
        gold = str(gold) if gold is not None else None
        if gold is None:
            label_type = "nil_entity"              # no Wikipedia page for this entity
        elif gold in cands:
            label_type = "in_candidates"
        else:
            label_type = "gold_not_retrieved"      # entity exists, but not among the candidates
        labels[label_type] += 1

        entity_type = rec["types"].get(span_key(m["span"]), "unknown")
        mention = m.get("mention") or m["anchor_text"]
        record = {
            "index": m["index"],
            "mention_id": f"{m['index']}@{'_'.join(f'{s}-{e}' for s, e in m['span'])}",
            "input_text": rec["input_text"],
            "anchor_text": m["anchor_text"],
            "span": m["span"],
            "mention": mention,
            "entity_type": entity_type,
            "gold_pageid": gold,
            "gold_wikidata_id": m.get("gold_wikidata_id"),
            "candidates": cands,
            "candidate_qids": qids,
            "label_type": label_type,
            "messages": build_prompt(
                mark_mention(rec["input_text"], m["span"]), m["anchor_text"], mention, entity_type,
                format_candidates(cands, descs, args.desc_chars)),
        }
        answer = gold if label_type == "in_candidates" else NONE_ANSWER
        record["completion"] = answer
        record["correct_answer"] = answer   # gold page ID if in the shown top-k, else "None of the candidates"
        records.append({k: record[k] for k in FULL_KEYS})

    if missing_index:
        log(f"Warning: skipped {len(missing_index)} mentions whose index is not in the data file(s), "
            f"e.g. {missing_index[:10]}")
    if no_desc:
        log(f"Warning: {no_desc} candidate occurrences have no description and were left out; "
            f"rerun generate_wp_cand_descriptions.py")
    if store.type_conflicts:
        log(f"Note: {store.type_conflicts} anchors have different types in different triplets "
            f"(all shown, joined with '{TYPE_SEP.strip()}')")

    n = len(records)
    n_none = labels["nil_entity"] + labels["gold_not_retrieved"]
    n_unknown = sum(r["entity_type"] == "unknown" for r in records)
    n_shown = [len(r["candidates"]) for r in records]
    # where the correct candidate sits in the shown list (shows position bias in the data)
    positions = collections.Counter(r["candidates"].index(r["correct_answer"]) + 1
                                    for r in records if r["label_type"] == "in_candidates")
    log(f"Number of records written: {n}")
    for k in ("in_candidates", "nil_entity", "gold_not_retrieved"):
        log(f"  {k:<20} {labels[k]:6}  ({labels[k] / max(n, 1):.1%})")
    log(f"  -> completion '{NONE_ANSWER}': {n_none} rows ({n_none / max(n, 1):.1%})")
    log(f"  unknown entity type: {n_unknown}")
    log(f"Candidates shown per prompt: mean {sum(n_shown) / max(n, 1):.2f}, "
        f"fewer than {args.top_k}: {sum(x < args.top_k for x in n_shown)}, none: {sum(x == 0 for x in n_shown)}")
    if positions:
        log("Position of the correct candidate in the shown list:")
        for pos in range(1, args.top_k + 1):
            log(f"  {pos:>2}: {positions[pos]:6}  ({positions[pos] / labels['in_candidates']:.1%})")

    log(write_jsonl(args.output, [{k: r[k] for k in OUTPUT_KEYS} for r in records]))
    if args.full_output:
        log(write_jsonl(args.full_output, records))

    report = {
        "settings": vars(args),
        "mentions_in_candidate_file": len(rows),
        "records_written": n,
        "skipped_missing_index": len(missing_index),
        "skipped_missing_index_examples": missing_index[:10],
        "candidates_without_description": no_desc,
        "anchors_with_multiple_types": store.type_conflicts,
        "label_type": {k: {"count": labels[k], "share": round(labels[k] / max(n, 1), 4)}
                       for k in ("in_candidates", "nil_entity", "gold_not_retrieved")},
        "none_of_the_candidates": {"count": n_none, "share": round(n_none / max(n, 1), 4)},
        "unknown_entity_type": n_unknown,
        "candidates_shown": {"mean": round(sum(n_shown) / max(n, 1), 3),
                             "fewer_than_top_k": sum(x < args.top_k for x in n_shown),
                             "none": sum(x == 0 for x in n_shown)},
        "correct_candidate_position": {str(p): positions[p] for p in range(1, args.top_k + 1)},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"Report saved to {args.report}.txt and {args.report}.json")
    with open(args.report + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()