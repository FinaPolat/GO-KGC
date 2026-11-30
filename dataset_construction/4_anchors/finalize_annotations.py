"""Re-check reviewed anchor annotations and write the final dataset.

    python finalize_annotations.py reviewed.jsonl [out_dir/] [--gold gold_dir/]

Input: the file saved by the review page (<name>_reviewed.jsonl). Records that
were never reviewed (auto-accepted) are checked the same way.

Checks for every record that is accepted (automatically or by you):
  * every subject, relation and object has a span; spans are valid and in range
  * anchor_text equals the text at its span(s)
  * subject anchor_type is "entity", relation "relation", object "entity"/"literal"
  * no span cuts a word, no entity lies inside another while its words also occur
    on their own, subject and object do not share a span (see anchor_checks.py)
  * with --gold: triples and types are unchanged
The object's anchor_type is set from the ontology before the checks: "literal"
when the object type (or, with --gold, the relation's range) is xsd:...

Outputs in out_dir (default: current directory):
  <name>_final.jsonl     accepted records that pass every check, cleaned:
                         index, source_file, input_text, anchors, triplets,
                         annotation_source (auto | human_accepted | human_fixed)
  <name>_problems.jsonl  accepted records that fail a check, and flagged records
                         that were never decided; open it in the review page
  <name>_summary.json    counts (also printed)
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the go-kgc repository: go_kgc/
from go_kgc.anchor_checks import literal_expected, record_problems

ROLES = ("subject", "relation", "object")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_gold(folder):
    gold = {}
    for path in sorted(Path(folder).glob("*.jsonl")):
        for r in read_jsonl(path):
            gold[r["index"]] = r
    return gold


def valid_span(sp, n):
    return (isinstance(sp, list) and len(sp) == 2 and all(isinstance(x, int) for x in sp)
            and 0 <= sp[0] < sp[1] <= n)


def check(rec, gold=None):
    """List of problems for one record (empty list = passes)."""
    text, problems = rec["input_text"], []
    ents = []  # (span, anchor_text) of subject/object anchors
    for i, t in enumerate(rec.get("triplets", [])):
        tag = f"t{i}"
        for role in ROLES:
            g = t.get(f"{role}_grounding") or {}
            spans = g.get("span") or []
            if not spans:
                problems.append(f"{tag}: {role} has no span")
                continue
            if not all(valid_span(sp, len(text)) for sp in spans):
                problems.append(f"{tag}: {role} has an invalid span {spans}")
                continue
            if " ... ".join(text[s:e] for s, e in spans) != g.get("anchor_text"):
                problems.append(f"{tag}: {role} anchor_text does not match its span")
            expected = {"subject": {"entity"}, "relation": {"relation"},
                        "object": {"entity", "literal"}}[role]
            if g.get("anchor_type") not in expected:
                problems.append(f"{tag}: {role} anchor_type {g.get('anchor_type')!r}")
            if role != "relation":
                ents.append((tuple(spans[0]), g.get("anchor_text")))

        if gold is not None:
            gt = gold["triples"][i] if i < len(gold["triples"]) else None
            if gt is None or any(t.get(k) != gt.get(k) for k in
                                 ("subject", "subject_type", "relation", "object", "object_type")):
                problems.append(f"{tag}: triple differs from gold")


    if gold is not None and len(rec.get("triplets", [])) != len(gold["triples"]):
        problems.append(f"triplet count {len(rec.get('triplets', []))} != gold {len(gold['triples'])}")

    if not problems:   # spans are valid: look for wrong occurrences
        problems += record_problems(text, rec.get("triplets", []))
    return problems


def fix_object_types(rec, gold=None):
    """Set each object's anchor_type from the ontology: literal when the object type
    (or, with gold data, the relation's range) is a datatype. Returns how many changed."""
    ranges = {r["name"]: r["range"] for r in (gold or {}).get("relations", [])}
    changed = 0
    for t in rec.get("triplets", []):
        g = t.get("object_grounding") or {}
        want = "literal" if literal_expected(t, ranges.get(t.get("relation"))) else "entity"
        if g and g.get("anchor_type") != want:
            g["anchor_type"] = want
            changed += 1
    for a in rec.get("anchors", []):   # keep the anchor list in step
        for t in rec.get("triplets", []):
            g = t.get("object_grounding") or {}
            if g.get("span") == a.get("span") and a.get("anchor_type") in ("entity", "literal"):
                a["anchor_type"] = g["anchor_type"]
    return changed


def clean(rec):
    """Final record: groundings with anchor_text/anchor_type/span, anchors rebuilt."""
    triplets, anchors = [], {}
    for t in rec["triplets"]:
        out = {}
        for k, v in t.items():
            if k.endswith("_grounding"):
                v = {"anchor_text": v["anchor_text"], "anchor_type": v["anchor_type"], "span": v["span"]}
                anchors[(v["anchor_type"], json.dumps(v["span"]))] = v
            if k not in ("note", "implicit_type"):
                out[k] = v
        triplets.append(out)
    review = rec.get("review") or {}
    source = {"accepted": "human_accepted", "fixed": "human_fixed"}.get(review.get("decision"), "auto")
    return {"index": rec["index"], "source_file": rec.get("source_file"),
            "input_text": rec["input_text"],
            "anchors": sorted(anchors.values(), key=lambda a: a["span"][0][0]),
            "triplets": triplets, "annotation_source": source}


def to_problem(rec, issues):
    """Back to 'review' with the decision cleared, so the review page lists it as to do."""
    review = dict(rec.get("review") or {})
    if review:
        review["decision"] = None
    return {**rec, "status": "review", "issues": issues, **({"review": review} if review else {})}


def kind(problem):
    p = re.sub(r"^t\d+:\s*", "", problem)
    p = re.sub(r"'[^']*'|\"[^\"]*\"|\[.*?\]\]?", "…", p)
    return re.sub(r"\s+at \d+", "", p).strip()


def main():
    p = argparse.ArgumentParser(description="Re-check reviewed annotations and write the final dataset.")
    p.add_argument("reviewed")
    p.add_argument("out_dir", nargs="?", default=".")
    p.add_argument("--gold", help="gold data folder, to check triples, types and literal objects")
    args = p.parse_args()

    records = read_jsonl(args.reviewed)
    for r in records:
        for k in ("anchors", "triplets"):
            if isinstance(r.get(k), str):
                r[k] = json.loads(r[k])
    gold = read_gold(args.gold) if args.gold else None

    stem = re.sub(r"(_reviewed)?\.jsonl$", "", Path(args.reviewed).name)
    out = Path(args.out_dir)
    notes = out / "notes"
    out.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)

    final, problems = [], []
    s = Counter()
    problem_kinds, cues, sources = Counter(), Counter(), Counter()
    flagged = defaultdict(Counter)
    for r in records:
        decision = (r.get("review") or {}).get("decision")
        original = (r.get("review") or {}).get("original_status") or r.get("status")
        s[f"status:{r.get('status')}"] += 1
        flagged[original][decision or "not decided"] += 1
        if decision:
            s[f"decision:{decision}"] += 1
        if r.get("status") == "rejected":
            continue
        if r.get("status") != "accepted":
            still = check(r, None) if r.get("triplets") else []
            problems.append(to_problem(r, ["flagged and not decided in review"] + still))
            problem_kinds["flagged and not decided in review"] += 1
            continue
        g = None
        if gold is not None:
            g = gold.get(r["index"])
            if g is None:
                problems.append(to_problem(r, ["index not in gold data"]))
                problem_kinds["index not in gold data"] += 1
                continue
        s["object anchor_type corrected"] += fix_object_types(r, g)
        found = check(r, g)
        if found:
            problems.append(to_problem(r, found))
            problem_kinds.update(kind(x) for x in set(found))
            continue
        c = clean(r)
        final.append(c)
        sources[c["annotation_source"]] += 1
        for t in c["triplets"]:
            cues[t.get("relation_cue", "unknown")] += 1
            if len(t["relation_grounding"]["span"]) > 1:
                s["split relations"] += 1

    def write(name, rows):
        with open(out / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write(f"{stem}_final.jsonl", final)
    write(f"notes/{stem}_problems.jsonl", problems)
    summary = {
        "records": len(records),
        "final_records": len(final),
        "final_triplets": sum(len(r["triplets"]) for r in final),
        "problem_records": len(problems),
        "rejected_records": s["status:rejected"],
        "status_in_input": {k[7:]: v for k, v in s.items() if k.startswith("status:")},
        "decisions_by_check_result": {
            "passed automatic checks": dict(flagged.get("accepted", {})),
            "flagged by automatic checks": dict(flagged.get("review", {}))},
        "review_decisions": {k[9:]: v for k, v in s.items() if k.startswith("decision:")},
        "final_by_source": dict(sources),
        "relation_cue": dict(cues),
        "split_relations": s["split relations"],
        "object_anchor_type_corrected": s["object anchor_type corrected"],
        "problems": dict(problem_kinds.most_common()),
    }
    (notes /f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"-> {out / (stem + '_final.jsonl')}, {notes / (stem + '_problems.jsonl')}")


if __name__ == "__main__":
    main()