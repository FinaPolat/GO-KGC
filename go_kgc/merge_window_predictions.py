"""Merge window predictions into one prediction per document.

    python merge_window_predictions.py \
        --predictions preds/prompts_w2s1_predictions.jsonl \
        --windows     long_docs/windows_w2s1.jsonl \
        --source      long_docs/documents_source.jsonl \
        --output      preds/docs_w2s1_predictions.jsonl

    # reference: the model's predictions on the original samples, same documents
    python merge_window_predictions.py \
        --predictions preds/dev_messages_predictions.jsonl \
        --windows     long_docs/oracle_windows.jsonl \
        --source      long_docs/documents_source.jsonl \
        --output      preds/docs_oracle_predictions.jsonl

For each window, the prediction's anchors are found in the window text (the
model's `occurrence` if given, else the first whole-word match) and shifted to
document offsets; the triplets of all windows of a document are then merged,
one per (subject, relation, object).

Writes:
  --output                 index, category, prediction, target, finish_reason per
                           document: the input for evaluate_all.py, with
                           --source documents_source.jsonl
  <output>.merged.jsonl    the merged triplets with document spans and `mentions`
  <output>.report.json     counts: windows, unparseable, truncated, anchors not found
"""
import argparse
import collections
import json
import re

from .chunking import ROLES, Chunk, ground_triplets, merge_triplets

OUTPUT_FIELDS = ("subject_grounding", "subject", "subject_type", "relation_grounding",
                 "relation", "object_grounding", "object", "object_type")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def parse_prediction(text):
    """Model output -> dict, or None. Strips code fences and an empty think block."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"<think>\s*</think>", "", text).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    for cand in (t, t[t.find("{"):t.rfind("}") + 1] if "{" in t else ""):
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def output_triplet(t):
    """Merged triplet -> the model's output format (groundings without spans)."""
    out = {}
    for k in OUTPUT_FIELDS:
        v = t.get(k)
        if k.endswith("_grounding") and isinstance(v, dict):
            v = {"anchor_text": v.get("anchor_text"), "anchor_type": v.get("anchor_type")}
        out[k] = v
    return out


def doc_anchors(triplets):
    """One anchor per distinct grounding (text, type, span), in document order."""
    seen, anchors = set(), []
    for t in triplets:
        for m in t["mentions"]:
            for role in ROLES:
                g = t.get(f"{role}_grounding") or {}
                span = m[f"{role}_span"]
                key = (g.get("anchor_text"), g.get("anchor_type"), json.dumps(span))
                if g.get("anchor_text") and key not in seen:
                    seen.add(key)
                    anchors.append({"anchor_text": g["anchor_text"], "anchor_type": g.get("anchor_type"),
                                    "span": span})
    return sorted(anchors, key=lambda a: a["span"][0][0] if a["span"] else float("inf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    docs = {d["index"]: d for d in read_jsonl(args.source)}
    windows = {w["index"]: w for w in read_jsonl(args.windows)}
    preds = {}
    for p in read_jsonl(args.predictions):
        if p["index"] in windows:
            preds[p["index"]] = p

    c = collections.Counter(windows=len(windows), predictions=len(preds))
    issues = []
    per_doc = collections.defaultdict(list)
    for idx, w in sorted(windows.items(), key=lambda kv: (kv[1]["doc_id"], kv[1]["start"])):
        p = preds.get(idx)
        if p is None:
            c["missing_prediction"] += 1
            continue
        if p.get("finish_reason") == "length":
            c["truncated"] += 1
        obj = parse_prediction(p.get("prediction"))
        if obj is None:
            c["unparseable"] += 1
            continue
        triplets = [t for t in obj.get("triplets") or [] if isinstance(t, dict)]
        if not triplets:
            c["empty"] += 1
        text = docs[w["doc_id"]]["input_text"]
        chunk = Chunk(len(per_doc[w["doc_id"]]), w["start"], w["end"], text[w["start"]:w["end"]], ())
        grounded, gi = ground_triplets(chunk, triplets)
        c["anchors_not_found"] += len(gi)
        issues += [f"{idx}: {i}" for i in gi]
        c["window_triplets"] += len(grounded)
        per_doc[w["doc_id"]].append((chunk, grounded))

    with open(args.output, "w", encoding="utf-8") as out, \
            open(args.output + ".merged.jsonl", "w", encoding="utf-8") as full:
        for doc_id, d in docs.items():
            merged, mi = merge_triplets(per_doc.get(doc_id, []))
            c["type_conflicts"] += len(mi)
            issues += [f"{doc_id}: {i}" for i in mi]
            c["merged_triplets"] += len(merged)
            prediction = {"anchors": [{k: a[k] for k in ("anchor_text", "anchor_type")} for a in doc_anchors(merged)],
                          "triplets": [output_triplet(t) for t in merged]}
            out.write(json.dumps({"index": doc_id, "category": d["category"],
                                  "prediction": json.dumps(prediction, ensure_ascii=False, indent=2),
                                  "target": "", "finish_reason": "stop"}, ensure_ascii=False) + "\n")
            full.write(json.dumps({"index": doc_id, "category": d["category"], "input_text": d["input_text"],
                                   "anchors": doc_anchors(merged), "triplets": merged},
                                  ensure_ascii=False) + "\n")

    report = {"counts": dict(c), "issues": issues}
    with open(args.output + ".report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"{len(docs)} documents <- {dict(c)}")
    if c["missing_prediction"]:
        print(f"WARNING: {c['missing_prediction']} windows have no prediction; their text counts as not extracted")
    print(f"-> {args.output} (+ .merged.jsonl, .report.json)")


if __name__ == "__main__":
    main()
