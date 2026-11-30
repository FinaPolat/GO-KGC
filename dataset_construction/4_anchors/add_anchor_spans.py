"""Add character spans to LLM-filled anchor annotations and check them.

    python add_anchor_spans.py data_dir/ llm_out.jsonl [out_dir/]

data_dir:      the folder with the gold *.jsonl files.
llm_out.jsonl: {"index", "answer": <completed JSON returned by the LLM>}
Writes out_dir/<data_dir name>_annotated.jsonl (out_dir defaults to the current
directory). Each record keeps "source_file" of its gold file.
Each output record gets "anchors", "triplets" (with spans), "status"
("accepted" | "review") and "issues". Occurrences count whole words only;
the checks are in anchor_checks.py.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the go-kgc repository: go_kgc/
from go_kgc.anchor_checks import record_problems, relation_cue, to_spans
from build_anchor_prompts import BLANK, jsonl_files, read_jsonl, skeleton


def changed_fields(expected, answer, path=""):
    """Paths where the answer differs from the skeleton outside the blanks."""
    if expected == BLANK:
        return []
    if isinstance(expected, dict):
        if not isinstance(answer, dict) or set(answer) != set(expected):
            return [path or "root"]
        return [p for k in expected for p in changed_fields(expected[k], answer[k], f"{path}.{k}")]
    if isinstance(expected, list):
        if not isinstance(answer, list) or len(answer) != len(expected):
            return [path]
        return [p for i, (e, a) in enumerate(zip(expected, answer))
                for p in changed_fields(e, a, f"{path}[{i}]")]
    return [] if expected == answer else [path]


def add_spans(record, answer):
    text, issues = record["input_text"], []
    issues += [f"changed: {p}" for p in changed_fields(skeleton(record), answer)]
    if issues:
        # keep the gold triplets with empty groundings so they can be annotated by hand
        triplets = skeleton(record)["triplets"]
        for t in triplets:
            for role in ("subject", "relation", "object"):
                g = t[f"{role}_grounding"]
                g.update(anchor_text=None, span=[])
                g.pop("occurrence", None)
        return {"index": record["index"], "input_text": text, "anchors": [], "triplets": triplets,
                "status": "review", "issues": issues}
    if BLANK in json.dumps(answer):
        issues.append("unfilled annotate_here")

    triplets = copy.deepcopy(answer["triplets"])
    anchors = {}
    for i, t in enumerate(triplets):
        for role in ("subject", "relation", "object"):
            g = t[f"{role}_grounding"]
            spans = to_spans(text, g)
            g["span"] = [] if None in spans else spans   # no null spans in the output
            if None in spans:
                issues.append(f"t{i}: {role} not found: {g['anchor_text']!r}")
            elif g["span"]:
                anchors[tuple(map(tuple, g["span"]))] = {
                    "anchor_text": g["anchor_text"], "anchor_type": g["anchor_type"], "span": g["span"]}
            else:
                issues.append(f"t{i}: {role} has no anchor")
        rg = t["relation_grounding"]
        if rg["span"]:
            ent = t["subject_grounding"]["span"] + t["object_grounding"]["span"]
            t["relation_cue"] = relation_cue(text, rg["span"], ent)

    # wrong spans: a span cutting a word, a nested entity whose words also occur
    # on their own, subject and object sharing a span
    issues += record_problems(text, triplets)
    anchors = sorted(anchors.values(), key=lambda a: a["span"][0])

    return {"index": record["index"], "input_text": text, "anchors": anchors, "triplets": triplets,
            "status": "review" if issues else "accepted", "issues": issues}



if __name__ == "__main__":
    data_dir, llm_path = sys.argv[1:3]
    folder = Path(data_dir).resolve()
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{folder.name}_annotated.jsonl"

    data, source = {}, {}
    for path in jsonl_files(folder):
        for r in read_jsonl(path):
            if r["index"] in data:
                raise SystemExit(f"duplicate index {r['index']!r} in {path.name}")
            data[r["index"]], source[r["index"]] = r, path.name

    counts = {"accepted": 0, "review": 0}
    with open(out_path, "w") as out:
        for a in read_jsonl(llm_path):
            res = add_spans(data[a["index"]], a["answer"])
            res = {"index": res["index"], "source_file": source[a["index"]],
                   **{k: v for k, v in res.items() if k != "index"}}
            counts[res["status"]] += 1
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"{counts} -> {out_path}")