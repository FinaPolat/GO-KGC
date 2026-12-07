#!/usr/bin/env python3
"""Convert OSKGC baseline answers to GO-KGC predictions, so that evaluation/evaluate.py scores
them on the GO-KGC test texts like GO-KGC's independent evaluation.

OSKGC (github.com/HeraclesWang/OSKGC) prompts an LLM with one example per text, in two settings,
and its repository publishes the answers of seven LLMs (LLM_response/). This script reads
answers in OSKGC's own format, published or new (run_oskgc.py):

  joint     one folder of <category>.json, [{"id", "input_text", "response"}], the response
            "[subject, relation, object]:(subject type, relation, object type), ..."
  pipeline  the folder with the three steps; the triples come from the relation step,
            "[relation]{subject, object}, ..." (read with OSKGC's own pattern), the types
            from the typing step,
            "{entity}:[Type], {entity}:[Type]:[SubType], ..." (the last type is taken)

    # one setting of one published model
    python benchmarks/oskgc/oskgc_to_gokgc.py --answers ../OSKGC/LLM_response/gpt_4o/joint_sbert_gpt_4o \\
        --source data/go-kgc/data/test.jsonl --out baselines/OSKGC/gpt-4o_joint_sbert
    # every published model and setting
    python benchmarks/oskgc/oskgc_to_gokgc.py --published ../OSKGC/LLM_response \\
        --source data/go-kgc/data/test.jsonl --out baselines/OSKGC

Each output folder gets test_predictions.jsonl and conversion.md. Triples are read with OSKGC's
own patterns (a value with a comma cannot be read, in their evaluation as in this one); quotes
and braces around a value are removed. OSKGC names literal types number, Date and Year, which GO-KGC's
gold writes xsd:decimal, xsd:date and xsd:gYear; they are renamed (--keep_literal_types keeps
them). OSKGC answers have no anchors, so the anchor scores do not apply.
The GO-KGC test set is OSKGC's test set without two texts (3_Monument_test_11,
3_Politician_test_4); answers for texts not in --source are left out.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

TRIPLE = re.compile(r"\[([^,\[\]]+),([^,\[\]]+),([^\[\]]+)\]\s*(?::\s*\(([^()]*)\))?")
PIPE_TRIPLE = re.compile(r"\[([^\]]+)\]\{([^,]+),\s*([^}]+)\}")   # OSKGC's pipeline_evaluator.py
TYPED = re.compile(r"\{([^{}]+)\}\s*((?::\s*\[[^\[\]]+\]\s*)+)")


# OSKGC's names of literal types, as GO-KGC's gold writes them (on the shared test triples:
# number -> xsd:decimal 354 times, xsd:string 22; Date -> xsd:date 138, xsd:string 1; Year -> xsd:gYear 48)
LITERAL_TYPES = {"number": "xsd:decimal", "Date": "xsd:date", "Year": "xsd:gYear"}
MAP_TYPES = True


def lit(t):
    t = t.strip()
    return LITERAL_TYPES.get(t, t) if MAP_TYPES else t


def clean(v):
    v = v.strip().strip("{}").strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1].strip()
    return v


def triplet(s, r, o, st="", ot=""):
    return {"subject_grounding": None, "subject": s, "subject_type": lit(st),
            "relation_grounding": None, "relation": r,
            "object_grounding": None, "object": o, "object_type": lit(ot)}


def parse_joint(resp, stats):
    out = []
    for s, r, o, schema in TRIPLE.findall(resp or ""):
        st = ot = ""
        if schema:
            parts = [p.strip() for p in schema.split(",")]
            if len(parts) == 3:
                st, ot = parts[0], parts[2]
            else:
                stats["schema not readable (types left empty)"] += 1
        else:
            stats["triple without schema (types left empty)"] += 1
        out.append(triplet(clean(s), r.strip(), clean(o), st, ot))
    return out


def parse_types(resp):
    types = {}
    for ent, chain in TYPED.findall(resp or ""):
        t = re.findall(r"\[([^\[\]]+)\]", chain)
        if t:
            types.setdefault(clean(ent).lower(), t[-1].strip())
    return types


def parse_pipeline(resp, types, stats):
    out = []
    for rel, s, o in PIPE_TRIPLE.findall(resp or ""):
        s, o = clean(s), clean(o)
        st, ot = types.get(s.lower(), ""), types.get(o.lower(), "")
        if not st or not ot:
            stats["entity without a type from the typing step"] += 1
        out.append(triplet(s, rel.strip(), o, st, ot))
    return out


def load_answers(folder):
    ans = {}
    for f in sorted(Path(folder).glob("*.json")):
        for rec in json.loads(f.read_text(encoding="utf-8")):
            ans[rec["id"]] = rec.get("response", "")
    return ans


def convert(answers, source, out, name):
    """answers: folder (joint) or folder with NER_/Typing_/Relation_ step folders (pipeline)."""
    answers = Path(answers)
    rel = [d for d in answers.iterdir() if d.is_dir() and d.name.startswith("Relation_step")]
    typ = [d for d in answers.iterdir() if d.is_dir() and d.name.startswith("Typing_step")]
    setting = "pipeline" if rel else "joint"
    stats = Counter()
    if setting == "pipeline":
        responses, typing = load_answers(rel[0]), load_answers(typ[0]) if typ else {}
    else:
        responses, typing = load_answers(answers), {}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as fo:
        for rec in source:
            idx = rec["index"]
            if idx not in responses:
                stats["texts without an answer"] += 1
                trips = []
            elif setting == "pipeline":
                trips = parse_pipeline(responses[idx], parse_types(typing.get(idx, "")), stats)
            else:
                trips = parse_joint(responses[idx], stats)
            if idx in responses and not trips:
                stats["answers without a readable triple"] += 1
            stats["triples"] += len(trips)
            fo.write(json.dumps({"index": idx, "category": rec.get("ontology", {}).get("category", ""),
                                 "prediction": json.dumps({"anchors": [], "triplets": trips}, ensure_ascii=False),
                                 "finish_reason": "stop", "model": name}, ensure_ascii=False) + "\n")
    stats["texts"] = len(source)
    stats["answers not in the GO-KGC test set (left out)"] = len(set(responses) - {r["index"] for r in source})
    lines = [f"# {name}", "", f"- answers: `{answers}` ({setting})", "", "| Count | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(stats.items())]
    (out / "conversion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return setting, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--answers", help="one OSKGC answer folder (joint, or pipeline with its step folders)")
    g.add_argument("--published", help="OSKGC's LLM_response/: every model and setting")
    ap.add_argument("--source", default="data/go-kgc/data/test.jsonl", help="GO-KGC test texts")
    ap.add_argument("--out", required=True, help="output folder (with --published: one subfolder per run)")
    ap.add_argument("--name", help="system name (default: from the folder)")
    ap.add_argument("--keep_literal_types", action="store_true",
                    help="keep OSKGC's literal type names (number, Date, Year) instead of GO-KGC's xsd types")
    a = ap.parse_args()
    global MAP_TYPES
    MAP_TYPES = not a.keep_literal_types
    source = [json.loads(l) for l in open(a.source, encoding="utf-8") if l.strip()]
    if a.answers:
        runs = [(Path(a.answers), Path(a.out), a.name or Path(a.answers).name)]
    else:
        runs = []
        for model in sorted(p for p in Path(a.published).iterdir() if p.is_dir()):
            for run in sorted(p for p in model.iterdir() if p.is_dir()):
                setting = "joint" if run.name.startswith("joint") else "pipeline"
                sel = "sbert" if "sbert" in run.name else "random"
                runs.append((run, Path(a.out) / f"{model.name}_{setting}_{sel}", f"{model.name} {setting} {sel}"))
    for ans, out, name in runs:
        setting, st = convert(ans, source, out, name)
        print(f"{name:45s} {setting:8s} triples {st['triples']:5d}  no triple {st['answers without a readable triple']:4d}"
              f"  -> {out / 'test_predictions.jsonl'}")


if __name__ == "__main__":
    main()
