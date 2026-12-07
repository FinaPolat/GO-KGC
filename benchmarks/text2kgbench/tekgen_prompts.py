#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Build GO-KGC extraction prompts for Text2KGBench's Wikidata-TekGen benchmark.

    git clone https://github.com/cenguix/Text2KGBench.git ../Text2KGBench
    python benchmarks/text2kgbench/tekgen_prompts.py \
        --tekgen ../Text2KGBench/data/wikidata_tekgen --out tekgen

writes to --out:
    prompts/tekgen_test.jsonl   one row per test sentence: index (the TekGen id), category
                                (the ontology id, e.g. ont_1_movie), messages (GO-KGC's system
                                and extraction prompts), completion (the gold triples, as JSON)
    schemas/<ontology>.json     each ontology in GO-KGC's schema format, with the name maps
                                used to turn the model's answers back into TekGen labels
    report.md                   per ontology: sentences, types, relations, and how relations
                                with an empty range were typed

--split unseen uses the sentences the Text2KGBench authors wrote themselves
(unseen_sentences/test/) instead of test/.

How a TekGen ontology becomes a GO-KGC schema (the prompts use the vocabulary the model
was trained on, and tekgen_to_t2k.py maps every answer back to TekGen's labels):
  - concepts -> types, in PascalCase ("film production company" -> FilmProductionCompany),
    all under one root type Thing (TekGen ontologies have no hierarchy);
  - relations -> relations, in camelCase ("country of origin" -> countryOfOrigin), with
    the types of their domain and range; a domain or range that is not one of the
    ontology's concepts becomes Thing;
  - an empty range is not a literal in TekGen (e.g. performer, record label), so it
    becomes xsd:date for date relations (inception, start time, publication date, ...),
    xsd:decimal for cost, and Thing|xsd:string otherwise.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from go_kgc.prompts import extraction_messages  # noqa: E402
from go_kgc.schema_verbalizer import verbalize_schema  # noqa: E402

ROOT = "Thing"
DATE_WORDS = ("date", "time", "inception")
NUMBER_RELATIONS = {"cost"}


def words(label):
    return [w for w in re.split(r"[^0-9A-Za-z]+", label) if w]


def pascal(label):
    return "".join(w[:1].upper() + w[1:] for w in words(label)) or "Unnamed"


def camel(label):
    p = pascal(label)
    return p[:1].lower() + p[1:]


def empty_range(label):
    lab = label.lower()
    if any(w in lab.split() or w in lab for w in DATE_WORDS):
        return ["xsd:date"], "xsd:date (a date relation)"
    if lab in NUMBER_RELATIONS:
        return ["xsd:decimal"], "xsd:decimal"
    return [ROOT, "xsd:string"], f"{ROOT}|xsd:string (unconstrained)"


def convert(onto):
    """TekGen ontology JSON -> (GO-KGC schema, name maps, notes)."""
    qid_type, type_label = {}, {}
    for c in onto["concepts"]:
        t = pascal(c["label"])
        if t in type_label and type_label[t] != c["label"]:
            t = f"{t}{c['qid']}"
        qid_type[c["qid"]] = t
        type_label[t] = c["label"]
    rels, rel_label, notes = [], {}, []
    for r in onto["relations"]:
        name = camel(r["label"])
        if name in rel_label:
            name = f"{name}{r['pid']}"
        rel_label[name] = r["label"]
        dom = [qid_type.get(r["domain"], ROOT)] if r["domain"] else [ROOT]
        if r["domain"] and r["domain"] not in qid_type:
            notes.append(f"`{r['label']}`: domain {r['domain']} is not a concept, used {ROOT}")
        if r["range"]:
            rng = [qid_type.get(r["range"], ROOT)]
            if r["range"] not in qid_type:
                notes.append(f"`{r['label']}`: range {r['range']} is not a concept, used {ROOT}")
        else:
            rng, why = empty_range(r["label"])
            notes.append(f"`{r['label']}`: empty range, used {why}")
        rels.append({"name": name, "domain": dom, "range": rng})
    classes = sorted(set(qid_type.values()) | {ROOT})
    schema = {"classes": classes, "relations": sorted(rels, key=lambda x: x["name"]),
              "hierarchy": sorted([t, ROOT] for t in set(qid_type.values()) if t != ROOT)}
    return schema, {"relation_label": rel_label, "type_label": type_label}, notes


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tekgen", required=True, help="Text2KGBench's data/wikidata_tekgen folder")
    ap.add_argument("--out", default="tekgen", help="output folder (default tekgen)")
    ap.add_argument("--split", choices=["test", "unseen"], default="test")
    ap.add_argument("--style", default="grouped", help="schema style the model was trained with (default grouped)")
    a = ap.parse_args()

    src = Path(a.tekgen)
    test_dir = src / "test" if a.split == "test" else src / "unseen_sentences" / "test"
    gt_dir = src / "ground_truth" if a.split == "test" else src / "unseen_sentences" / "ground_truth"
    out = Path(a.out)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    (out / "schemas").mkdir(parents=True, exist_ok=True)

    rows, report = [], ["# TekGen prompts", "", f"Split: {a.split}. Source: `{src}`.", "",
                        "| Ontology | Sentences | Types | Relations |", "|---|---|---|---|"]
    all_notes = []
    for of in sorted(src.glob("ontologies/*_ontology.json"), key=lambda p: int(p.name.split("_")[0])):
        onto = json.loads(of.read_text(encoding="utf-8"))
        oid = onto["id"]                                   # e.g. ont_1_movie
        schema, maps, notes = convert(onto)
        block = verbalize_schema(schema, style=a.style)
        (out / "schemas" / f"{oid}.json").write_text(json.dumps(
            {"id": oid, "title": onto.get("title"), "schema": schema, **maps, "schema_block": block},
            indent=1, ensure_ascii=False), encoding="utf-8")
        tests = sorted(test_dir.glob(f"{oid}_*.jsonl"))
        if not tests:
            print(f"{oid}: no {a.split} file in {test_dir}; skipped", file=sys.stderr)
            continue
        gold = {}
        for g in gt_dir.glob(f"{oid}_*.jsonl"):
            gold.update({r["id"]: r.get("triples", []) for r in read_jsonl(g)})
        n = 0
        for t in tests:
            for r in read_jsonl(t):
                rows.append({"index": r["id"], "category": oid,
                             "messages": extraction_messages(r["sent"], schema, schema_block=block),
                             "completion": json.dumps(gold.get(r["id"], []), ensure_ascii=False)})
                n += 1
        report.append(f"| {oid} | {n} | {len(schema['classes'])} | {len(schema['relations'])} |")
        all_notes += [f"- {oid}: {x}" for x in notes]
    if not rows:
        sys.exit("no sentences found; is --tekgen Text2KGBench's data/wikidata_tekgen?")
    dup = [k for k, v in Counter(r["index"] for r in rows).items() if v > 1]
    if dup:
        sys.exit(f"duplicate ids: {dup[:5]}")
    pf = out / "prompts" / f"tekgen_{a.split}.jsonl"
    with open(pf, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report += ["", f"**{len(rows)} sentences** in `{pf}`.", "", "## Relations typed by this script", ""] + all_notes
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"{len(rows)} prompts -> {pf}\nschemas -> {out / 'schemas'}/, notes -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
