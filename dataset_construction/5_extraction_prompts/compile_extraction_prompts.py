"""Compile extraction prompts from annotated data + per-category schema files.

Annotated file: one JSONL with "index", "input_text", "anchors", "triplets", ...
Schema files:   folders (train/, dev/, test/) of JSONL files like 1_Airport.jsonl whose
                rows carry "index", "classes", "relations" (name/domain/range) and
                "hierarchy" ([child, parent] pairs). Rows are matched on "index".

If an annotated sample already carries "entity_types"/"classes", "relations" and
"hierarchy" itself, that inline schema is used instead.

Usage:
  python dataset_construction/5_extraction_prompts/compile_extraction_prompts.py \
      --input        build/anchors/final/dev_final.jsonl \
      --schema-dir   build/datapoints_checked/dev \
      --schema-style grouped \
      --output       build/full/dev_full.jsonl \
      --train-output build/prompts/extraction/dev.jsonl

Outputs:
  --output        index, category, input_text, classes, relations, hierarchy,
                  entity_links, anchors, triplets (full gold), messages, completion
  --train-output  index, category, messages, completion
  report          reports/<train-output stem>_report.txt (everything printed) and
                  reports/<train-output stem>_report.json (settings and counts), in a reports/
                  folder next to --train-output (--report changes the path stem)

--schema-dir can be given several times (e.g. train, dev and test folders at once).
"""

import argparse
import collections
import json
import os
from string import Template

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the go-kgc repository: go_kgc/
from go_kgc.schema_verbalizer import verbalize_schema


SYSTEM_PROMPT = """You are a knowledge graph construction assistant, expert in ontology-based information extraction, entity and relation recognition, coreference resolution, relation canonicalization, hierarchical type prediction, and entity linking. Use your expertise and follow the user instructions to complete the task and satisfy the output requirements."""

raw_user_prompt_template = """Extract a knowledge graph from the input text according to the provided ontology schema.

## ANCHORS
Identify textual anchors: "entity" (a mention of an entity), "relation" (a phrase explicitly expressing a relation), "literal" (a date, number, or other literal value). `anchor_text` must exactly reproduce the source surface text — never a canonical name, normalization, or synonym. Anchors may overlap and repeat. `anchor_type` can be "entity", "relation", or "literal". Before extracting triples, first sweep the entire text independently and list every entity, relation, and literal mention you can find — including ones that may end up in a final triple — then extract triples from that list.

## COREFERENCE
Resolve pronouns, aliases, and abbreviations to their antecedent when constructing a triplet, only when the antecedent is clearly supported by the text. Do not create a separate entity for a different referring expression to the same thing.

## RELATIONS
A relation anchor is the exact surface expression (verbal, nominal, adjectival, or prepositional) that explicitly encodes an ontology relation; it may be multi-word. Map it to a canonical relation from the ontology schema — the canonical relation need not appear verbatim in the text, and must not replace the surface text in `relation_grounding`. Canonical direction is fixed by the ontology: reverse subject and object if the grammatical construction expresses the relation in the opposite direction.

## COMPLETENESS
Produce a separate triplet for each explicitly stated relation, including coordinated or shared arguments, when supported by the schema.

## GROUNDING
Every subject and object must be grounded to an anchor. `anchor_text` is the exact surface expression; `subject`/`object` is the canonical value used in the graph, and may differ from the grounding (e.g. capitalization, literal normalization). Grounded subject and object must be valid ontology types, and the relation must be a canonical relation from the ontology. Anchor type and subject/object type are independent, do NOT conflate them.

## TYPES
Map every subject and object to a valid type from the ontology schema, using the hierarchy to select the most specific type the text supports. Do not assign a subtype merely because it is plausible. `subject_type` and `object_type` must always be a specific type from the ontology hierarchy — never the literal words "entity", "relation", or "literal", which apply only to `anchor_type`.

## VALIDITY
Every triplet needs a grounded subject, relation, and object; a canonical relation from the ontology; and valid ontology types for subject and object. Omit the triplet if any requirement is not met. Extract only what the text explicitly or unambiguously supports.

## OUTPUT
Return ONLY valid JSON, exactly this structure:

{
    "anchors": [
        {"anchor_text": str, "anchor_type": str}
    ],
    "triplets": [
        {
            "subject_grounding": {"anchor_text": str, "anchor_type": str},
            "subject": str,
            "subject_type": str,
            "relation_grounding": {"anchor_text": str, "anchor_type": str},
            "relation": str,
            "object_grounding": {"anchor_text": str, "anchor_type": str},
            "object": str,
            "object_type": str
        }
    ]
}

If no valid triplets exist, return: {"anchors": [], "triplets": []}

Input text:
$text

Ontology schema:
$schema_block

Output:"""

USER_PROMPT_TEMPLATE = Template(raw_user_prompt_template)

TRIPLET_KEYS = ["subject_grounding", "subject", "subject_type",
                "relation_grounding", "relation",
                "object_grounding", "object", "object_type"]


# ---------------------------------------------------------------- I/O helpers

def read_jsonl_file(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def maybe_json(x):
    """Fields are sometimes stored as JSON strings; decode them if so."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return x
    return x


# ---------------------------------------------------------------- schema lookup

SCHEMA_FIELDS = ("classes", "relations", "hierarchy")
OUTPUT_KEYS = ("index", "category", "input_text", "classes", "relations", "hierarchy",
               "entity_links", "anchors", "triplets", "messages", "completion")
TRAIN_KEYS = ("index", "category", "messages", "completion")


class SchemaStore:
    """index -> {"schema", "category", "entity_links", "input_text"}, built from folders
    of per-category JSONL schema files (train/, dev/, test/). Identical schemas within a
    file are stored once."""

    def __init__(self, schema_dirs: list[str]):
        self.by_index = {}
        self.duplicates = []
        for d in schema_dirs or []:
            files = [d] if os.path.isfile(d) else sorted(
                os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl"))
            for fp in files:
                file_cat = os.path.splitext(os.path.basename(fp))[0]
                cache = {}
                for row in read_jsonl_file(fp):
                    schema = {k: maybe_json(row[k]) for k in SCHEMA_FIELDS if k in row}
                    schema = cache.setdefault(json.dumps(schema, sort_keys=True), schema)
                    idx = row["index"]
                    if idx in self.by_index:
                        self.duplicates.append(idx)   # reported in main(); first one is kept
                        continue
                    self.by_index[idx] = {
                        "schema": schema,
                        "category": row.get("category") or file_cat,
                        "entity_links": maybe_json(row.get("entity_links", [])) or [],
                        "input_text": row.get("input_text"),
                    }
        self.message = f"Loaded schema rows for {len(self.by_index)} indices"

    def get(self, sample: dict) -> dict:
        if sample.get("index") in self.by_index:
            return self.by_index[sample["index"]]
        # fallback: schema carried inline by the sample (previous data format)
        if "relations" in sample and ("entity_types" in sample or "classes" in sample):
            return {
                "schema": {
                    "classes": maybe_json(sample.get("classes", sample.get("entity_types"))),
                    "relations": maybe_json(sample["relations"]),
                    "hierarchy": maybe_json(sample.get("hierarchy", [])),
                },
                "category": sample.get("category", ""),
                "entity_links": maybe_json(sample.get("entity_links", [])) or [],
                "input_text": None,
            }
        raise KeyError(sample.get("index"))


# ---------------------------------------------------------------- targets

def clean_grounding(g: dict) -> dict:
    return {"anchor_text": g["anchor_text"], "anchor_type": g["anchor_type"]}


def build_targets(anchors: list[dict], triplets: list[dict]) -> dict:
    """Reduce gold annotations to exactly the output format the prompt asks for
    (drops spans, relation_cue, etc.)."""
    return {
        "anchors": [clean_grounding(a) for a in anchors or []],
        "triplets": [
            {k: (clean_grounding(t[k]) if k.endswith("_grounding") else t[k]) for k in TRIPLET_KEYS}
            for t in triplets or []
        ],
    }


# ---------------------------------------------------------------- prompt

def build_prompt(text: str, schema: dict, style: str = "full") -> list[dict]:
    user_content = USER_PROMPT_TEMPLATE.substitute(
        text=json.dumps(text, ensure_ascii=False),
        schema_block=verbalize_schema(schema, style=style),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return f"Wrote {len(rows)} rows to {path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Annotated JSONL (anchors + triplets)")
    ap.add_argument("--schema-dir", action="append", default=[],
                    help="Folder (or single .jsonl) of schema files; repeatable")
    ap.add_argument("--schema-style", choices=["full", "compact", "grouped"], default="grouped",
                    help="How the schema is written in the prompt (see schema_verbalizer.py)")
    ap.add_argument("--output", required=True, help="Full data file (all keys)")
    ap.add_argument("--train-output", default=None,
                    help="Training file with index, category, messages, completion "
                         "(default: <output>_train_messages.jsonl)")
    ap.add_argument("--report", default=None,
                    help="Path stem of the report files "
                         "(default: <train-output folder>/reports/<train-output stem>_report)")
    args = ap.parse_args()
    if args.train_output is None:
        stem, ext = os.path.splitext(args.output)
        args.train_output = f"{stem}_train_messages{ext or '.jsonl'}"
    if args.report is None:
        out_dir, out_name = os.path.split(os.path.splitext(args.train_output)[0])
        args.report = os.path.join(out_dir, "reports", out_name + "_report")

    lines = []                                   # everything printed, for the .txt report
    def log(msg=""):
        print(msg)
        lines.append(msg)

    for k, v in vars(args).items():
        log(f"{k}: {v}")
    input_data = read_jsonl_file(args.input)
    log(f"Number of input samples: {len(input_data)}")
    store = SchemaStore(args.schema_dir)
    for idx in store.duplicates:
        log(f"Warning: index {idx} appears in more than one schema file; keeping first")
    log(store.message)
    log(f"Schema style: {args.schema_style}")

    records, missing, text_mismatch = [], [], []
    for inx, sample in enumerate(input_data):
        try:
            meta = store.get(sample)
        except KeyError:
            missing.append(sample.get("index", inx))
            continue

        text = sample["input_text"]
        if meta["input_text"] is not None and meta["input_text"] != text:
            text_mismatch.append(sample["index"])

        anchors = maybe_json(sample.get("anchors", [])) or []
        triplets = maybe_json(sample.get("triplets", [])) or []
        schema = meta["schema"]

        record = {
            "index": sample.get("index", inx),
            "category": meta["category"] or sample.get("category", ""),
            "input_text": text,
            "classes": schema.get("classes", []),
            "relations": schema.get("relations", []),
            "hierarchy": schema.get("hierarchy", []),
            "entity_links": meta["entity_links"],
            # full gold annotations, incl. spans and relation_cue, for evaluation
            "anchors": anchors,
            "triplets": triplets,
            "messages": build_prompt(text, schema, args.schema_style),
            "completion": json.dumps(build_targets(anchors, triplets), ensure_ascii=False, indent=2),
        }
        records.append({k: record[k] for k in OUTPUT_KEYS})

    if missing:
        log(f"Warning: skipped {len(missing)} samples with no matching schema row, e.g. {missing[:10]}")
    if text_mismatch:
        log(f"Warning: {len(text_mismatch)} samples have input_text differing from the schema file, "
            f"e.g. {text_mismatch[:10]}")
    log(f"Number of records written: {len(records)}")

    n_anchors = sum(len(r["anchors"]) for r in records)
    n_triplets = sum(len(r["triplets"]) for r in records)
    no_triplets = sum(not r["triplets"] for r in records)
    per_category = collections.Counter(r["category"] for r in records)
    log(f"  anchors: {n_anchors}, triplets: {n_triplets}, records without triplets: {no_triplets}")
    log(f"  categories: {len(per_category)}")

    log(write_jsonl(args.output, records))
    log(write_jsonl(args.train_output, [{k: r[k] for k in TRAIN_KEYS} for r in records]))

    report = {
        "settings": vars(args),
        "input_samples": len(input_data),
        "schema_rows_loaded": len(store.by_index),
        "duplicate_schema_indices": len(store.duplicates),
        "duplicate_schema_indices_examples": store.duplicates[:10],
        "records_written": len(records),
        "skipped_no_schema": len(missing),
        "skipped_no_schema_examples": missing[:10],
        "input_text_mismatch": len(text_mismatch),
        "input_text_mismatch_examples": text_mismatch[:10],
        "anchors": n_anchors,
        "triplets": n_triplets,
        "records_without_triplets": no_triplets,
        "records_per_category": dict(sorted(per_category.items())),
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"Report saved to {args.report}.txt and {args.report}.json")
    with open(args.report + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()