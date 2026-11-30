# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""Build the pipeline's input folders from an OSKGC split: long documents per category,
and each category's ontology files next to them.

    python scripts/prepare_data.py \\
        --data          build/linked/dev_full.jsonl \\
        --classes_dir   data/go-kgc/ontology/classes \\
        --relations_dir data/go-kgc/ontology/relations \\
        --out_dir       build/documents

writes <out_dir>/<split>/ (the split is taken from the file name, dev_full.jsonl -> dev, or
given with --split; the dataset release has the same folders in data/go-kgc/documents/):

    docs/<category>/<doc_id>.txt        documents of --texts_per_doc texts of the category
                                        (default 10), joined in the order of their number:
                                        docs/1_Airport/1_Airport_doc1.txt holds texts
                                        1_Airport_dev_1 ... dev_10, doc2 the next 10, ...
                                        (--texts_per_doc 0: one document per category,
                                        docs/1_Airport/1_Airport.txt)
    ontologies/<category>/<category>_classes.ttl, <category>_relations.ttl
                                        copies of the category's two ontology files: its
                                        classes and hierarchy, and its relations with their
                                        domains and ranges
    documents_source.jsonl              the documents' gold, for evaluate_all.py --source
    categories.txt                      the categories, one per line

The documents and their gold are built by go_kgc/documents.py, as build_window_prompts.py
builds them (with the same --texts_per_doc), so both give the same documents. A
document's text is written exactly, so the offsets of the gold and of the pipeline's
spans agree, and its file name is its ID (1_Airport_doc1.txt), which is also the
pipeline's document ID. Which texts a document holds, and where, is listed in its
`parts` in documents_source.jsonl.

--data can be the full data file of build/full/ or the linked one of
build/linked/ (written by add_links_to_data.py). Both give the same documents; with
the linked file, every entity anchor in documents_source.jsonl also carries its gold
link (wikipedia_pageid, wikidata_id, wikipedia_title, link_status) at its document span,
for evaluating the pipeline's linking on documents.

Then, per category, with its ontology and its own output folder:

    go-kgc run data/go-kgc/documents/dev/docs/1_Airport --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
        --out_dir kg_out/dev/1_Airport ...
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # go_kgc/ without pip install
from go_kgc.documents import build_documents, document_source_row


# Output names of a category's two ontology files
CLASSES_NAME = "{cat}_classes.ttl"
RELATIONS_NAME = "{cat}_relations.ttl"

# Input names tried in --classes_dir and --relations_dir, first match wins. The older
# names (<category>.ttl, <category>_constraints.ttl) keep earlier folders working.
CLASSES_INPUTS = ["{cat}_classes.ttl", "{cat}.ttl"]
RELATIONS_INPUTS = ["{cat}_relations.ttl", "{cat}_constraints.ttl"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find_input(folder, cat, patterns):
    """The category's file in `folder` under the first name of `patterns` that exists."""
    for p in patterns:
        f = Path(folder) / p.format(cat=cat)
        if f.is_file():
            return f
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="full data file of a split: build/linked/dev_full.jsonl (with gold links) "
                         "or build/full/dev_full.jsonl")
    ap.add_argument("--classes_dir", "--ontology_dir", dest="classes_dir", required=True,
                    help="folder of the categories' class files: <category>_classes.ttl "
                         "(or <category>.ttl)")
    ap.add_argument("--relations_dir", "--constraints_dir", dest="relations_dir", required=True,
                    help="folder of the categories' relation files: <category>_relations.ttl "
                         "(or <category>_constraints.ttl)")
    ap.add_argument("--out_dir", default="build/documents",
                    help="where the split's folder is written (default: build/documents)")
    ap.add_argument("--split", help="name of the split folder (default: from the file name, dev_full -> dev)")
    ap.add_argument("--texts_per_doc", type=int, default=10,
                    help="texts joined per document; 0 = all texts of a category in one document (default: 10)")
    a = ap.parse_args()

    split = a.split or Path(a.data).stem.replace("_full", "")
    out = Path(a.out_dir) / split
    if (out / "docs").exists() or (out / "ontologies").exists():
        raise SystemExit(f"{out} already has docs/ or ontologies/; remove them first, so no old file is left")
    records = read_jsonl(a.data)
    by_index = {r["index"]: r for r in records}
    docs = build_documents(records, a.texts_per_doc)

    per_cat, dropped, rows = Counter(), 0, []
    for d in docs:
        folder = out / "docs" / d["category"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{d['doc_id']}.txt").write_text(d["text"], encoding="utf-8")
        row, n = document_source_row(d, by_index)
        rows.append(row)
        dropped += n
        per_cat[d["category"]] += 1

    missing = []
    for cat in sorted(per_cat):
        target = out / "ontologies" / cat
        target.mkdir(parents=True, exist_ok=True)
        for folder, inputs, name in ((a.classes_dir, CLASSES_INPUTS, CLASSES_NAME),
                                     (a.relations_dir, RELATIONS_INPUTS, RELATIONS_NAME)):
            src = find_input(folder, cat, inputs)
            if src is None:
                missing.append(str(Path(folder) / inputs[0].format(cat=cat)))
                continue
            shutil.copy2(src, target / name.format(cat=cat))

    with open(out / "documents_source.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "categories.txt").write_text("\n".join(sorted(per_cat)) + "\n", encoding="utf-8")

    n_trip = sum(len(r["triplets"]) for r in rows)
    ents = [a for r in rows for a in r["anchors"] if a.get("anchor_type") == "entity"]
    n_linked = sum(a.get("wikipedia_pageid") is not None for a in ents)
    print(f"{len(records)} texts -> {len(docs)} documents in {len(per_cat)} categories "
          f"({n_trip} gold triplets; {dropped} repeated facts kept once)")
    if any("link_status" in a for a in ents):
        print(f"gold links: {n_linked} of {len(ents)} entity anchors have a Wikipedia page "
              f"({len(ents) - n_linked} NIL)")
    else:
        print("no gold links in --data (use build/linked/ to evaluate linking on documents)")
    print(f"-> {out}/docs/<category>/, {out}/ontologies/<category>/ "
          f"(<category>_classes.ttl, <category>_relations.ttl), "
          f"{out}/documents_source.jsonl, {out}/categories.txt")
    if missing:
        print(f"WARNING: {len(missing)} ontology files not found, e.g. {missing[:3]}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())