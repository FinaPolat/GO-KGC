"""Synthetic long documents: the texts of one category joined into documents.

Used to test how the extraction model works on text longer than one OSKGC
sample. The gold of a document is the union of its texts' gold, with every span
shifted to document offsets, so the usual evaluation applies unchanged.
"""
import collections
import copy
import json

ROLES = ("subject", "relation", "object")


def category_of(record):
    return record.get("category") or record["index"].rsplit("_", 2)[0]


def record_number(index):
    tail = index.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def build_documents(records, texts_per_doc=10, sep=" "):
    """[{doc_id, category, text, parts: [{index, start, end}]}].

    Documents of texts_per_doc texts (default 10), with IDs 1_Airport_doc1,
    1_Airport_doc2, ... (doc<n> is a group number: doc3 holds the category's 21st to 30th
    text, not the text with index 1_Airport_dev_3); texts_per_doc 0 or None: one document
    per category, holding all its texts, with the category as its ID (1_Airport).
    Anchors keep all their fields, so gold links (wikipedia_pageid, wikidata_id, ...)
    of a linked data file are carried into the document with the shifted span.
    Texts are sorted by their number within the category (1_Airport_dev_3 -> 3),
    so the documents don't depend on the order of the input file."""
    by_cat = collections.defaultdict(list)
    for r in records:
        by_cat[category_of(r)].append(r)
    docs = []
    for cat in sorted(by_cat):
        recs = sorted(by_cat[cat], key=lambda r: (record_number(r["index"]), r["index"]))
        size = texts_per_doc or len(recs)
        for k in range(0, len(recs), size):
            text, parts = "", []
            for r in recs[k:k + size]:
                if text:
                    text += sep
                parts.append({"index": r["index"], "start": len(text),
                              "end": len(text) + len(r["input_text"])})
                text += r["input_text"]
            doc_id = cat if not texts_per_doc else f"{cat}_doc{k // size + 1}"
            docs.append({"doc_id": doc_id, "category": cat,
                         "text": text, "parts": parts})
    return docs


def shift(spans, offset):
    return [[s + offset, e + offset] for s, e in spans or []]


def document_gold(doc, records_by_index):
    """Gold anchors and triplets of a document, spans in document offsets.

    A fact stated in several texts of the document is kept once (the first), as
    the merged predictions keep it once; otherwise recall could never reach 1.
    Returns anchors, triplets, number of duplicate triplets dropped."""
    from .chunking import triple_key
    anchors, triplets, seen, dropped = [], [], set(), 0
    for p in doc["parts"]:
        r = records_by_index[p["index"]]
        for a in r.get("anchors", []):
            anchors.append({**a, "span": shift(a.get("span"), p["start"])})
        for t in r.get("triplets", []):
            t = copy.deepcopy(t)
            for role in ROLES:
                g = t.get(f"{role}_grounding") or {}
                if "span" in g:
                    g["span"] = shift(g["span"], p["start"])
            if triple_key(t) in seen:
                dropped += 1
                continue
            seen.add(triple_key(t))
            triplets.append(t)
    return anchors, triplets, dropped


def unique_links(records):
    """The entity links of several records, each once, in order."""
    seen, out = set(), []
    for r in records:
        for link in r.get("entity_links") or []:
            key = json.dumps(link, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(link)
    return out


def document_source_row(doc, records_by_index):
    """The gold record of a document, in the format of the full data file (the --source
    of evaluate_all.py): index, category, input_text, anchors, triplets, the category's
    schema, entity_links, and parts (the texts it is made of, with their offsets).
    Returns (row, number of repeated facts kept once)."""
    first = records_by_index[doc["parts"][0]["index"]]
    anchors, triplets, dropped = document_gold(doc, records_by_index)
    row = {"index": doc["doc_id"], "category": doc["category"], "input_text": doc["text"],
           "anchors": anchors, "triplets": triplets,
           "classes": first.get("classes") or first.get("entity_types"),
           "relations": first.get("relations"), "hierarchy": first.get("hierarchy"),
           "entity_links": unique_links(records_by_index[p["index"]] for p in doc["parts"]),
           "parts": doc["parts"]}
    return row, dropped