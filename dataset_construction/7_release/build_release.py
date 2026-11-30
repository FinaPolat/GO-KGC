# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""Write the released GO-KGC data files: one record per text, with its ontology, anchors,
triplets, entities (with their mentions and links) and provenance.

    python dataset_construction/7_release/build_release.py \
        --data      build/full/{train,dev,test}_full.jsonl \
        --mentions  build/wiki_maps/entity_mentions_{train,dev,test}_full.jsonl \
        --anchored  build/anchors/final \
        --changes   build/datapoints_checked/changes.csv \
        --wiki_map  build/wiki_maps/dbpedia_uri_to_wikipedia.json \
        --corrections dataset_construction/7_release/release_corrections.json \
        --out       release/

Writes <out>/data/<split>.jsonl and <out>/prompts/extraction/<split>.jsonl (the
extraction prompt and target of each record, as used for training and evaluation).

A record:
    {"index": "1_Airport_dev_3", "split": "dev",
     "input_text": "Amsterdam Airport Schiphol is located in Haarlemmermeer.",
     "ontology": {"category": "1_Airport", "classes": [...], "relations": [{"name", "domain", "range"}],
                  "hierarchy": [[child, parent], ...]},
     "anchors":  [{"anchor_text", "anchor_type": entity|relation|literal, "span": [[start, end], ...]}],
     "triplets": [{"subject_grounding", "subject", "subject_type", "relation_grounding", "relation",
                   "object_grounding", "object", "object_type", "relation_cue": lexical|structural}],
     "entities": [{"label", "URI" (DBpedia, or null), "sameAs": [Wikipedia, Wikidata IRIs],
                   "status": linked|wikidata_only|dbpedia_only|nil, "reviewed": bool,
                   "mentions": [{"anchor_text", "span", "coreferent"}]}],
     "provenance": {"anchors": auto|human_fixed|human_accepted, "links_corrected": [...],
                    "release_corrections": [...]}}

Entity status (the KB a linker targets decides what counts as NIL):
    linked         DBpedia resource, Wikipedia page and Wikidata item
    wikidata_only  DBpedia resource and Wikidata item, no Wikipedia page of its own
    dbpedia_only   DBpedia resource only (e.g. its page was merged into another article)
    nil            no DBpedia resource, Wikipedia page or Wikidata item
reviewed: the DBpedia -> Wikipedia/Wikidata mapping was decided by hand.
Duplicate entries of the same entity in the source's entity_links are merged.

--corrections (release_corrections.json) fixes found by check_dataset.py after the
anchor review: a grounding moved to the right occurrence ("set_grounding"), or a gold
triplet that the text cannot ground removed ("delete_triplet"). The record's anchors,
entities and mentions are then derived again from its triplets (one mention per entity
anchor span, as in the pipeline), and each fix is listed in provenance.release_corrections.
The extraction prompts in prompts/ are written from the records as they were used for
training and evaluation, i.e. before these fixes.
"""
import copy
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

WIKIPEDIA = "https://en.wikipedia.org/?curid={}"
WIKIDATA = "http://www.wikidata.org/entity/{}"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def split_of(path):
    m = re.search(r"(train|dev|test)", Path(path).name)
    if not m:
        raise SystemExit(f"cannot tell the split of {path}")
    return m.group(1)


def entity_status(m):
    uri, page, qid = m["URI"] is not None, m["gold_pageid"] is not None, m["gold_wikidata_id"] is not None
    if uri and page and qid:
        return "linked"
    if uri and qid:
        return "wikidata_only"
    if uri:
        return "dbpedia_only"
    if not (page or qid):
        return "nil"
    raise ValueError(f"unexpected link combination: {m}")


def build_entities(r, mentions, problems):
    by_label = defaultdict(list)
    for m in mentions:
        by_label[m["mention"]].append(m)
    entities, seen = [], set()
    for link in r["entity_links"]:
        label = link["entity_label"]
        if label in seen:                                  # a duplicate entry of the same entity
            continue
        seen.add(label)
        ms = sorted(by_label.get(label, []), key=lambda m: m["span"][0][0])
        if not ms:
            problems["entity without mentions"].append(f"{r['index']}: {label}")
            continue
        keys = {(m["URI"], m["gold_pageid"], m["gold_wikidata_id"]) for m in ms}
        if len(keys) > 1 or ms[0]["URI"] != link["URI"]:
            problems["mentions of one entity disagree on its links"].append(f"{r['index']}: {label} {sorted(map(str, keys))}")
        m0 = ms[0]
        same_as = ([WIKIPEDIA.format(m0["gold_pageid"])] if m0["gold_pageid"] is not None else []) + \
                  ([WIKIDATA.format(m0["gold_wikidata_id"])] if m0["gold_wikidata_id"] is not None else [])
        entities.append({"label": label, "URI": link["URI"], "sameAs": same_as, "status": entity_status(m0),
                         "reviewed": any(m.get("mapping_status") in ("manual", "manual_nil") for m in ms),
                         "mentions": [{"anchor_text": m["anchor_text"], "span": m["span"],
                                       "coreferent": bool(m["is_coreferent"])} for m in ms]})
    unused = set(by_label) - seen
    if unused:
        problems["mentions of an entity not in entity_links"].append(f"{r['index']}: {sorted(unused)}")
    return entities


def apply_corrections(r, corrections, old_mentions, wiki_map):
    """r with the corrections applied; its anchors, entity_links and mentions derived anew."""
    r = copy.deepcopy(r)
    for c in [c for c in corrections if c["op"] == "set_grounding"]:
        r["triplets"][c["triplet"]][f"{c['role']}_grounding"] = c["anchor"]
    for c in sorted((c for c in corrections if c["op"] == "delete_triplet"), key=lambda c: -c["triplet"]):
        del r["triplets"][c["triplet"]]
    key = lambda a: (a["anchor_text"], a["anchor_type"], json.dumps(a["span"]))
    used = {}
    for t in r["triplets"]:
        for role in ("subject", "relation", "object"):
            used.setdefault(key(t[f"{role}_grounding"]), t[f"{role}_grounding"])
    r["anchors"] = sorted(used.values(), key=lambda a: (a["span"][0][0], a["anchor_type"]))
    uri_of = {e["entity_label"]: e["URI"] for e in r["entity_links"]}
    names = []
    for t in r["triplets"]:
        for role in ("subject", "object"):
            if t[f"{role}_grounding"]["anchor_type"] == "entity" and t[role] not in names:
                names.append(t[role])
    r["entity_links"] = [{"entity_label": n, "URI": uri_of[n]} for n in names]
    ids_of = {m["URI"]: m for m in old_mentions if m["URI"] is not None}
    canon = {}                                         # entity anchor span -> entity (the last triplet's)
    for t in r["triplets"]:
        for role in ("subject", "object"):
            g = t[f"{role}_grounding"]
            if g["anchor_type"] == "entity":
                canon[(g["anchor_text"], json.dumps(g["span"]))] = t[role]
    mentions = []
    for (text, span), name in sorted(canon.items(), key=lambda kv: json.loads(kv[0][1])[0][0]):
        uri = uri_of[name]
        src = ids_of.get(uri)
        if src is None and uri is not None:
            w = wiki_map.get(uri) or {}
            src = {"gold_pageid": w.get("wikipedia_pageid"), "gold_wikidata_id": w.get("wikidata_id"),
                   "mapping_status": w.get("status")}
        src = src or {"gold_pageid": None, "gold_wikidata_id": None, "mapping_status": None}
        mentions.append({"index": r["index"], "anchor_text": text, "span": json.loads(span), "mention": name,
                         "is_coreferent": text != name, "URI": uri, "gold_pageid": src["gold_pageid"],
                         "gold_wikidata_id": src["gold_wikidata_id"], "mapping_status": src["mapping_status"]})
    return r, mentions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--mentions", nargs="+", required=True)
    ap.add_argument("--anchored", required=True, help="folder with <split>_annotated_final.jsonl")
    ap.add_argument("--changes", required=True, help="changes.csv of check_entity_links.py apply")
    ap.add_argument("--wiki_map", help="dbpedia_uri_to_wikipedia.json (for entities new to a corrected record)")
    ap.add_argument("--corrections", help="release_corrections.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mentions = {split_of(p): p for p in a.mentions}
    changes = defaultdict(list)
    with open(a.changes, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            changes[row["index"]].append({"label": row["entity_label"], "type": row["entity_type"],
                                          "old_URI": row["old_uri"] or None, "new": row["new"],
                                          "decided_by": row["decided_by"]})
    corrections = defaultdict(list)
    for c in json.loads(Path(a.corrections).read_text(encoding="utf-8")) if a.corrections else []:
        corrections[c["index"]].append(c)
    wiki_map = json.loads(Path(a.wiki_map).read_text(encoding="utf-8")) if a.wiki_map else {}
    applied = set()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "prompts" / "extraction").mkdir(parents=True, exist_ok=True)
    problems, summary = defaultdict(list), {}
    for path in a.data:
        split = split_of(path)
        rows = read_jsonl(path)
        src = {r["index"]: r.get("annotation_source")
               for r in read_jsonl(Path(a.anchored) / f"{split}_annotated_final.jsonl")}
        by_idx = defaultdict(list)
        for m in read_jsonl(mentions[split]):
            by_idx[m["index"]].append(m)
        stats = Counter()
        with open(out / "data" / f"{split}.jsonl", "w", encoding="utf-8") as fd, \
                open(out / "prompts" / "extraction" / f"{split}.jsonl", "w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps({"index": r["index"], "messages": r["messages"], "completion": r["completion"]},
                                    ensure_ascii=False) + "\n")
                fixes = corrections.get(r["index"], [])
                if fixes:
                    r, by_idx[r["index"]] = apply_corrections(r, fixes, by_idx[r["index"]], wiki_map)
                    applied.add(r["index"])
                    stats["records corrected at release"] += 1
                entities = build_entities(r, by_idx[r["index"]], problems)
                if src.get(r["index"]) is None:
                    problems["record without anchor provenance"].append(r["index"])
                rec = {"index": r["index"], "split": split, "input_text": r["input_text"],
                       "ontology": {"category": r["category"], "classes": r["classes"],
                                    "relations": r["relations"], "hierarchy": r["hierarchy"]},
                       "anchors": r["anchors"], "triplets": r["triplets"], "entities": entities,
                       "provenance": {"anchors": src.get(r["index"]), "links_corrected": changes.get(r["index"], []),
                                      "release_corrections": [{k: v for k, v in c.items() if k != "index"} for c in fixes]}}
                fd.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["records"] += 1
                stats["triplets"] += len(r["triplets"])
                stats["entities"] += len(entities)
                stats["duplicate entity entries merged"] += len(r["entity_links"]) - len({e["entity_label"] for e in r["entity_links"]})
                for e in entities:
                    stats[f"entities {e['status']}"] += 1
                    stats["entities reviewed"] += e["reviewed"]
                    stats["mentions"] += len(e["mentions"])
                    stats["mentions coreferent"] += sum(m["coreferent"] for m in e["mentions"])
                stats[f"records anchors {src.get(r['index'])}"] += 1
                stats["records with corrected links"] += bool(changes.get(r["index"]))
        summary[split] = dict(stats)
        print(f"{split}: " + ", ".join(f"{k} {v}" for k, v in stats.items()), flush=True)
    (out / "data" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    missing = sorted(set(corrections) - applied)
    if missing:
        problems["corrections for records not in the data"] = missing
    for k, v in problems.items():
        print(f"PROBLEM {k} ({len(v)}): " + "; ".join(v[:5]))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
