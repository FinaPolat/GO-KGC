# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""Consistency checks of the GO-KGC dataset: records, anchors, triplets, schema and links.

    python dataset_construction/7_release/check_dataset.py --data release/data/{train,dev,test}.jsonl

    python dataset_construction/7_release/check_dataset.py \
        --data      build/full/{train,dev,test}_full.jsonl \
        --mentions  build/wiki_maps/entity_mentions_{train,dev,test}_full.jsonl \
        [--datapoints build/datapoints_checked] [--report check_report.md]

--data takes either the released records (build_release.py: "ontology" and "entities",
with the mentions inside the entities) or the source <split>_full.jsonl files with their
separate entity_mentions files. Every check is counted; a failed check lists up to --examples cases. Exit code 1 if any
check that must hold ("error") fails; "warning" checks are reported only.

Records
  - unique index; index = <category>_<split>_<n>; split of the index = split of the file
Anchors (record "anchors" and the groundings inside each triplet)
  - every span lies inside the text and input_text[start:end] == anchor_text
  - anchor_type is entity / relation / literal
  - every grounding of a triplet is one of the record's anchors (same text, type and spans)
  - an entity anchor span grounds one entity only (a linker gets one mention per span)
Triplets
  - relation is in the record's relations; subject_type / object_type are classes of the
    record (or xsd: datatypes for literal objects)
  - domain and range hold through the record's hierarchy
  - an xsd: object_type goes with a literal object grounding, a class with an entity grounding
Entity links
  - entity_links holds exactly the entities (non-literal subjects and objects) of the triplets
  - URI is a DBpedia resource IRI or null
Mentions (one row per entity mention, with Wikipedia page ID and Wikidata QID)
  - every mention belongs to a record and its span is an entity anchor of that record
  - its URI equals the record's entity_links URI of the same entity
  - every entity anchor of the record has a mention row
  - the mapping status is consistent: no Wikipedia page ID <=> NIL
With --datapoints (the checked datapoints before anchoring)
  - same text and the same gold triples (subject, relation, object and types) per record
"""
import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANCHOR_TYPES = {"entity", "relation", "literal"}
DBR = "http://dbpedia.org/resource/"
INDEX_RE = re.compile(r"^(?P<cat>\d+_[A-Za-z]+)_(?P<split>train|dev|test)_(?P<n>\d+)$")


class Checks:
    def __init__(self, examples):
        self.n, self.fail, self.ex, self.level, self.max = Counter(), Counter(), defaultdict(list), {}, examples

    def __call__(self, name, ok, example="", level="error"):
        self.level[name] = level
        self.n[name] += 1
        if not ok:
            self.fail[name] += 1
            if len(self.ex[name]) < self.max:
                self.ex[name].append(example)
        return ok

    def errors(self):
        return sum(v for k, v in self.fail.items() if self.level[k] == "error")

    def report(self):
        lines = ["| check | level | checked | failed |", "|---|---|---|---|"]
        for k in self.n:
            lines.append(f"| {k} | {self.level[k]} | {self.n[k]} | {self.fail[k]} |")
        for k in self.n:
            if self.fail[k]:
                lines += ["", f"### {k} ({self.fail[k]})", ""] + [f"- {e}" for e in self.ex[k]]
        return "\n".join(lines)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def split_of(path):
    m = re.search(r"(train|dev|test)", Path(path).name)
    return m.group(1) if m else None


def spans_key(a):
    return (a["anchor_text"], a["anchor_type"], tuple(tuple(s) for s in a["span"]))


def ancestors_or_self(c, parents):
    seen, todo = {c}, [c]
    while todo:
        for p in parents.get(todo.pop(), ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


STATUS = {(True, True, True): "linked", (True, False, True): "wikidata_only",
          (True, False, False): "dbpedia_only", (False, False, False): "nil"}


def from_release(rec, C):
    """A released record -> (the source-file shape, its mention rows), checking its entities."""
    r = {**rec, **{k: rec["ontology"][k] for k in ("category", "classes", "relations", "hierarchy")},
         "entity_links": [{"entity_label": e["label"], "URI": e["URI"]} for e in rec["entities"]]}
    mentions = []
    for e in rec["entities"]:
        page = next((s.rsplit("=", 1)[1] for s in e["sameAs"] if "wikipedia.org/?curid=" in s), None)
        qid = next((s.rsplit("/", 1)[1] for s in e["sameAs"] if "wikidata.org/entity/" in s), None)
        C("entity status matches its links", STATUS.get((e["URI"] is not None, page is not None, qid is not None)) == e["status"],
          f"{rec['index']}: {e['label']} {e['status']} URI={e['URI']} sameAs={e['sameAs']}")
        C("entity has a mention", bool(e["mentions"]), f"{rec['index']}: {e['label']}")
        for m in e["mentions"]:
            C("coreferent = anchor text differs from the label", m["coreferent"] == (m["anchor_text"] != e["label"]),
              f"{rec['index']}: {m['anchor_text']!r} for {e['label']!r}", level="warning")
            mentions.append({"index": rec["index"], "anchor_text": m["anchor_text"], "span": m["span"],
                             "mention": e["label"], "is_coreferent": m["coreferent"], "URI": e["URI"],
                             "gold_pageid": page, "gold_wikidata_id": qid,
                             "mapping_status": "manual" if e["reviewed"] and page is not None else
                                               "manual_nil" if e["reviewed"] else "ok" if page is not None else None})
    return r, mentions


def check_record(r, split, C, stats):
    idx, text = r["index"], r["input_text"]
    m = INDEX_RE.match(idx)
    C("index has the form <category>_<split>_<n>", bool(m), idx)
    if m:
        C("index category = category", m["cat"] == r["category"], f"{idx}: {r['category']}")
        C("index split = file split", m["split"] == split, f"{idx} in {split}")

    anchors = {}
    for a in r["anchors"]:
        C("anchor type known", a["anchor_type"] in ANCHOR_TYPES, f"{idx}: {a}")
        parts = a["anchor_text"].split(" ... ")         # a discontinuous anchor: one span per part
        if len(a["span"]) > 1 and len(parts) == len(a["span"]):
            stats["anchors discontinuous"] += 1
            expect = parts
        else:                                            # one part, possibly at several places
            expect = [a["anchor_text"]] * len(a["span"])
        for (s, e), part in zip(a["span"], expect):
            ok = 0 <= s < e <= len(text) and text[s:e] == part
            C("anchor span matches its text", ok, f"{idx}: {part!r} at {s}-{e} reads {text[s:e]!r}")
        anchors[spans_key(a)] = a
        stats[f"anchors {a['anchor_type']}"] += 1

    classes = set(r["classes"])
    rels = {x["name"]: x for x in r["relations"]}
    parents = defaultdict(set)
    for c, p in r["hierarchy"]:
        parents[c].add(p)
    entities, grounds = set(), defaultdict(set)
    for t in r["triplets"]:
        stats["triplets"] += 1
        stats[f"relation_cue {t.get('relation_cue')}"] += 1
        for role in ("subject", "relation", "object"):
            g = t[f"{role}_grounding"]
            C("triplet grounding is a record anchor", spans_key(g) in anchors, f"{idx}: {role} {g}")
        if t["subject_grounding"]["anchor_text"] != t["subject"] or (
                t["object_grounding"]["anchor_type"] == "entity" and t["object_grounding"]["anchor_text"] != t["object"]):
            stats["triplets with an anchor that differs from the entity name"] += 1
        rel = rels.get(t["relation"])
        C("relation in the record's schema", rel is not None, f"{idx}: {t['relation']}")
        C("subject_type is a class of the record", t["subject_type"] in classes, f"{idx}: {t['subject_type']}")
        literal = t["object_type"].startswith("xsd:")
        C("object_type is a class or an xsd: datatype", literal or t["object_type"] in classes, f"{idx}: {t['object_type']}")
        og = t["object_grounding"]["anchor_type"]
        C("literal object <=> literal grounding", literal == (og == "literal"),
          f"{idx}: {t['object']!r} type {t['object_type']} grounding {og}")
        C("relation grounding has type relation", t["relation_grounding"]["anchor_type"] == "relation", f"{idx}: {t['relation_grounding']}")
        C("subject grounding has type entity", t["subject_grounding"]["anchor_type"] == "entity", f"{idx}: {t['subject_grounding']}")
        if rel is not None:
            if rel["domain"]:
                C("domain holds", bool(ancestors_or_self(t["subject_type"], parents) & set(rel["domain"])),
                  f"{idx}: {t['relation']} domain {rel['domain']}, got {t['subject_type']}")
            if rel["range"] and not literal:
                C("range holds", bool(ancestors_or_self(t["object_type"], parents) & set(rel["range"])),
                  f"{idx}: {t['relation']} range {rel['range']}, got {t['object_type']}")
            if literal and rel["range"]:
                C("literal object_type in the relation's range", t["object_type"] in rel["range"],
                  f"{idx}: {t['relation']} range {rel['range']}, got {t['object_type']}", level="warning")
        entities.add(t["subject"])
        if not literal:
            entities.add(t["object"])
        for role in ("subject", "object"):
            g = t[f"{role}_grounding"]
            if g["anchor_type"] == "entity":
                grounds[spans_key(g)].add(t[role])
    for k, names in grounds.items():
        C("an entity anchor span grounds one entity", len(names) == 1, f"{idx}: {k[0]!r} {list(k[2])} -> {sorted(names)}")

    labels = [e["entity_label"] for e in r["entity_links"]]
    uris = defaultdict(set)
    for e in r["entity_links"]:
        uris[e["entity_label"]].add(e["URI"])
    C("entity_links: one URI per entity name", all(len(v) == 1 for v in uris.values()),
      f"{idx}: {dict((k, sorted(map(str, v))) for k, v in uris.items() if len(v) > 1)}")
    C("entity_links has no duplicate entry", len(labels) == len(set(labels)), f"{idx}: {labels}", level="warning")
    C("entity_links = entities of the triplets", set(labels) == entities,
      f"{idx}: links only {sorted(set(labels) - entities)}, triplets only {sorted(entities - set(labels))}")
    for e in r["entity_links"]:
        C("link URI is a DBpedia resource or null", e["URI"] is None or e["URI"].startswith(DBR), f"{idx}: {e}")
        stats["entity links"] += 1
        stats["entity links without DBpedia URI"] += e["URI"] is None
    return anchors


def check_mentions(records, mentions, C, stats):
    by_idx = defaultdict(list)
    for m in mentions:
        by_idx[m["index"]].append(m)
    for m in mentions:
        r = records.get(m["index"])
        if not C("mention belongs to a record", r is not None, m["index"]):
            continue
        text = r["input_text"]
        mparts = m["anchor_text"].split(" ... ")
        mexpect = mparts if len(m["span"]) > 1 and len(mparts) == len(m["span"]) else [m["anchor_text"]] * len(m["span"])
        for (s, e), part in zip(m["span"], mexpect):
            C("mention span matches its anchor text", text[s:e] == part,
              f"{m['index']}: {m['anchor_text']!r} at {s}-{e} reads {text[s:e]!r}")
        ent_anchor = {(a["anchor_text"], tuple(map(tuple, a["span"]))) for a in r["anchors"] if a["anchor_type"] == "entity"}
        C("mention is an entity anchor of the record", (m["anchor_text"], tuple(map(tuple, m["span"]))) in ent_anchor,
          f"{m['index']}: {m['anchor_text']!r} {m['span']}")
        link = {e["entity_label"]: e["URI"] for e in r["entity_links"]}
        C("mention's entity is in entity_links", m["mention"] in link, f"{m['index']}: {m['mention']!r}")
        if m["mention"] in link:
            C("mention URI = entity_links URI", link[m["mention"]] == m["URI"],
              f"{m['index']}: {m['mention']!r} mention {m['URI']} vs record {link[m['mention']]}")
        status, pid, qid = m.get("mapping_status"), m.get("gold_pageid"), m.get("gold_wikidata_id")
        stats[f"mentions status {status}"] += 1
        stats["mentions"] += 1
        stats["mentions coreferent"] += bool(m.get("is_coreferent"))
        stats["mentions without Wikipedia page (NIL)"] += pid is None
        stats["mentions NIL in Wikipedia but with a Wikidata QID"] += pid is None and qid is not None
        stats["mentions without DBpedia URI"] += m["URI"] is None
        C("no DBpedia URI => no Wikipedia page", m["URI"] is not None or pid is None, f"{m['index']}: {m}")
        C("Wikipedia page ID <=> status ok/manual", (pid is not None) == (status in ("ok", "manual")),
          f"{m['index']}: {m['mention']!r} status {status}, page {pid}, QID {qid}", level="warning")
    for idx, r in records.items():
        got = {(m["anchor_text"], tuple(map(tuple, m["span"]))) for m in by_idx.get(idx, [])}
        for a in r["anchors"]:
            if a["anchor_type"] == "entity":
                C("every entity anchor has a mention row", (a["anchor_text"], tuple(map(tuple, a["span"]))) in got,
                  f"{idx}: {a['anchor_text']!r} {a['span']}")


def check_against_datapoints(records, folder, split, C):
    old = {}
    for f in glob.glob(str(Path(folder) / split / "*.jsonl")):
        for r in read_jsonl(f):
            old[r["index"]] = r
    key = lambda t, o: (t["subject"], t["relation"].lower(), t["object"], t["subject_type"], t["object_type"])
    for idx, r in records.items():
        o = old.get(idx)
        if not C("record is in the checked datapoints", o is not None, idx):
            continue
        C("same text as the checked datapoints", o["input_text"] == r["input_text"], idx)
        a = Counter(key(t, None) for t in r["triplets"])
        b = Counter(key(t, None) for t in o["triples"])
        deleted = sum(c["op"] == "delete_triplet" for c in (r.get("provenance") or {}).get("release_corrections", []))
        explained = deleted and not (a - b) and sum((b - a).values()) == deleted
        C("same gold triples as the checked datapoints", a == b or explained,
          f"{idx}: only final {sorted((a - b).elements())}, only datapoints {sorted((b - a).elements())}")
        if explained:
            C("triples removed by a recorded release correction", False, f"{idx}: {sorted((b - a).elements())}", level="warning")
    missing = sorted(set(old) - set(records))
    C("checked datapoints missing from the final data (rejected in review)", not missing,
      ", ".join(missing), level="warning")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="<split>_full.jsonl files")
    ap.add_argument("--mentions", nargs="+", default=[], help="entity_mentions_<split>_full.jsonl files")
    ap.add_argument("--datapoints", help="datapoints_checked/ (folders train/, dev/, test/)")
    ap.add_argument("--report", default="check_report.md")
    ap.add_argument("--examples", type=int, default=10)
    a = ap.parse_args()

    C, out = Checks(a.examples), ["# GO-KGC dataset checks", ""]
    mentions_of = {split_of(p): p for p in a.mentions}
    totals = {}
    for path in a.data:
        split = split_of(path)
        rows = read_jsonl(path)
        release_mentions = None
        if rows and "ontology" in rows[0]:                 # released records
            conv = [from_release(x, C) for x in rows]
            rows, release_mentions = [r for r, _ in conv], [m for _, ms in conv for m in ms]
        stats = Counter(records=len(rows))
        idx = Counter(r["index"] for r in rows)
        C("index is unique", all(v == 1 for v in idx.values()), [k for k, v in idx.items() if v > 1][:5])
        records = {r["index"]: r for r in rows}
        for r in rows:
            check_record(r, split, C, stats)
        if release_mentions is not None:
            check_mentions(records, release_mentions, C, stats)
        elif split in mentions_of:
            check_mentions(records, read_jsonl(mentions_of[split]), C, stats)
        if a.datapoints:
            check_against_datapoints(records, a.datapoints, split, C)
        totals[split] = stats
        print(f"{split}: {len(rows)} records checked", flush=True)

    keys = sorted({k for s in totals.values() for k in s})
    out += ["## Counts", "", "| | " + " | ".join(totals) + " |", "|---" * (len(totals) + 1) + "|"]
    out += [f"| {k} | " + " | ".join(str(totals[s].get(k, 0)) for s in totals) + " |" for k in keys]
    out += ["", "## Checks", "", C.report()]
    Path(a.report).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{C.errors()} error(s); report: {a.report}")
    sys.exit(1 if C.errors() else 0)


if __name__ == "__main__":
    main()
