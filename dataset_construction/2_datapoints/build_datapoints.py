# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Build one JSON line per data entry of the OSKGC data files, with everything a prompt needs:

    {"index": "1_Airport_dev_3", "category": "1_Airport",
     "input_text": "Amsterdam Airport Schiphol is located in Haarlemmermeer.",
     "classes":   ["Aircraft", "Airline", "Airport", ...],                  # full category ontology
     "relations": [{"name": "location", "domain": ["ArchitecturalStructure", "Organisation"],
                    "range": ["ArchitecturalStructure", "Place"]}, ...],     # owl:unionOf -> list
     "hierarchy": [["Airport", "ArchitecturalStructure"], ...],             # [child, parent], category's own edges
     "triples":   [{"subject": "Amsterdam Airport Schiphol", "subject_type": "Airport",
                    "relation": "location", "object": "Haarlemmermeer", "object_type": "City"}],
     "entity_links": [{"entity_label": "Amsterdam Airport Schiphol",
                       "URI": "http://dbpedia.org/resource/Amsterdam_Airport_Schiphol"},
                      {"entity_label": "Haarlemmermeer", "URI": "http://dbpedia.org/resource/Haarlemmermeer"}]}

entity_links: every distinct entity (subject or object; literals are not linked) in order of first
appearance, with its gold DBpedia IRI; "URI": null when the gold entity is not a DBpedia resource
(e.g. OSKGC resource#People's_Party), i.e. the linking answer is NONE.

    python build_datapoints.py --data data/dev data/train data/test \
        --classes alignment/classes --relations alignment/relations \
        --alignments alignment/alignments --out_dir datapoints

A category's aligned ontology is two files, written by align_ontology.py:
    --classes   <category>_classes.ttl    classes, labels and the class hierarchy
    --relations <category>_relations.ttl  relations with their domains and ranges
Both are read together. The earlier layout still works: --ontologies (= --classes) with
<category>.ttl files, and --constraints (= --relations) with <category>_constraints.ttl files.
A category without any relations stops the run, so a missing relations file is not missed.

Names everywhere are the rdfs:label of the term in the aligned ontology (align_ontology.py gives
aligned terms DBpedia's spelling, e.g. youthClub); the full IRI of a class or relation is found
again by looking the name up in those same files.
Datatypes are written as xsd:<name> (e.g. "xsd:decimal") in ranges and in object_type.

The data files still use the original OSKGC IRIs (e.g. 1_Airport/relation#country). Each IRI is
translated to the aligned ontology by (1) the IRI itself if the ontology has it, (2) the
equivalences in --alignments (e.g. relation#country -> dbo:country, dbo:فلم -> dbo:Film),
(3) the same local name in the ontology. Anything still unresolved is kept by its local name
and listed in the report.

Text-valued relations: when a relation is an owl:DatatypeProperty in the aligned ontology
(e.g. made so by align_ontology.py --literal_relations) but the data has an entity IRI as its
object (res:04/22_Oostbaan, dbr:KACY), the object is written as a literal ("04/22 Oostbaan",
object_type = the relation's xsd range, else xsd:string) and is not added to entity_links.
The report counts these per relation.

Entities: subject / object are the entity name taken from the IRI (URL-decoded, "_" -> " "),
e.g. dbr:Amsterdam_Airport_Schiphol -> "Amsterdam Airport Schiphol"; literals keep their value
("3990"). --entity_iris adds subject_iri / object_iri (the gold IRIs, for entity linking).

Outputs in --out_dir: <data folder name>/<same relative path>.jsonl for every data file
(e.g. datapoints/dev/1_Airport.jsonl), and one report.md over all folders.
Requires: pip install rdflib
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

OSK = Namespace("https://HeraclesWang.github.io/OSKGC/structure#")
DBR = "http://dbpedia.org/resource/"
OSK_RES = "https://HeraclesWang.github.io/OSKGC/resource#"
EQUIV = (OWL.equivalentClass, OWL.equivalentProperty)

# File names tried for a category, first match wins (the second ones are the earlier layout)
CLASSES_INPUTS = ["{cat}_classes.ttl", "{cat}.ttl"]
RELATIONS_INPUTS = ["{cat}_relations.ttl", "{cat}_constraints.ttl"]


def find_input(folder, cat, patterns):
    """The category's file in `folder` under the first name of `patterns` that exists."""
    if folder is None:
        return None
    for p in patterns:
        f = folder / p.format(cat=cat)
        if f.is_file():
            return f
    return None


def local_name(iri):
    s = str(iri)
    return s.rsplit("#", 1)[1] if "#" in s else s.rsplit("/", 1)[1]


def entity_name(iri):
    s = str(iri)
    for prefix in (DBR, OSK_RES):                  # names may contain "/" (dbr:AC/DC, res:04/22_Oostbaan)
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    else:
        s = local_name(s)
    return unquote(s).replace("_", " ")


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


# ---------------------------------------------------------------- ontology side

class Ontology:
    def __init__(self, path, alignment_paths, constraint_paths=()):
        self.g = Graph()
        self.g.parse(path)
        for c in constraint_paths:                 # the relations file (or, earlier layout, the constraints)
            self.g.parse(c)
        self.align = {}
        for p in alignment_paths:
            a = Graph()
            a.parse(p)
            for s, pred, o in a:
                if pred in EQUIV:
                    self.align[s] = o
        g = self.g
        self.classes = {c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
        self.props = {p for k in (OWL.ObjectProperty, OWL.DatatypeProperty) for p in g.subjects(RDF.type, k)}
        # text-valued = declared ONLY as DatatypeProperty (a relation declared as both kinds,
        # e.g. season: an entity season or a year, keeps its entity objects)
        self.datatype_props = set(g.subjects(RDF.type, OWL.DatatypeProperty)) - set(g.subjects(RDF.type, OWL.ObjectProperty))
        self.by_local = defaultdict(set)
        for t in self.classes | self.props:
            self.by_local[local_name(t)].add(t)
        self.parents = defaultdict(set)
        for c, p in g.subject_objects(RDFS.subClassOf):
            if isinstance(c, URIRef) and isinstance(p, URIRef):
                self.parents[c].add(p)

    def name(self, t):
        if str(t).startswith(str(XSD)):
            return "xsd:" + local_name(t)
        lab = self.g.value(t, RDFS.label)
        return str(lab) if lab is not None else local_name(t)

    def members(self, t):
        """a class, or the members of an owl:unionOf class"""
        if isinstance(t, BNode):
            lst = self.g.value(t, OWL.unionOf)
            if lst is not None:
                return list(Collection(self.g, lst))
        return [t]

    def resolve(self, iri, pool):
        """data IRI -> term of this ontology (or None)"""
        if iri in pool:
            return iri
        if self.align.get(iri) in pool:
            return self.align[iri]
        hits = self.by_local.get(local_name(iri), set()) & pool
        return next(iter(hits)) if len(hits) == 1 else None

    def ancestors_or_self(self, c):
        seen, todo = {c}, [c]
        while todo:
            for p in self.parents.get(todo.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return seen

    def schema(self):
        g = self.g
        classes = sorted({self.name(c) for c in self.classes}, key=str.lower)
        relations = []
        for p in sorted(self.props, key=lambda t: self.name(t).lower()):
            dom = sorted({self.name(m) for d in g.objects(p, RDFS.domain) for m in self.members(d)})
            rng = sorted({self.name(m) for r in g.objects(p, RDFS.range) for m in self.members(r)})
            relations.append({"name": self.name(p), "domain": dom, "range": rng})
        hierarchy = sorted({(self.name(c), self.name(p)) for c, ps in self.parents.items()
                            if c in self.classes for p in ps}, key=lambda e: (e[0].lower(), e[1].lower()))
        return classes, relations, [list(e) for e in hierarchy]


# ---------------------------------------------------------------- data side

def category_of(entry):
    # https://HeraclesWang.github.io/OSKGC/data/1_Airport#1_Airport_dev_1 -> 1_Airport
    return str(entry).split("#", 1)[0].rstrip("/").rsplit("/", 1)[1]


def build_file(path, onto_dir, align_dir, cache, issues, stats, entity_iris, cons_dir=None):
    g = Graph()
    g.parse(path)
    rows = []
    for entry in sorted(g.subjects(RDF.type, OSK.DataEntry), key=lambda e: natural_key(local_name(e))):
        cat = category_of(entry)
        if cat not in cache:
            onto_path = find_input(onto_dir, cat, CLASSES_INPUTS)
            if onto_path is None:
                raise SystemExit(f"no classes file for {cat} in {onto_dir} "
                                 f"({' or '.join(p.format(cat=cat) for p in CLASSES_INPUTS)}), needed by {entry}")
            rel_path = find_input(cons_dir, cat, RELATIONS_INPUTS)
            aligns = sorted(align_dir.glob(f"{cat}_*.ttl")) if align_dir else []
            onto = Ontology(onto_path, aligns, [rel_path] if rel_path else [])
            if not onto.props:
                raise SystemExit(f"{cat}: no relations in {onto_path.name}"
                                 + (f" or {rel_path.name}" if rel_path else
                                    f", and no {RELATIONS_INPUTS[0].format(cat=cat)} in {cons_dir}"
                                    if cons_dir else "; pass --relations alignment/relations"))
            cache[cat] = (onto, onto.schema())
        onto, (classes, relations, hierarchy) = cache[cat]
        idx = local_name(entry)

        triples, links = [], {}
        for t in sorted(g.objects(entry, OSK.hasTriple), key=lambda t: natural_key(str(t))):
            s, p, o = g.value(t, OSK.subject), g.value(t, OSK.predicate), g.value(t, OSK.object)
            st, ot = g.value(t, OSK.subjectType), g.value(t, OSK.objectType)
            if s is None or p is None or o is None:
                issues["incomplete triple (skipped)"].append(f"{idx}: <{t}>")
                continue
            rel = onto.resolve(p, onto.props)
            s_cls = onto.resolve(st, onto.classes)
            # an entity object of a text-valued relation (DatatypeProperty in the aligned ontology,
            # e.g. runwayName after --literal_relations) is really a name / code: make it a literal
            if rel in onto.datatype_props and isinstance(o, URIRef):
                rngs = [r for r in onto.g.objects(rel, RDFS.range) if str(r).startswith(str(XSD))]
                o = Literal(entity_name(o), datatype=rngs[0] if len(rngs) == 1 else XSD.string)
                stats[f"to literal: {onto.name(rel)}"] += 1
            o_cls = None if isinstance(o, Literal) else onto.resolve(ot, onto.classes)
            for what, iri, hit in [("relation", p, rel), ("subject_type", st, s_cls)] + \
                    ([] if isinstance(o, Literal) else [("object_type", ot, o_cls)]):
                if hit is None:
                    issues["not in ontology"].append(f"{idx}: {what} <{iri}>")
            row = {
                "subject": entity_name(s),
                "subject_type": onto.name(s_cls) if s_cls is not None else local_name(st),
                "relation": onto.name(rel) if rel is not None else local_name(p),
                "object": str(o) if isinstance(o, Literal) else entity_name(o),
                "object_type": ("xsd:" + local_name(o.datatype if o.datatype else XSD.string)) if isinstance(o, Literal)
                               else (onto.name(o_cls) if o_cls is not None else local_name(ot)),
            }
            if entity_iris:
                row["subject_iri"] = str(s)
                row["object_iri"] = None if isinstance(o, Literal) else str(o)
            triples.append(row)
            for ent in (s, o):                          # entities only; literals are not linked
                if isinstance(ent, URIRef) and ent not in links:
                    links[ent] = {"entity_label": entity_name(ent),
                                  "URI": str(ent) if str(ent).startswith(DBR) else None}

            # bookkeeping for the report
            for role, ent in (("subject", s), ("object", o)):
                if isinstance(ent, URIRef):
                    kind = "dbr" if str(ent).startswith(DBR) else "oskgc_resource" if str(ent).startswith(OSK_RES) else "other"
                    stats[f"{role} {kind}"] += 1
                    if kind != "dbr":
                        issues[f"{role} not a DBpedia resource (linking target = NONE)"].append(f"{idx}: <{ent}>")
                else:
                    stats[f"{role} literal"] += 1
            if rel is not None:
                checks = [("domain", s_cls, list(onto.g.objects(rel, RDFS.domain)))]
                if o_cls is not None:
                    checks.append(("range", o_cls, list(onto.g.objects(rel, RDFS.range))))
                for axis, cls, allowed in checks:
                    allowed = {m for a in allowed for m in onto.members(a)}
                    if cls is not None and allowed and not (onto.ancestors_or_self(cls) & allowed):
                        issues[f"{axis} violated"].append(
                            f"{idx}: {onto.name(rel)} {axis} {sorted(onto.name(a) for a in allowed)}, got {onto.name(cls)}")

        rows.append({"index": idx, "category": cat, "input_text": str(g.value(entry, OSK.text)),
                     "classes": classes, "relations": relations, "hierarchy": hierarchy, "triples": triples,
                     "entity_links": list(links.values())})
        stats["entries"] += 1
        stats["triples"] += len(triples)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+",
                    help="one or more data folders (e.g. data/dev data/train data/test), searched recursively; "
                         "each is written to <out_dir>/<folder name>/")
    ap.add_argument("--classes", "--ontologies", dest="classes", required=True,
                    help="folder of the classes files: alignment/classes (<category>_classes.ttl; "
                         "the earlier alignment/updated_ontologies with <category>.ttl works too)")
    ap.add_argument("--relations", "--constraints", dest="relations", default=None,
                    help="folder of the relations files: alignment/relations (<category>_relations.ttl; "
                         "the earlier alignment/constraints with <category>_constraints.ttl works too)")
    ap.add_argument("--alignments", default=None, help="the alignment files (alignment/alignments)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--entity_iris", action="store_true", help="also write subject_iri / object_iri in each triple")
    args = ap.parse_args()

    onto_dir = Path(args.classes)
    align_dir = Path(args.alignments) if args.alignments else None
    cons_dir = Path(args.relations) if args.relations else None
    out_dir = Path(args.out_dir)
    jobs = []                                         # (data file, its output path, label in the report)
    for d in map(Path, args.data):
        found = sorted(d.rglob("*.ttl"), key=lambda p: natural_key(str(p)))
        if not found:
            ap.error(f"no .ttl files in {d}")
        for f in found:
            rel = Path(d.name) / f.relative_to(d)
            jobs.append((f, out_dir / rel.with_suffix(".jsonl"), str(rel)))

    cache, issues, total = {}, defaultdict(list), Counter()
    per_file = []
    for f, out, label in jobs:
        stats = Counter()
        rows = build_file(f, onto_dir, align_dir, cache, issues, stats, args.entity_iris, cons_dir)
        if not rows:
            print(f"{f}: no data entries, skipped", flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{label} -> {out}  ({stats['entries']} entries, {stats['triples']} triples)", flush=True)
        per_file.append((label, stats["entries"], stats["triples"]))
        total.update(stats)

    split_tot = defaultdict(lambda: [0, 0])
    for n, e, t in per_file:
        split_tot[Path(n).parts[0]][0] += e
        split_tot[Path(n).parts[0]][1] += t
    md = ["# Datapoint report", "", "| folder | entries | triples |", "|---|---|---|"]
    md += [f"| {k} | {e} | {t} |" for k, (e, t) in split_tot.items()]
    md += ["", "| file | entries | triples |", "|---|---|---|"]
    md += [f"| {n} | {e} | {t} |" for n, e, t in per_file]
    md += ["", "| entity values | count |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(total.items())
           if k not in ("entries", "triples") and not k.startswith("to literal")]
    lit = sorted((k[len("to literal: "):], v) for k, v in total.items() if k.startswith("to literal"))
    md += ["", f"## Entity objects written as literals, because the relation is text-valued ({sum(v for _, v in lit)})", ""]
    md += (["| relation | triples |", "|---|---|"] + [f"| {k} | {v} |" for k, v in lit]) if lit else ["None."]
    for title in ["incomplete triple (skipped)", "not in ontology", "domain violated", "range violated",
                  "subject not a DBpedia resource (linking target = NONE)",
                  "object not a DBpedia resource (linking target = NONE)"]:
        items = issues.get(title, [])
        md += ["", f"## {title} ({len(items)})", ""] + ([f"- {x}" for x in items] if items else ["None."])
    bare = sorted({f"{cat}:{r['name']}" for cat, (_, (_, rels, _)) in cache.items()
                   for r in rels if not r["domain"] and not r["range"]})
    if bare:
        md += ["", f"## Relations without domain and range ({len(bare)})", "",
               "Their domains and ranges are in the relations files: check that --relations points to "
               "alignment/relations.", ""] + [f"- {b}" for b in bare]
        print(f"WARNING: {len(bare)} relations have no domain/range (see report.md; missing --relations?)")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{total['entries']} entries, {total['triples']} triples; "
          + ", ".join(f"{k}: {len(v)}" for k, v in issues.items()) + f"\nreport: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()