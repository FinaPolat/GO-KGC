# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Align the OSKGC category ontologies to the DBpedia ontology (dbo:).

For every category .ttl file it
  * proposes owl:equivalentClass for local classes (cls:Band -> dbo:Band) and
    owl:equivalentProperty for local relations (rel:birthPlace -> dbo:birthPlace),
    matched by local name / label, and checks that the DBpedia term exists;
  * checks the property kind (Object vs Datatype) against DBpedia;
  * lists relations with several rdfs:domain / rdfs:range values (RDFS reads them
    as an intersection, which is almost never what was meant);
  * writes one alignment file per category (the original files are not changed)
    and a report (CSV + Markdown) for you to review.

    # the DBpedia ontology (any rdflib-readable format: .ttl, .owl, .nt)
    curl -L -o dbo.ttl https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl

    python align_ontology.py --ontologies path/to/ontologies --dbpedia dbo.ttl --out_dir alignment

Outputs in --out_dir (the updated ontology of a category is written as two files):
  classes/<category>_classes.ttl
                                     the category's classes: the ontology header, class
                                     declarations, labels and the class hierarchy (rdfs:subClassOf),
                                     with every aligned class replaced by its dbo: IRI
  relations/<category>_relations.ttl the category's relations: declarations (Object / Datatype),
                                     labels, domains and ranges, with every aligned relation
                                     replaced by its dbo: IRI. Declares its own ontology
                                     (<ontology>/relations) that owl:imports the classes ontology
  alignments/<category>_dbpedia_alignment.ttl
                                     equivalences that passed the checks
  Unmatched and kind-mismatch terms keep their local IRI; --keep_local_iris keeps all local IRIs.
  No owl:equivalentClass/Property in the classes and relations files: those are only in the
  alignment files. With --union_domain_range, several domains / ranges of one property are
  merged into one owl:unionOf class.
  classes/hierarchy.ttl              with --hierarchy: the unified hierarchy with the same
                                     replacements and no equivalences
  alignments/hierarchy_alignment.ttl its equivalences: hierarchy class -> dbo:, and hierarchy
                                     class -> category class where the two IRIs still differ
  hierarchy_report.csv / .md         every hierarchy class and subClassOf edge vs DBpedia's tree
  alignment_report.csv               one row per class / relation, with a status
  alignment_report.md                the same, grouped by what needs your decision

Labels follow DBpedia's spelling: an aligned term whose label differs from the DBpedia name only
in letter case (rel:youthclub "youthclub" -> dbo:youthClub) gets DBpedia's name as its label,
and alignment_report.md lists every such change (--keep_labels turns this off). The data must
use the new names too.

--literal_relations FILE: relations whose values are names / codes / titles (runwayName,
icaoLocationIdentifier, ...) become owl:DatatypeProperty with range xsd:string before the
alignment, so e.g. rel:longName then matches the text-valued dbo:longName.

--class_corrections FILE: hierarchy fixes applied to every category ontology and to the
hierarchy before the alignment, e.g.
    parent Architect Person     # replace Architect's parent(s) with Person (dbo:Person is
                                # declared, with its parents from the corrected --hierarchy,
                                # if the ontology lacks it)
    local  Family               # dbo:Family means a human family; the data means the plant rank,
                                # so it becomes <ontology>/class#Family and is not re-aligned
    domain bedCount Hospital    # replace the domain (several classes -> owl:unionOf)
    range  discoverer Person Place Work Project
    add    AthleticFunction PersonFunction 1_Athlete   # declare a class the data uses but the
                                # category ontology lacks (as a local class under the parent)
Every change is listed in corrections_report.md.

Domains and ranges, including OSKGC's own domains and ranges for dbo: properties, are only in
the relations files, so the classes files state nothing about DBpedia's properties. Class
edges between dbo: classes that DBpedia's tree does not have are reported (the corrections
should leave none). Read a category's two files together: the relations file imports the
classes file. (--split_constraints, the earlier layout, is no longer needed and is ignored.)

Status values in the report:
  ok_dbo            the term already is a dbo: IRI and exists in DBpedia
  missing_dbo       the term is a dbo: IRI that DBpedia does not define
  aligned           equivalence written
  kind_mismatch     the DBpedia property has the other kind (Object vs Datatype); NOT written
  no_match          nothing in dbo:; a dbp: (raw infobox) IRI is suggested, unchecked
Requires: pip install rdflib
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

DBO = Namespace("http://dbpedia.org/ontology/")
DBP = Namespace("http://dbpedia.org/property/")
PROP_KINDS = {OWL.ObjectProperty: "object", OWL.DatatypeProperty: "datatype"}
EQUIV = (OWL.equivalentClass, OWL.equivalentProperty)


def local_name(iri):
    s = str(iri)
    for sep in ("#", "/"):
        if sep in s:
            s = s.rsplit(sep, 1)[1]
    return s


def load_dbpedia(path):
    g = Graph()
    g.parse(path)
    classes, props = {}, {}
    for c in g.subjects(RDF.type, OWL.Class):
        if str(c).startswith(str(DBO)):
            classes[local_name(c)] = c
    for kind_iri, kind in PROP_KINDS.items():
        for p in g.subjects(RDF.type, kind_iri):
            if str(p).startswith(str(DBO)):
                props[local_name(p)] = {
                    "iri": p, "kind": kind,
                    "domain": sorted(local_name(d) for d in g.objects(p, RDFS.domain)),
                    "range": sorted(local_name(r) for r in g.objects(p, RDFS.range)),
                }
    # rdf:Property without an OWL kind (rare in dbo:)
    for p in g.subjects(RDF.type, RDF.Property):
        if str(p).startswith(str(DBO)) and local_name(p) not in props:
            props[local_name(p)] = {"iri": p, "kind": "unknown", "domain": [], "range": []}
    parents = defaultdict(set)
    for c, p in g.subject_objects(RDFS.subClassOf):
        if isinstance(c, URIRef) and isinstance(p, URIRef):
            parents[c].add(p)
    print(f"DBpedia ontology: {len(classes)} classes, {len(props)} properties", flush=True)
    return classes, props, parents


def ancestors(c, parents):
    seen, todo = set(), [c]
    while todo:
        for p in parents.get(todo.pop(), ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


def read_class_corrections(path):
    """lines:  parent <Class> <NewParent>  |  local <Class>
            domain <relation> <Class> [<Class> ...]  |  range <relation> <Class or xsd:type> [...]
            add <Class> <Parent> [<category> ...]   (a missing local class; all categories if none named)
    ('#' starts a comment)"""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        if parts[0] == "parent" and len(parts) == 3:
            out.append(("parent", parts[1], parts[2]))
        elif parts[0] == "local" and len(parts) == 2:
            out.append(("local", parts[1]))
        elif parts[0] in ("domain", "range") and len(parts) >= 3:
            out.append((parts[0], parts[1], parts[2:]))
        elif parts[0] == "add" and len(parts) >= 3:
            out.append(("add", parts[1], parts[2], parts[3:]))
        else:
            raise SystemExit(f"{path}:{n}: expected 'parent <Class> <NewParent>', 'local <Class>', "
                             f"'domain <relation> <Class>...', 'range <relation> <Class>...' or "
                             f"'add <Class> <Parent> [<category> ...]', got: {line}")
    return out


def classes_named(g, name):
    return [c for c in set(g.subjects(RDF.type, OWL.Class))
            if isinstance(c, URIRef) and (label_or_name(g, c) == name or local_name(c) == name)]


def apply_class_corrections(g, corrections, dbo_classes, chain_parents, where, log):
    """edits g in place; returns the IRIs of classes made local (they must not be re-aligned).
    A new parent the ontology lacks is declared together with its parents from chain_parents
    (the corrected OSKGC hierarchy when given, else DBpedia), up to a class the ontology has
    or a root."""
    localized = set()

    def class_iri(name):
        """a class of this ontology by name, else the dbo: class (declared, with its parents)"""
        if name.startswith("xsd:"):
            return XSD[name[4:]]
        found = classes_named(g, name)
        if found:
            return found[0]
        if name not in dbo_classes:
            raise SystemExit(f"correction: class '{name}' is neither in {where} nor in DBpedia")
        cur = first = dbo_classes[name]
        while (cur, RDF.type, OWL.Class) not in g:
            g.add((cur, RDF.type, OWL.Class))
            g.add((cur, RDFS.label, Literal(local_name(cur))))
            ups = sorted(u for u in chain_parents.get(cur, ()) if str(u).startswith(str(DBO)))
            if not ups:
                break
            g.add((cur, RDFS.subClassOf, ups[0]))
            cur = ups[0]
        return first

    def drop_bnode(b):                              # an old owl:unionOf class and its RDF list
        for _, p_, o_ in list(g.triples((b, None, None))):
            g.remove((b, p_, o_))
            if isinstance(o_, BNode):
                drop_bnode(o_)

    onto = g.value(predicate=RDF.type, object=OWL.Ontology)
    cls_ns = str(onto).rstrip("/#") + "/class#" if onto is not None else None
    added = set()
    for corr in corrections:
        if corr[0] == "add":
            _, name, parent_name, cats = corr
            if (cats and where not in cats) or where == "hierarchy" or classes_named(g, name):
                continue                           # not this file, or the class is already there
            if cls_ns is None:
                raise SystemExit(f"{where}: no owl:Ontology IRI to build a local class IRI from")
            new = URIRef(cls_ns + name)
            g.add((new, RDF.type, OWL.Class))
            g.add((new, RDFS.label, Literal(name)))
            g.add((new, RDFS.subClassOf, class_iri(parent_name)))
            added.add(new)
            log.append((where, f"add {name}: new local class {new} under {parent_name}"))
        elif corr[0] in ("domain", "range"):
            _, rel_name, values = corr
            axis = RDFS.domain if corr[0] == "domain" else RDFS.range
            props = {p for k in PROP_KINDS for p in g.subjects(RDF.type, k)}
            for prop in [p for p in props if label_or_name(g, p) == rel_name or local_name(p) == rel_name]:
                old = []
                for o in list(g.objects(prop, axis)):
                    lst = g.value(o, OWL.unionOf) if isinstance(o, BNode) else None
                    old += [local_name(m) for m in Collection(g, lst)] if lst is not None else [local_name(o)]
                    g.remove((prop, axis, o))
                    if isinstance(o, BNode):
                        drop_bnode(o)
                iris = [class_iri(v) for v in values]
                if len(iris) == 1:
                    g.add((prop, axis, iris[0]))
                else:
                    u, lst = BNode(), BNode()
                    g.add((u, RDF.type, RDFS.Datatype if all(str(i).startswith(str(XSD)) for i in iris) else OWL.Class))
                    Collection(g, lst, iris)
                    g.add((u, OWL.unionOf, lst))
                    g.add((prop, axis, u))
                log.append((where, f"{corr[0]} {rel_name}: {' | '.join(sorted(old)) or '(none)'} -> {' | '.join(values)}"))
        elif corr[0] == "local":
            for c in classes_named(g, corr[1]):
                if not str(c).startswith(str(DBO)):
                    localized.add(c)               # already local
                    continue
                if cls_ns is None:
                    raise SystemExit(f"{where}: no owl:Ontology IRI to build a local class IRI from")
                new = URIRef(cls_ns + local_name(c))
                for s_, p_, o_ in list(g.triples((c, None, None))):
                    g.remove((s_, p_, o_)); g.add((new, p_, o_))
                for s_, p_, o_ in list(g.triples((None, None, c))):
                    g.remove((s_, p_, o_)); g.add((s_, p_, new))
                localized.add(new)
                log.append((where, f"local {corr[1]}: {c} -> {new}"))
        else:
            _, child_name, parent_name = corr
            children = classes_named(g, child_name)
            if not children:
                continue                           # this ontology does not have the class
            parent = class_iri(parent_name)        # declared with its parents if the ontology lacks it
            for c in children:
                old = sorted(local_name(o) for o in g.objects(c, RDFS.subClassOf) if isinstance(o, URIRef))
                for o in [o for o in g.objects(c, RDFS.subClassOf) if isinstance(o, URIRef)]:
                    g.remove((c, RDFS.subClassOf, o))
                g.add((c, RDFS.subClassOf, parent))
                log.append((where, f"parent {child_name}: {' | '.join(old) or '(none)'} -> {local_name(parent)}"))
    return localized, added


def align_hierarchy(path, dbo_classes, dbo_parents, keep_local, corrections=(), log=None, extra_equiv=()):
    """The unified hierarchy: hierarchy classes (hierarchy/class#X) and the category classes
    they are equivalent to (<category>/class#X) are matched to dbo:X with the same rule as in
    the category files, so the result agrees with the updated category ontologies. Every
    rdfs:subClassOf edge is then checked against the DBpedia class tree."""
    g = Graph()
    g.parse(path)
    localized, _ = apply_class_corrections(g, corrections, dbo_classes, dbo_parents, Path(path).stem,
                                        log if log is not None else [])
    terms = set(g.subjects(RDF.type, OWL.Class)) | set(g.objects(None, OWL.equivalentClass)) \
        | set(g.subjects(RDFS.subClassOf)) | set(g.objects(None, RDFS.subClassOf))
    mapping, rows = {}, []
    for c in sorted((t for t in terms if isinstance(t, URIRef)), key=str):
        if c in localized:                            # made local on purpose (class corrections)
            if (c, RDF.type, OWL.Class) in g:
                rows.append({"kind": "class", "term": str(c), "name": label_or_name(g, c), "status": "localized"})
            continue
        if str(c).startswith(str(DBO)):
            if local_name(c) in dbo_classes:
                status, hit = "ok_dbo", None
            else:                                     # e.g. dbo:فلم labelled "Film" -> dbo:Film
                hit = lookup(label_or_name(g, c), dbo_classes)
                status = "fixed_iri" if hit is not None else "missing_dbo"
                if hit is not None:
                    mapping[c] = hit
            if (c, RDF.type, OWL.Class) in g:
                rows.append({"kind": "class", "term": str(c), "name": label_or_name(g, c), "status": status,
                             "dbpedia": str(hit) if hit is not None else ""})
            continue
        hit = lookup(label_or_name(g, c), dbo_classes)
        if hit is not None:
            mapping[c] = hit
        if (c, RDF.type, OWL.Class) in g:            # report hierarchy classes, not every category copy
            rows.append({"kind": "class", "term": str(c), "name": label_or_name(g, c),
                         "status": "aligned" if hit is not None else "no_match",
                         "dbpedia": str(hit) if hit is not None else "",
                         "dbpedia_parents": " | ".join(sorted(local_name(p) for p in dbo_parents.get(hit, ())))
                         if hit is not None else ""})

    # the hierarchy without any equivalences, and a separate alignment file that holds them:
    # hierarchy class -> dbo:, and hierarchy class -> category class where those stay different
    new, align = Graph(), Graph()
    for graph in (new, align):
        for prefix, ns in g.namespaces():
            graph.bind(prefix, ns)
        graph.bind("dbo", DBO)
    onto = g.value(predicate=RDF.type, object=OWL.Ontology)
    if onto is not None:
        a = URIRef(str(onto).rstrip("/#") + "/alignment")
        align.add((a, RDF.type, OWL.Ontology))
        align.add((a, OWL.imports, onto))
        align.add((a, RDFS.comment, Literal("Equivalences of the OSKGC hierarchy classes to DBpedia and to the category classes")))
    m = (lambda x: x) if keep_local else (lambda x: mapping.get(x, x))
    for s, p, o in g:
        s2, o2 = m(s), m(o)
        if p in EQUIV:
            if s2 != o2:                              # cls:Band = 1_Artist:Band, both now dbo:Band -> dropped
                align.add((s2, p, o2))
            continue
        if p == RDFS.subClassOf and s2 == o2:
            continue
        new.add((s2, p, o2))
    for c, d in mapping.items():
        if (c, RDF.type, OWL.Class) in g:
            align.add((c, OWL.equivalentClass, d))
    local_h = localized | {x for x in g.subjects(RDF.type, OWL.Class)
                           if isinstance(x, URIRef) and not str(x).startswith(str(DBO)) and x not in mapping}
    for c in local_h:                                 # hierarchy cls:Family = <category>/class#Family
        for other in extra_equiv:
            if local_name(other) == local_name(c) and other != c:
                align.add((c, OWL.equivalentClass, other))

    # check the subClassOf edges against DBpedia
    for child, parent in sorted(g.subject_objects(RDFS.subClassOf), key=str):
        c, p = mapping.get(child, child), mapping.get(parent, parent)
        row = {"kind": "subClassOf", "term": f"{local_name(child)} -> {local_name(parent)}",
               "name": local_name(child), "dbpedia": f"{local_name(c)} -> {local_name(p)}",
               "dbpedia_parents": " | ".join(sorted(local_name(x) for x in dbo_parents.get(c, ())))}
        c_dbo, p_dbo = str(c).startswith(str(DBO)), str(p).startswith(str(DBO))
        if c_dbo and p_dbo:
            anc = ancestors(c, dbo_parents)
            row["status"] = "in_dbpedia" if p in anc else "not_in_dbpedia"
            if row["status"] == "not_in_dbpedia" and local_name(p).lower() in {local_name(a).lower() for a in anc}:
                row["status"] = "in_dbpedia"            # DBpedia's own typo: dbo:Hospital -> dbo:building
                row["notes"] = "DBpedia's parent differs only in case (an undefined IRI in DBpedia)"
            elif row["status"] == "not_in_dbpedia" and c in ancestors(p, dbo_parents):
                row["notes"] = "reversed: DBpedia has the parent below the child"
        elif c_dbo:
            row["status"] = "local_parent"
            row["notes"] = "a DBpedia class placed under a local class"
        else:
            row["status"] = "local_child"
        rows.append(row)
    return new, align, rows


def write_hierarchy_markdown(rows, path):
    def table(sel, cols):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in sel:
            lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
        return "\n".join(lines) if sel else "None."
    cls = [r for r in rows if r["kind"] == "class"]
    edges = [r for r in rows if r["kind"] == "subClassOf"]
    count = defaultdict(int)
    for r in rows:
        count[r["status"]] += 1
    md = ["# Hierarchy alignment report", "",
          ", ".join(f"{k}: {v}" for k, v in sorted(count.items())), ""]
    sections = [
        ("subClassOf edges between DBpedia classes that DBpedia does not have",
         [r for r in edges if r["status"] == "not_in_dbpedia"], ["dbpedia", "dbpedia_parents", "notes"]),
        ("DBpedia classes placed under a local class", [r for r in edges if r["status"] == "local_parent"],
         ["dbpedia", "dbpedia_parents"]),
        ("Local classes newly matched to dbo: (check the DBpedia parent agrees)",
         [r for r in cls if r["status"] == "aligned"], ["name", "dbpedia", "dbpedia_parents"]),
        ("Local classes with no dbo: match (stay local)", [r for r in cls if r["status"] == "no_match"], ["name"]),
        ("dbo: IRIs that DBpedia does not define, fixed by their label", [r for r in cls if r["status"] == "fixed_iri"],
         ["term", "name", "dbpedia"]),
        ("dbo: IRIs that DBpedia does not define", [r for r in cls if r["status"] == "missing_dbo"], ["term"]),
        ("subClassOf edges that agree with DBpedia", [r for r in edges if r["status"] == "in_dbpedia"], ["dbpedia"]),
    ]
    for title, sel, cols in sections:
        md += ["", f"## {title} ({len(sel)})", "", table(sel, cols)]
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")


def lookup(name, table):
    """exact local name first, then case-insensitive"""
    if name in table:
        return table[name]
    lower = {k.lower(): v for k, v in table.items()}
    return lower.get(name.lower())


def label_or_name(g, term):
    lab = g.value(term, RDFS.label)
    return str(lab) if lab is not None else local_name(term)


def read_relation_list(path):
    """one relation name per line (rdfs:label or local name); '#' starts a comment"""
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line)
    return names


def make_text_valued(g, names):
    """relations in `names` become owl:DatatypeProperty with rdfs:range xsd:string
    (their values are names / codes / titles, not entities); returns the changed terms"""
    changed = set()
    props = {p for k in PROP_KINDS for p in g.subjects(RDF.type, k)}
    for p in props:
        if label_or_name(g, p) in names or local_name(p) in names:
            g.remove((p, RDF.type, OWL.ObjectProperty))
            g.add((p, RDF.type, OWL.DatatypeProperty))
            for r in list(g.objects(p, RDFS.range)):
                g.remove((p, RDFS.range, r))
            g.add((p, RDFS.range, XSD.string))
            changed.add(p)
    return changed


def align_category(path, dbo_classes, dbo_props, literal_names=frozenset(),
                   corrections=(), dbo_parents=None, log=None):
    g = Graph()
    g.parse(path)
    category = path.stem
    localized, added = apply_class_corrections(g, corrections, dbo_classes, dbo_parents or {}, category,
                                               log if log is not None else []) if corrections else (set(), set())
    text_valued = make_text_valued(g, literal_names) if literal_names else set()
    out = Graph()
    out.bind("owl", OWL)
    out.bind("dbo", DBO)
    rows = []

    onto = g.value(predicate=RDF.type, object=OWL.Ontology)
    if onto is not None:
        align_iri = URIRef(str(onto).rstrip("/#") + "/dbpedia-alignment")
        out.add((align_iri, RDF.type, OWL.Ontology))
        out.add((align_iri, OWL.imports, onto))
        out.add((align_iri, RDFS.comment, Literal(f"owl:equivalentClass/Property links from {category} to the DBpedia ontology")))

    # ---- classes
    def term_text(c):
        """A class for the report: its IRI, or for an anonymous owl:unionOf class its members
        (rdflib gives blank nodes a new ID on every run)."""
        if isinstance(c, BNode):
            lst = g.value(c, OWL.unionOf)
            members = sorted(local_name(m) for m in Collection(g, lst)) if lst is not None else []
            return f"unionOf({' | '.join(members)})" if members else "(blank node)"
        return str(c)

    for c in sorted(set(g.subjects(RDF.type, OWL.Class)), key=lambda c: (isinstance(c, BNode), term_text(c))):
        name = term_text(c) if isinstance(c, BNode) else label_or_name(g, c)
        row = {"category": category, "kind": "class", "term": term_text(c), "name": name}
        if c in localized:
            row.update(status="localized", notes="made local by --class_corrections (not re-aligned)")
        elif c in added:
            row.update(status="added", notes="added by --class_corrections (not re-aligned)")
        elif str(c).startswith(str(DBO)):
            if local_name(c) in dbo_classes:
                row["status"] = "ok_dbo"
            elif lookup(name, dbo_classes) is not None:     # e.g. dbo:فلم labelled "Film" -> dbo:Film
                hit = lookup(name, dbo_classes)
                out.add((c, OWL.equivalentClass, hit))
                row.update(status="fixed_iri", dbpedia=str(hit), notes="IRI not in DBpedia; matched by its label")
            else:
                row["status"] = "missing_dbo"
        else:
            hit = lookup(name, dbo_classes)
            if hit is not None:
                out.add((c, OWL.equivalentClass, hit))
                row.update(status="aligned", dbpedia=str(hit))
            else:
                row["status"] = "no_match"
        rows.append(row)

    # ---- properties (one row per property, even if it is declared several times)
    props = set()
    for kind_iri in PROP_KINDS:
        props |= set(g.subjects(RDF.type, kind_iri))
    for p in sorted(props, key=str):
        name = label_or_name(g, p)
        kinds = sorted(PROP_KINDS[k] for k in g.objects(p, RDF.type) if k in PROP_KINDS)
        short = lambda x: term_text(x) if isinstance(x, BNode) else local_name(x)
        domains = sorted(short(d) for d in g.objects(p, RDFS.domain))
        ranges = sorted(short(r) for r in g.objects(p, RDFS.range))
        row = {"category": category, "kind": "/".join(kinds), "term": str(p), "name": name,
               "domain": " | ".join(domains), "range": " | ".join(ranges)}
        notes = []
        if p in text_valued:
            notes.append("made text-valued (--literal_relations): DatatypeProperty, range xsd:string")
        if len(kinds) > 1:
            notes.append("declared both Object and Datatype property")
        if len(domains) > 1:
            notes.append(f"{len(domains)} domains (intersection in RDFS; use owl:unionOf if 'any of' is meant)")
        if len(ranges) > 1:
            notes.append(f"{len(ranges)} ranges (intersection in RDFS; use owl:unionOf if 'any of' is meant)")
        if any(r.startswith(("string", "langString")) for r in ranges) and "object" in kinds:
            notes.append("ObjectProperty with a literal range")

        hit = dbo_props.get(local_name(p)) or lookup(name, dbo_props)
        if str(p).startswith(str(DBO)):
            row["status"] = "ok_dbo" if hit else "missing_dbo"
        elif hit is None:
            row.update(status="no_match", dbpedia=str(DBP[local_name(p)]))
            notes.append("dbp: IRI suggested, not checked")
        else:
            row.update(dbpedia=str(hit["iri"]), dbpedia_kind=hit["kind"],
                       dbpedia_domain=" | ".join(hit["domain"]), dbpedia_range=" | ".join(hit["range"]))
            if hit["kind"] in kinds or hit["kind"] == "unknown":
                out.add((p, OWL.equivalentProperty, hit["iri"]))
                row["status"] = "aligned"
            else:
                row["status"] = "kind_mismatch"
                notes.append(f"local {'/'.join(kinds)} vs DBpedia {hit['kind']}")
        row["notes"] = "; ".join(notes)
        row["text_valued"] = p in text_valued
        rows.append(row)
    return category, g, out, rows


def use_dbpedia_spelling(g, alignment):
    """For every aligned term whose label differs from the DBpedia term's name only in letter
    case (rel:youthclub, labelled "youthclub", aligned to dbo:youthClub), replace the label by
    DBpedia's spelling, so prompts, data and ontology use one name. Edits g in place (before
    the IRIs are replaced) and returns [(old, new), ...]."""
    renamed = []
    for s, p, o in alignment:
        if p not in EQUIV:
            continue
        new_name = local_name(o)
        for lab in list(g.objects(s, RDFS.label)):
            old = str(lab)
            if old != new_name and old.lower() == new_name.lower():
                g.remove((s, RDFS.label, lab))
                g.add((s, RDFS.label, Literal(new_name, lang=lab.language, datatype=lab.datatype)))
                renamed.append((old, new_name))
    return sorted(set(renamed))


def updated_ontology(g, alignment, union, keep_local):
    """the original ontology with every aligned local class / relation replaced by its dbo: IRI
    (or, with keep_local=True, the local IRIs kept plus owl:equivalentClass/Property links).
    Terms without an accepted match (no_match, kind_mismatch) keep their local IRI.
    With union=True, several rdfs:domain / rdfs:range values of one property become one
    owl:unionOf class."""
    mapping = {s: o for s, p, o in alignment if p in (OWL.equivalentClass, OWL.equivalentProperty)}
    new = Graph()
    for prefix, ns in g.namespaces():
        new.bind(prefix, ns)
    new.bind("dbo", DBO)
    m = (lambda x: x) if keep_local else (lambda x: mapping.get(x, x))
    for s, p, o in g:
        if p in EQUIV:                    # equivalences live only in the alignment files
            continue
        new.add((m(s), m(p), m(o)))
    if union:
        for prop in set(new.subjects(RDF.type, OWL.ObjectProperty)) | set(new.subjects(RDF.type, OWL.DatatypeProperty)):
            for axis in (RDFS.domain, RDFS.range):
                values = sorted(set(new.objects(prop, axis)), key=str)
                if len(values) < 2:
                    continue
                is_datatype = all(str(v).startswith(str(XSD)) for v in values)
                u = BNode()
                new.add((u, RDF.type, RDFS.Datatype if is_datatype else OWL.Class))
                lst = BNode()
                Collection(new, lst, values)
                new.add((u, OWL.unionOf, lst))
                new.remove((prop, axis, None))
                new.add((prop, axis, u))
    return new


FIELDS = ["category", "kind", "term", "name", "status", "dbpedia", "dbpedia_kind",
          "domain", "range", "dbpedia_domain", "dbpedia_range", "notes"]


def split_classes_relations(g, category):
    """Split an updated category ontology into its classes and its relations.
    Returns (classes, relations): every statement about a relation (its declaration, labels,
    domains and ranges, with their owl:unionOf classes and RDF lists) goes to the relations
    graph; everything else (the ontology header, classes, labels, rdfs:subClassOf) stays in
    the classes graph. The relations graph declares <ontology>/relations, which
    owl:imports the classes ontology."""
    classes, rels = Graph(), Graph()
    for graph in (classes, rels):
        for prefix, ns in g.namespaces():
            graph.bind(prefix, ns)
    props = {p for k in PROP_KINDS for p in g.subjects(RDF.type, k)}
    moved = set()

    def move(t):
        if t in moved:
            return
        moved.add(t)
        rels.add(t)
        if isinstance(t[2], BNode):                  # owl:unionOf classes and their RDF lists
            for t2 in g.triples((t[2], None, None)):
                move(t2)

    for t in g:
        if t[0] in props:
            move(t)
    for t in g:
        if t not in moved:
            classes.add(t)
    onto = g.value(predicate=RDF.type, object=OWL.Ontology)
    if onto is not None and props:
        r = URIRef(str(onto).rstrip("/#") + "/relations")
        rels.add((r, RDF.type, OWL.Ontology))
        rels.add((r, OWL.imports, onto))
        rels.add((r, RDFS.comment, Literal(f"Relations of {category}: declarations, labels, domains and ranges "
                                           f"(as OSKGC uses them, also for DBpedia properties)")))
    return classes, rels


def edges_not_in_dbpedia(g, dbo_parents):
    """rdfs:subClassOf edges between dbo: classes that DBpedia's class tree does not have
    (a parent that differs only in letter case counts as DBpedia's, e.g. dbo:building)."""
    is_dbo = lambda t: isinstance(t, URIRef) and str(t).startswith(str(DBO))
    out = []
    for s, o in g.subject_objects(RDFS.subClassOf):
        if is_dbo(s) and is_dbo(o):
            if local_name(o).lower() not in {local_name(a).lower() for a in ancestors(s, dbo_parents)}:
                out.append(f"{local_name(s)} -> {local_name(o)}")
    return sorted(out)


def write_markdown(rows, path):
    def table(sel, cols):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in sel:
            lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
        return "\n".join(lines)

    props = [r for r in rows if r["kind"] != "class"]
    classes = [r for r in rows if r["kind"] == "class"]
    count = defaultdict(int)
    for r in rows:
        count[(r["kind"] == "class", r["status"])] += 1
    md = ["# DBpedia alignment report", "",
          f"{len({r['category'] for r in rows})} categories, {len(classes)} class entries, {len(props)} property entries.", "",
          "| | " + " | ".join(s for s in ["ok_dbo", "aligned", "kind_mismatch", "no_match", "missing_dbo"]) + " |",
          "|---|---|---|---|---|---|"]
    for is_cls, lab in [(True, "classes"), (False, "properties")]:
        md.append(f"| {lab} | " + " | ".join(str(count[(is_cls, s)]) for s in
                                            ["ok_dbo", "aligned", "kind_mismatch", "no_match", "missing_dbo"]) + " |")
    sections = [
        ("Kind mismatch: decide per property (not written to the alignment files)",
         [r for r in props if r["status"] == "kind_mismatch"],
         ["category", "name", "kind", "range", "dbpedia_kind", "dbpedia_range"]),
        ("Several domains or ranges",
         [r for r in props if "domains" in r.get("notes", "") or "ranges" in r.get("notes", "")],
         ["category", "name", "domain", "range", "dbpedia_domain", "dbpedia_range"]),
        ("Properties with no dbo: match", [r for r in props if r["status"] == "no_match"],
         ["category", "name", "kind", "dbpedia"]),
        ("Classes with no dbo: match", [r for r in classes if r["status"] == "no_match"], ["category", "name"]),
        ("dbo: IRIs that DBpedia does not define, fixed by their label",
         [r for r in rows if r["status"] == "fixed_iri"], ["category", "term", "name", "dbpedia"]),
        ("dbo: IRIs that DBpedia does not define", [r for r in rows if r["status"] == "missing_dbo"],
         ["category", "kind", "term"]),
        ("Aligned properties (check domain/range against DBpedia)", [r for r in props if r["status"] == "aligned"],
         ["category", "name", "domain", "range", "dbpedia_domain", "dbpedia_range"]),
        ("Aligned classes", [r for r in classes if r["status"] == "aligned"], ["category", "name", "dbpedia"]),
    ]
    for title, sel, cols in sections:
        md += ["", f"## {title} ({len(sel)})", ""]
        md.append(table(sel, cols) if sel else "None.")
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    for stream in (sys.stdout, sys.stderr):      # a Windows console may not be UTF-8
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontologies", required=True, help="folder with the category .ttl files (searched recursively)")
    ap.add_argument("--dbpedia", required=True, help="DBpedia ontology file (.ttl / .owl / .nt)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--union_domain_range", action="store_true",
                    help="in the updated ontologies, merge several domains / ranges of a property into one owl:unionOf")
    ap.add_argument("--literal_relations", default=None,
                    help="file with one relation name per line whose values are names / codes / titles: "
                         "they become DatatypeProperty with range xsd:string (build_datapoints.py then "
                         "turns their objects into literals)")
    ap.add_argument("--class_corrections", default=None,
                    help="file with 'parent', 'local', 'domain', 'range' and 'add' lines (see above), applied to every "
                         "category ontology and to the hierarchy before the alignment")
    ap.add_argument("--hierarchy", default=None,
                    help="the unified hierarchy .ttl; aligned with the same rule and checked against DBpedia's class tree "
                         "(skipped as a category file if it lies inside --ontologies)")
    ap.add_argument("--keep_labels", action="store_true",
                    help="keep the original labels of aligned terms, even where they differ from DBpedia's "
                         "name only in letter case (by default 'youthclub' becomes 'youthClub', as dbo:youthClub)")
    ap.add_argument("--split_constraints", action="store_true",
                    help="ignored: domains and ranges are now always in relations/<category>_relations.ttl")
    ap.add_argument("--keep_local_iris", action="store_true",
                    help="in the updated ontologies, keep the local IRIs and add equivalence links "
                         "instead of replacing them with dbo: IRIs")
    args = ap.parse_args()

    hier = Path(args.hierarchy).resolve() if args.hierarchy else None
    files = sorted(f for f in Path(args.ontologies).rglob("*.ttl") if f.resolve() != hier)
    if not files and hier is None:
        ap.error(f"no .ttl files in {args.ontologies}")
    dbo_classes, dbo_props, dbo_parents = load_dbpedia(args.dbpedia)
    literal_names = read_relation_list(args.literal_relations) if args.literal_relations else set()
    if literal_names:
        print(f"{len(literal_names)} text-valued relations from {args.literal_relations}", flush=True)
    corrections = read_class_corrections(args.class_corrections) if args.class_corrections else []
    if corrections:
        print(f"{len(corrections)} class corrections from {args.class_corrections}", flush=True)
    corr_log, localized_iris = [], set()
    chain_parents = dbo_parents
    if corrections and hier is not None:              # new parents get the (corrected) OSKGC hierarchy above them
        hg = Graph()
        hg.parse(hier)
        apply_class_corrections(hg, corrections, dbo_classes, dbo_parents, "hierarchy", [])
        chain_parents = defaultdict(set)
        for c_, p_ in hg.subject_objects(RDFS.subClassOf):
            if isinstance(c_, URIRef) and isinstance(p_, URIRef):
                chain_parents[c_].add(p_)
    if args.split_constraints:
        print("note: --split_constraints is ignored; domains and ranges are in relations/<category>_relations.ttl")
    classes_dir = os.path.join(args.out_dir, "classes")
    relations_dir = os.path.join(args.out_dir, "relations")
    align_dir = os.path.join(args.out_dir, "alignments")
    for d in (classes_dir, relations_dir, align_dir):
        os.makedirs(d, exist_ok=True)

    all_rows, odd_edges, spelling = [], {}, defaultdict(list)
    for f in files:
        category, g, out, rows = align_category(f, dbo_classes, dbo_props, literal_names,
                                                corrections, chain_parents, corr_log)
        localized_iris |= {URIRef(r["term"]) for r in rows if r["status"] in ("localized", "added")}
        out.serialize(os.path.join(align_dir, f"{category}_dbpedia_alignment.ttl"), format="turtle")
        if not args.keep_labels:
            for old, new in use_dbpedia_spelling(g, out):
                spelling[(old, new)].append(category)
        upd = updated_ontology(g, out, args.union_domain_range, args.keep_local_iris)
        cls_g, rel_g = split_classes_relations(upd, category)
        cls_g.serialize(os.path.join(classes_dir, f"{category}_classes.ttl"), format="turtle")
        rel_g.serialize(os.path.join(relations_dir, f"{category}_relations.ttl"), format="turtle")
        odd = edges_not_in_dbpedia(cls_g, dbo_parents)
        if odd:
            odd_edges[category] = odd
        n = defaultdict(int)
        for r in rows:
            n[r["status"]] += 1
        print(f"{category:30s} " + "  ".join(f"{k}={v}" for k, v in sorted(n.items())), flush=True)
        all_rows += rows

    with open(os.path.join(args.out_dir, "alignment_report.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    write_markdown(all_rows, os.path.join(args.out_dir, "alignment_report.md"))
    if literal_names:
        used = {r["name"] for r in all_rows if r.get("text_valued")}
        per = defaultdict(list)
        for r in all_rows:
            if r.get("text_valued"):
                per[r["name"]].append(r["category"])
        print("text-valued relations: " + ", ".join(f"{n} ({len(c)} categories)" for n, c in sorted(per.items())))
        unused = sorted(literal_names - used)
        if unused:
            print(f"WARNING: in --literal_relations but in no ontology (typo?): {', '.join(unused)}")
    print(f"\nwrote {len(files)} alignment files to {align_dir} and alignment_report.csv/.md to {args.out_dir}")
    print(f"wrote {len(files)} classes files to {classes_dir} and {len(files)} relations files to {relations_dir}"
          + (" (several domains/ranges merged with owl:unionOf)" if args.union_domain_range else ""))
    if spelling:
        print("labels changed to DBpedia's spelling: " + ", ".join(
            f"{o} -> {n} ({len(c)} files)" for (o, n), c in sorted(spelling.items())))
        md = ["", f"## Labels changed to DBpedia's spelling ({len(spelling)})", "",
              "build_datapoints.py takes relation names from these labels, so rebuilt datapoints use the new names. "
              "Files built before this run still have the old ones (fix them with fix_relation_name.py or rebuild them).", "",
              "| old | new | files |", "|---|---|---|"]
        md += [f"| {o} | {n} | {', '.join(sorted(c))} |" for (o, n), c in sorted(spelling.items())]
        with open(os.path.join(args.out_dir, "alignment_report.md"), "a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")
    if odd_edges:
        print(f"WARNING: subClassOf edges between dbo: classes that DBpedia does not have, in "
              f"{len(odd_edges)} files: " + "; ".join(f"{c}: {', '.join(e)}" for c, e in sorted(odd_edges.items())))

    if hier is not None:
        new, align, rows = align_hierarchy(hier, dbo_classes, dbo_parents, args.keep_local_iris,
                                           corrections, corr_log, localized_iris)
        new.serialize(os.path.join(classes_dir, hier.name), format="turtle")
        align.serialize(os.path.join(align_dir, f"{hier.stem}_alignment.ttl"), format="turtle")
        with open(os.path.join(args.out_dir, "hierarchy_report.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["kind", "term", "name", "status", "dbpedia", "dbpedia_parents", "notes"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        write_hierarchy_markdown(rows, os.path.join(args.out_dir, "hierarchy_report.md"))
        n = defaultdict(int)
        for r in rows:
            n[r["status"]] += 1
        print(f"hierarchy: {'  '.join(f'{k}={v}' for k, v in sorted(n.items()))}\n"
              f"wrote {os.path.join(classes_dir, hier.name)}, {os.path.join(align_dir, hier.stem + '_alignment.ttl')} and hierarchy_report.csv/.md")

    if corrections:
        md = ["# Class corrections applied", "", f"From {Path(args.class_corrections).name}.", "",
              "| where | change |", "|---|---|"] + [f"| {w} | {c} |" for w, c in corr_log]
        used = {c.split(":", 1)[0] for _, c in corr_log}
        flat = lambda c: " ".join(x if isinstance(x, str) else " ".join(x) for x in c)
        unused = [flat(c) for c in corrections if f"{c[0]} {c[1]}" not in used]
        md += ["", f"Not found in any ontology ({len(unused)}): " + (", ".join(unused) if unused else "none")]
        Path(args.out_dir, "corrections_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"{len(corr_log)} class corrections applied (corrections_report.md)"
              + (f"; NOT FOUND anywhere: {', '.join(unused)}" if unused else ""))


if __name__ == "__main__":
    main()