"""Load an ontology (Turtle, RDF/XML, N-Triples, ...) into the schema format of the
training data, so the prompt sees the ontology exactly as the model was trained on it.

    from go_kgc.ontology import load_ontology
    onto = load_ontology(["1_Airport_classes.ttl", "1_Airport_relations.ttl"])
    onto.schema          # {"classes": [...], "relations": [{"name", "domain", "range"}],
                         #  "hierarchy": [[child, parent], ...]}  -> prompts.extraction_messages
    onto.class_iri["Airport"], onto.relation_iri["location"]       # names -> IRIs, for the RDF output
    onto.warnings        # what was guessed, merged or skipped

Command line, to look at the result and the prompt's schema block:

    python -m go_kgc.ontology 1_Airport_classes.ttl 1_Airport_relations.ttl --style grouped [--json schema.json]
    python -m go_kgc.ontology data/go-kgc/documents/dev/ontologies/1_Airport --style grouped      # a folder of files

Rules (they reproduce build_datapoints.py's datapoints):
- Classes: everything typed owl:Class or rdfs:Class, plus named classes used in
  rdfs:subClassOf, rdfs:domain or rdfs:range. owl:Thing is left out.
- Relations: everything typed owl:ObjectProperty, owl:DatatypeProperty or rdf:Property,
  plus any property with an rdfs:domain or rdfs:range. Annotation properties are left out.
- Domain and range: every rdfs:domain / rdfs:range statement of a relation, with
  owl:unionOf lists expanded, read as "any of these" (as OSKGC uses them); duplicates
  removed, sorted. Datatypes are written as `xsd:decimal`; rdfs:Literal as `xsd:string`.
  A datatype property without a range gets `xsd:string`.
- Hierarchy: rdfs:subClassOf between named classes. Restrictions and other anonymous
  superclasses are skipped, as are edges to owl:Thing.
- Names are local names (`dbo:Airport` -> `Airport`). Two IRIs with the same local name
  are a conflict: the one from the earlier file keeps the name, the other gets
  `prefix:Name`, and a warning says so.
- owl:imports of local files are followed (relative paths and file: IRIs); remote
  imports are not fetched, only reported.
"""
import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

from rdflib import BNode, Graph, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

LITERAL_CLASSES = {RDFS.Literal, RDF.PlainLiteral, RDF.langString, RDF.HTML, RDF.XMLLiteral}
PROPERTY_TYPES = {OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property}
CLASS_TYPES = {OWL.Class, RDFS.Class}
SKIP_CLASSES = {OWL.Thing, RDFS.Resource}


@dataclass
class Ontology:
    schema: dict
    class_iri: dict = field(default_factory=dict)       # name -> IRI
    relation_iri: dict = field(default_factory=dict)    # name -> IRI
    datatype_relations: set = field(default_factory=set)  # relations whose values are literals
    files: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    prefixes: dict = field(default_factory=dict)        # prefix -> namespace, from the files

    def _lookup(self, name, table):
        """Exact name, else the one name that differs only in letter case, else None."""
        if name in table:
            return name
        hits = [n for n in table if n.casefold() == str(name).casefold()]
        return hits[0] if len(hits) == 1 else None

    def relation_name(self, name):
        """The ontology's name for a relation the model wrote (`youthclub` -> `youthClub`)."""
        return self._lookup(name, self.relation_iri)

    def class_name(self, name):
        """The ontology's name for a class the model wrote, or a datatype as given."""
        return name if str(name).startswith("xsd:") else self._lookup(name, self.class_iri)

    def ancestors(self, name):
        parents = defaultdict(set)
        for c, p in self.schema["hierarchy"]:
            parents[c].add(p)
        out, todo = set(), [name]
        while todo:
            for p in parents[todo.pop()] - out:
                out.add(p)
                todo.append(p)
        return out

    def subset(self, classes=None, relations=None):
        """A smaller ontology, for when the full schema doesn't fit in the prompt.

        classes:   keep these classes and their ancestors.
        relations: keep these relations, and the classes of their domains and ranges.
        Given only classes, the relations kept are those whose domain and range both
        keep at least one class (or a datatype). Domain and range lists are cut to the
        kept classes. Unknown names are reported in the warnings."""
        known_c, known_r = set(self.schema["classes"]), {r["name"]: r for r in self.schema["relations"]}
        warnings = list(self.warnings)
        keep_c = set()
        for c in classes or []:
            if c in known_c:
                keep_c.add(c)
            else:
                warnings.append(f"subset: unknown class {c!r}")
        chosen_r = []
        for name in relations or []:
            if name in known_r:
                chosen_r.append(known_r[name])
                keep_c |= {t for t in known_r[name]["domain"] + known_r[name]["range"]
                           if not t.startswith("xsd:")}
            else:
                warnings.append(f"subset: unknown relation {name!r}")
        keep_c |= {a for c in list(keep_c) for a in self.ancestors(c)}

        ok = lambda t: t.startswith("xsd:") or t in keep_c
        rels = []
        for r in (chosen_r if relations else self.schema["relations"]):
            d, rg = [t for t in r["domain"] if ok(t)], [t for t in r["range"] if ok(t)]
            if relations or (d and rg):
                rels.append({"name": r["name"], "domain": d, "range": rg})
        schema = {"classes": sorted(keep_c),
                  "relations": sorted(rels, key=lambda r: r["name"]),
                  "hierarchy": [e for e in self.schema["hierarchy"] if e[0] in keep_c and e[1] in keep_c]}
        names = {r["name"] for r in rels}
        return Ontology(schema=schema, prefixes=self.prefixes,
                        class_iri={k: v for k, v in self.class_iri.items() if k in keep_c},
                        relation_iri={k: v for k, v in self.relation_iri.items() if k in names},
                        datatype_relations=self.datatype_relations & names,
                        files=self.files, warnings=warnings)

    def summary(self):
        s = self.schema
        n_lit = sum(any(r.startswith("xsd:") for r in x["range"]) for x in s["relations"])
        return (f"{len(s['classes'])} classes, {len(s['relations'])} relations "
                f"({n_lit} with a literal range), {len(s['hierarchy'])} subclass edges, "
                f"{len(self.warnings)} warnings, from {len(self.files)} file(s)")


# ---------------------------------------------------------------- reading

def _parse(graph, path):
    fmt = {".ttl": "turtle", ".nt": "nt", ".n3": "n3", ".owl": "xml", ".rdf": "xml",
           ".xml": "xml", ".jsonld": "json-ld", ".trig": "trig"}.get(Path(path).suffix.lower())
    graph.parse(str(path), format=fmt)


ONTOLOGY_SUFFIXES = {".ttl", ".owl", ".rdf", ".xml", ".nt", ".n3", ".jsonld", ".trig"}


def expand_paths(paths):
    """Files as given; a folder becomes the ontology files directly in it, in name order
    (so 1_Airport_classes.ttl comes before 1_Airport_relations.ttl)."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in ONTOLOGY_SUFFIXES)
            if not files:
                raise FileNotFoundError(f"no ontology files ({', '.join(sorted(ONTOLOGY_SUFFIXES))}) in {p}")
            out += files
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"ontology file or folder not found: {p}")
    return out


def read_graph(paths, follow_imports=True):
    """All files, plus the local files they owl:import (transitively).
    Returns the graph, the files read, warnings, and for every subject the position
    of the first file that mentions it (to settle name conflicts by file order)."""
    g, done, todo, warnings = Graph(), [], [Path(p).resolve() for p in paths], []
    missing, first_file = [], {}
    while todo:
        path = todo.pop(0)
        if path in done:
            continue
        before = set(g.objects(None, OWL.imports))
        part = Graph()
        _parse(part, path)
        for s_ in set(part.subjects()):
            first_file.setdefault(s_, len(done))
        for pfx, ns in part.namespaces():
            g.bind(pfx, ns, override=False)
        g += part
        done.append(path)
        if not follow_imports:
            continue
        for imp in set(g.objects(None, OWL.imports)) - before:
            u = urlparse(str(imp))
            if u.scheme == "file":
                cand = [Path(unquote(u.path))]
            elif u.scheme in ("", None):
                cand = [path.parent / unquote(str(imp))]
            else:   # remote: look for a file of the same name next to the importing file
                name = Path(unquote(u.path)).name
                cand = [path.parent / n for n in (name, name + ".ttl")] if name else []
            hit = next((c.resolve() for c in cand if c.is_file()), None)
            if hit:
                if hit not in done:
                    todo.append(hit)
            else:
                missing.append(imp)
    # an import is loaded when some loaded file declares that ontology IRI
    loaded = set(g.subjects(RDF.type, OWL.Ontology)) | {URIRef(d.as_uri()) for d in done}
    for imp in dict.fromkeys(missing):
        if imp not in loaded:
            warnings.append(f"owl:imports {imp} not found locally; not loaded")
    return g, done, warnings, first_file


# ---------------------------------------------------------------- names

def local_name(iri):
    s = unquote(str(iri))
    for sep in ("#", "/", ":"):
        if sep in s:
            s = s.rsplit(sep, 1)[1] or s
    return s


def _prefix(graph, iri):
    try:
        p, _, _ = graph.namespace_manager.compute_qname(iri, generate=False)
        return p
    except Exception:
        return None


def datatype_name(iri):
    if iri in LITERAL_CLASSES:
        return "xsd:string"
    if str(iri).startswith(str(XSD)):
        return "xsd:" + str(iri)[len(str(XSD)):]
    return None


def is_datatype(graph, node):
    return datatype_name(node) is not None or (node, RDF.type, RDFS.Datatype) in graph


# ---------------------------------------------------------------- loading

def _members(graph, node, warnings, what):
    """Named members of a domain/range node: an IRI, or an owl:unionOf of IRIs."""
    if isinstance(node, URIRef):
        return [node]
    if isinstance(node, BNode):
        union = graph.value(node, OWL.unionOf)
        if union is not None:
            out = []
            for m in Collection(graph, union):
                out += _members(graph, m, warnings, what)
            return out
        warnings.append(f"{what}: anonymous class other than owl:unionOf skipped")
    return []


def load_ontology(paths, follow_imports=True):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    g, files, warnings, first_file = read_graph(expand_paths(paths), follow_imports)

    # relations
    typed = {s for t in PROPERTY_TYPES for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    with_dr = {s for p in (RDFS.domain, RDFS.range) for s in g.subjects(p, None) if isinstance(s, URIRef)}
    annotation = set(g.subjects(RDF.type, OWL.AnnotationProperty))
    props = typed | (with_dr - annotation)

    # classes
    classes = {s for t in CLASS_TYPES for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    edges, anonymous_parents = set(), 0
    for c, p in g.subject_objects(RDFS.subClassOf):
        if isinstance(c, URIRef) and isinstance(p, BNode):
            anonymous_parents += 1
        if isinstance(c, URIRef) and isinstance(p, URIRef):
            if p not in SKIP_CLASSES and c != p:
                edges.add((c, p))
            classes.add(c)
            if p not in SKIP_CLASSES:
                classes.add(p)
    dom, rng = defaultdict(list), defaultdict(list)
    for prop in props:
        for pred, store in ((RDFS.domain, dom), (RDFS.range, rng)):
            for node in g.objects(prop, pred):
                store[prop] += _members(g, node, warnings, f"{local_name(prop)} {local_name(pred)}")
    for store in (dom, rng):
        for prop, nodes in store.items():
            classes |= {n for n in nodes if not is_datatype(g, n)}
    classes = {c for c in classes if c not in SKIP_CLASSES and not is_datatype(g, c)}
    if anonymous_parents:
        warnings.append(f"{anonymous_parents} anonymous superclasses (restrictions etc.) skipped")
    declared = {s for t in CLASS_TYPES for s in g.subjects(RDF.type, t)}
    undeclared = sorted(local_name(c) for c in classes - declared)
    if undeclared:
        warnings.append(f"{len(undeclared)} classes used but not declared, kept: "
                        f"{', '.join(undeclared[:10])}{' ...' if len(undeclared) > 10 else ''}")

    # names, with conflicts resolved
    taken, class_name, rel_name = {}, {}, {}
    for kind, iris, out in (("class", classes, class_name), ("relation", props, rel_name)):
        for iri in sorted(iris, key=lambda i: (first_file.get(i, len(files)), str(i))):
            name = local_name(iri)
            if name in taken and taken[name] != iri:
                alt = f"{_prefix(g, iri) or 'ns'}:{name}"
                warnings.append(f"{kind} {iri}: local name {name!r} already used by "
                                f"{taken[name]}; named {alt!r}")
                name = alt
            taken[name] = iri
            out[iri] = name

    def type_names(nodes, prop, side):
        names = []
        for n in nodes:
            if is_datatype(g, n):
                names.append(datatype_name(n) or f"xsd:{local_name(n)}")
            elif n in SKIP_CLASSES:
                warnings.append(f"{rel_name[prop]} {side} is {local_name(n)}: left out")
            else:
                names.append(class_name[n])
        return sorted(set(names))

    relations, datatype_relations = [], set()
    for prop in props:
        name = rel_name[prop]
        d = type_names(dom.get(prop, []), prop, "domain")
        r = type_names(rng.get(prop, []), prop, "range")
        is_dt = (prop, RDF.type, OWL.DatatypeProperty) in g
        if not r and is_dt:
            r = ["xsd:string"]
            warnings.append(f"{name}: datatype property without a range; range xsd:string")
        for side, v in (("domain", d), ("range", r)):
            if not v:
                warnings.append(f"{name}: no {side}")
        if is_dt or (r and all(x.startswith("xsd:") for x in r)):
            datatype_relations.add(name)
        relations.append({"name": name, "domain": d, "range": r})

    schema = {
        "classes": sorted(class_name[c] for c in classes),
        "relations": sorted(relations, key=lambda r: r["name"]),
        "hierarchy": sorted([class_name[c], class_name[p]] for c, p in edges),
    }
    return Ontology(schema=schema,
                    class_iri={v: str(k) for k, v in class_name.items()},
                    relation_iri={v: str(k) for k, v in rel_name.items()},
                    datatype_relations=datatype_relations,
                    files=[str(f) for f in files], warnings=warnings,
                    prefixes={p: str(ns) for p, ns in g.namespaces()
                              if any(str(i).startswith(str(ns)) for i in list(class_name) + list(rel_name))})


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description="Load an ontology into the GO-KGC schema format.")
    ap.add_argument("files", nargs="+",
                    help="ontology files, or folders of them (owl:imports of local files are followed)")
    ap.add_argument("--no-imports", action="store_true", help="don't follow owl:imports")
    ap.add_argument("--style", choices=["grouped", "compact", "full"], default=None,
                    help="also print the prompt's schema block in this style")
    ap.add_argument("--classes", help="comma-separated classes to keep (with their ancestors)")
    ap.add_argument("--relations", help="comma-separated relations to keep (with their domain/range classes)")
    ap.add_argument("--json", help="write the schema, IRI maps and warnings to this file")
    args = ap.parse_args()

    onto = load_ontology(args.files, follow_imports=not args.no_imports)
    if args.classes or args.relations:
        split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
        print(f"full ontology: {onto.summary()}")
        onto = onto.subset(split(args.classes), split(args.relations))
    print(onto.summary())
    for f in onto.files:
        print(f"  file: {f}")
    for w in onto.warnings:
        print(f"  warning: {w}")
    if args.style:
        from .schema_verbalizer import verbalize_schema
        block = verbalize_schema(onto.schema, style=args.style)
        print(f"\nschema block: {len(block):,} characters, about {len(block) // 4:,} tokens "
              f"(whole training prompts were at most ~2,500 tokens)\n")
        print(block)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({**onto.schema, "class_iri": onto.class_iri, "relation_iri": onto.relation_iri,
                       "datatype_relations": sorted(onto.datatype_relations),
                       "files": onto.files, "warnings": onto.warnings}, f, indent=2, ensure_ascii=False)
        print(f"-> {args.json}")


if __name__ == "__main__":
    sys.exit(main())
