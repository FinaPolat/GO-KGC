"""Tests of the ontology loader.

    python tests/test_ontology.py                       # built-in synthetic check
    python tests/test_ontology.py \\
        --classes_dir   data/go-kgc/ontology/classes \\
        --relations_dir data/go-kgc/ontology/relations \\
        --data            build/full/dev_full.jsonl

    python tests/test_ontology.py \
        --ontology_folders data/go-kgc/documents/dev/ontologies \
        --data             build/full/dev_full.jsonl

The second form loads, for every category in --data, <classes_dir>/<category>_classes.ttl
and <relations_dir>/<category>_relations.ttl (the earlier <category>.ttl and
<category>_constraints.ttl names work too); the third loads the
folder <ontology_folders>/<category> (as built by prepare_data.py), as the pipeline
does with --ontology <folder>. Both compare the result with the schema the model was
trained on (classes, relations, hierarchy in --data), and the verbalized `grouped`
schema block, which must be identical.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_kgc.ontology import load_ontology
from go_kgc.schema_verbalizer import verbalize_schema

PREFIXES = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dbo: <http://dbpedia.org/ontology/> .
@prefix cls: <http://example.org/oskgc/1_Airport/class#> .
@prefix rel: <http://example.org/oskgc/1_Airport/relation#> .
"""

ONTOLOGY = PREFIXES + """
<http://example.org/oskgc/1_Airport> a owl:Ontology .
dbo:Place a owl:Class ; rdfs:subClassOf owl:Thing .
dbo:ArchitecturalStructure a owl:Class ; rdfs:subClassOf dbo:Place .
dbo:Infrastructure a owl:Class ; rdfs:subClassOf dbo:ArchitecturalStructure .
dbo:Airport a owl:Class ; rdfs:subClassOf dbo:Infrastructure .
dbo:PopulatedPlace a owl:Class ; rdfs:subClassOf dbo:Place .
dbo:Settlement a owl:Class ; rdfs:subClassOf dbo:PopulatedPlace .
dbo:City a owl:Class ; rdfs:subClassOf dbo:Settlement .
dbo:Country a owl:Class ; rdfs:subClassOf dbo:PopulatedPlace .
cls:Runway a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty dbo:location ;
                                           owl:someValuesFrom dbo:Airport ] .
cls:Family a owl:Class ; rdfs:label "Family" .
dbo:location a owl:ObjectProperty .
dbo:cityServed a owl:ObjectProperty .
dbo:runwayLength a owl:DatatypeProperty .
dbo:runwayName a owl:DatatypeProperty .
rel:elevationAboveTheSeaLevel a owl:DatatypeProperty ;
    rdfs:domain dbo:Airport ; rdfs:range xsd:double .
rdfs:comment a owl:AnnotationProperty .
"""

CONSTRAINTS = PREFIXES + """
<http://example.org/oskgc/1_Airport_constraints> a owl:Ontology ;
    owl:imports <http://example.org/oskgc/1_Airport> .
dbo:location rdfs:domain [ owl:unionOf ( dbo:ArchitecturalStructure dbo:Organisation ) ] ;
    rdfs:range dbo:Place .
dbo:location rdfs:range dbo:ArchitecturalStructure .
dbo:cityServed rdfs:domain dbo:Airport ; rdfs:range dbo:City .
dbo:runwayLength rdfs:domain dbo:Airport ; rdfs:range xsd:decimal .
dbo:runwayName rdfs:domain dbo:Airport .
"""

OTHER = PREFIXES + """
dbo:Family a owl:Class .
"""

EXPECTED = {
    "classes": ["Airport", "ArchitecturalStructure", "City", "Country", "Family", "Infrastructure",
                "Organisation", "Place", "PopulatedPlace", "Runway", "Settlement"],
    "relations": [
        {"name": "cityServed", "domain": ["Airport"], "range": ["City"]},
        {"name": "elevationAboveTheSeaLevel", "domain": ["Airport"], "range": ["xsd:double"]},
        {"name": "location", "domain": ["ArchitecturalStructure", "Organisation"],
         "range": ["ArchitecturalStructure", "Place"]},
        {"name": "runwayLength", "domain": ["Airport"], "range": ["xsd:decimal"]},
        {"name": "runwayName", "domain": ["Airport"], "range": ["xsd:string"]},
    ],
    "hierarchy": [["Airport", "Infrastructure"], ["ArchitecturalStructure", "Place"],
                  ["City", "Settlement"], ["Country", "PopulatedPlace"],
                  ["Infrastructure", "ArchitecturalStructure"], ["PopulatedPlace", "Place"],
                  ["Settlement", "PopulatedPlace"]],
}


def synthetic():
    failures = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "1_Airport.ttl").write_text(ONTOLOGY)
        (d / "1_Airport_constraints.ttl").write_text(CONSTRAINTS)
        (d / "other.ttl").write_text(OTHER)

        # both files given
        onto = load_ontology([d / "1_Airport.ttl", d / "1_Airport_constraints.ttl"])
        if onto.schema != EXPECTED:
            failures.append("schema differs:\n" + json.dumps(onto.schema, indent=1))
        if any("imports" in w for w in onto.warnings):
            failures.append(f"import reported missing although loaded: {onto.warnings}")
        if onto.datatype_relations != {"elevationAboveTheSeaLevel", "runwayLength", "runwayName"}:
            failures.append(f"datatype relations: {onto.datatype_relations}")
        if onto.class_iri["Airport"] != "http://dbpedia.org/ontology/Airport":
            failures.append("class IRI map")
        if not any("Organisation" in w for w in onto.warnings):
            failures.append("undeclared class Organisation not reported")
        if not any("without a range" in w for w in onto.warnings):
            failures.append("missing datatype range not reported")

        # the constraints file alone, with the ontology found through owl:imports by file name
        imp = d / "imp"
        imp.mkdir()
        (imp / "1_Airport.ttl").write_text(ONTOLOGY)
        (imp / "1_Airport_constraints.ttl").write_text(
            CONSTRAINTS.replace("<http://example.org/oskgc/1_Airport> .", "<1_Airport.ttl> ."))
        onto2 = load_ontology([imp / "1_Airport_constraints.ttl"])
        if onto2.schema != EXPECTED or len(onto2.files) != 2:
            failures.append(f"owl:imports not followed: {onto2.files}")

        # a name used by two IRIs
        onto3 = load_ontology([d / "1_Airport.ttl", d / "other.ttl"])
        fams = sorted(c for c in onto3.schema["classes"] if c.endswith("Family"))
        if fams != ["Family", "dbo:Family"] or not any("already used" in w for w in onto3.warnings):
            failures.append(f"name conflict: {fams} {onto3.warnings}")

        # lookups of names as the model may write them
        if (onto.relation_name("cityserved"), onto.relation_name("cityServed"),
                onto.relation_name("nope"), onto.class_name("airport"), onto.class_name("xsd:date")) != \
                ("cityServed", "cityServed", None, "Airport", "xsd:date"):
            failures.append("name lookups")

        # subsets
        sub = onto.subset(classes=["Airport", "City", "Nope"])
        want_c = ["Airport", "ArchitecturalStructure", "City", "Infrastructure", "Place",
                  "PopulatedPlace", "Settlement"]
        want_r = {"cityServed": (["Airport"], ["City"]),
                  "elevationAboveTheSeaLevel": (["Airport"], ["xsd:double"]),
                  "location": (["ArchitecturalStructure"], ["ArchitecturalStructure", "Place"]),
                  "runwayLength": (["Airport"], ["xsd:decimal"]),
                  "runwayName": (["Airport"], ["xsd:string"])}
        got_r = {r["name"]: (r["domain"], r["range"]) for r in sub.schema["relations"]}
        if sub.schema["classes"] != want_c or got_r != want_r:
            failures.append(f"subset by classes: {sub.schema}")
        if not any("unknown class 'Nope'" in w for w in sub.warnings):
            failures.append("unknown class in subset not reported")
        if ["Country", "PopulatedPlace"] in sub.schema["hierarchy"]:
            failures.append("subset kept an edge to a dropped class")
        sub2 = onto.subset(relations=["cityServed"])
        if [r["name"] for r in sub2.schema["relations"]] != ["cityServed"] or \
                sub2.schema["classes"] != want_c:
            failures.append(f"subset by relations: {sub2.schema}")

        block = verbalize_schema(onto.schema, style="grouped")
    print(onto.summary())
    for w in onto.warnings:
        print("  warning:", w)
    print("\n" + block + "\n")
    for f in failures:
        print("FAIL:", f)
    print("PASS" if not failures else "FAIL")
    return not failures


def compare(ontology_dir, constraints_dir, data, folders=None):
    if folders and not Path(folders).is_dir():
        print(f"{folders} does not exist: build it first with prepare_data.py (see README_pipeline.md, Data)")
        return False
    by_cat = {}
    for l in open(data, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            by_cat.setdefault(r.get("category") or r["index"].rsplit("_", 2)[0], r)
    bad = n_case = 0
    for cat, r in sorted(by_cat.items()):
        if folders:
            files = [Path(folders) / cat]
        else:
            # align_ontology.py's layout (<cat>_classes.ttl + <cat>_relations.ttl) or the earlier one
            files = [next((Path(ontology_dir) / n for n in (f"{cat}_classes.ttl", f"{cat}.ttl")
                           if (Path(ontology_dir) / n).exists()), Path(ontology_dir) / f"{cat}_classes.ttl")]
            for n in (f"{cat}_relations.ttl", f"{cat}_constraints.ttl"):
                if constraints_dir and (Path(constraints_dir) / n).exists():
                    files.append(Path(constraints_dir) / n)
                    break
        if not files[0].exists():
            print(f"{cat}: {files[0]} not found")
            bad += 1
            continue
        onto = load_ontology(files)
        gold = {"classes": sorted(r.get("classes") or r.get("entity_types") or []),
                "relations": sorted(({"name": x["name"], "domain": sorted(x.get("domain") or []),
                                      "range": sorted(x.get("range") or [])} for x in r["relations"]),
                                    key=lambda x: x["name"]),
                "hierarchy": sorted(map(list, r.get("hierarchy") or []))}
        ours = onto.schema
        diffs = []
        for key in ("classes", "hierarchy"):
            g, o = {json.dumps(x) for x in gold[key]}, {json.dumps(x) for x in ours[key]}
            if g != o:
                diffs.append(f"{key}: missing {sorted(g - o)[:5]} extra {sorted(o - g)[:5]}")
        gr, orl = {x["name"]: x for x in gold["relations"]}, {x["name"]: x for x in ours["relations"]}
        if set(gr) != set(orl):
            miss, extra = sorted(set(gr) - set(orl)), sorted(set(orl) - set(gr))
            case_only = sorted(m for m in miss if onto.relation_name(m) in extra)
            note = f" (letter case only: {', '.join(f'{m} -> {onto.relation_name(m)}' for m in case_only)})" \
                if case_only else ""
            diffs.append(f"relations: missing {miss[:5]} extra {extra[:5]}{note}")
            n_case += len(case_only) == len(miss) == len(extra)
        for n in sorted(set(gr) & set(orl)):
            if gr[n] != orl[n]:
                diffs.append(f"relation {n}: gold {gr[n]['domain']}->{gr[n]['range']} "
                             f"ours {orl[n]['domain']}->{orl[n]['range']}")
        same_block = verbalize_schema(r_schema(r), style="grouped") == verbalize_schema(ours, style="grouped")
        if not same_block:
            diffs.append("grouped schema block differs")
        status = "ok" if not diffs else "DIFF"
        print(f"{cat:28} {status:5} {onto.summary()}")
        for d in diffs[:8]:
            print("    ", d)
        bad += bool(diffs)
    print(f"{len(by_cat) - bad} of {len(by_cat)} categories identical"
          + (f"; {n_case} differ only in the letter case of relation names" if n_case else ""))
    print("PASS" if not bad else "FAIL")
    return not bad


def r_schema(r):
    return {"classes": r.get("classes") or r.get("entity_types") or [],
            "relations": r["relations"], "hierarchy": r.get("hierarchy") or []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes_dir", "--ontology_dir", dest="ontology_dir",
                    help="the classes files (the release's ontology/classes; earlier: updated_ontologies)")
    ap.add_argument("--relations_dir", "--constraints_dir", dest="constraints_dir",
                    help="the relations files (ontology/relations; earlier: constraints)")
    ap.add_argument("--ontology_folders")
    ap.add_argument("--data")
    a = ap.parse_args()
    if a.ontology_dir or a.ontology_folders:
        ok = compare(a.ontology_dir, a.constraints_dir, a.data, a.ontology_folders)
    else:
        ok = synthetic()
    sys.exit(0 if ok else 1)