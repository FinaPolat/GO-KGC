"""End-to-end test of the RDF output, on one small document, without network:
model outputs per window -> grounding and merging -> linking prompts (dictionary source)
-> linker answers -> kg.ttl and prov.ttl, which are parsed back and checked.

    python tests/test_kg_writer.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_kgc.candidates import CandidateGenerator, DictionarySource, linking_prompts
from go_kgc.chunking import Chunker, ground_triplets, merge_triplets
from go_kgc.kg_writer import ITSRDF, NIF, KGWriter, parse_link_answer, resolve_link
from go_kgc.ontology import load_ontology

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

ONTOLOGY = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dbo: <http://dbpedia.org/ontology/> .
dbo:Place a owl:Class .
dbo:PopulatedPlace a owl:Class ; rdfs:subClassOf dbo:Place .
dbo:Country a owl:Class ; rdfs:subClassOf dbo:PopulatedPlace .
dbo:Settlement a owl:Class ; rdfs:subClassOf dbo:PopulatedPlace .
dbo:City a owl:Class ; rdfs:subClassOf dbo:Settlement .
dbo:Person a owl:Class .
dbo:Royalty a owl:Class ; rdfs:subClassOf dbo:Person .
dbo:leader a owl:ObjectProperty ; rdfs:domain dbo:Place ; rdfs:range dbo:Person .
dbo:capital a owl:ObjectProperty ; rdfs:domain dbo:Country ; rdfs:range dbo:City .
dbo:country a owl:ObjectProperty ; rdfs:domain dbo:Place ; rdfs:range dbo:Country .
dbo:foundingYear a owl:DatatypeProperty ; rdfs:domain dbo:Place ; rdfs:range xsd:gYear .
"""

TEXT = ("Philippe of Belgium is the leader of Belgium. It was founded in 1830. "
        "Its capital is Brussels. Paris is in France.")


def g(text, typ):
    return {"anchor_text": text, "anchor_type": typ}


def T(s, st, r, rt, o, ot, sa=None, oa=None, oat="entity"):
    return {"subject_grounding": g(sa or s, "entity"), "subject": s, "subject_type": st,
            "relation_grounding": g(rt, "relation"), "relation": r,
            "object_grounding": g(oa or o, oat), "object": o, "object_type": ot}


# what the model "outputs" for each window text (keyed by the window's first words)
MODEL = {
    "Philippe": [T("Belgium", "Country", "leader", "is the leader of", "Philippe of Belgium", "Royalty"),
                 T("Belgium", "Country", "foundingYear", "was founded in", "1830", "xsd:gYear",
                   sa="It", oat="literal")],
    "It was": [T("Belgium", "Country", "foundingYear", "was founded in", "1830", "xsd:gYear",
                 sa="It", oat="literal"),
               T("Belgium", "Country", "Capital", "capital is", "Brussels", "City", sa="Its")],
    "Its capital": [T("Belgium", "Country", "Capital", "capital is", "Brussels", "City", sa="Its"),
                    T("Paris", "City", "country", "is in", "France", "Country"),
                    T("Paris", "City", "twinTown", "is in", "France", "Country"),
                    T("France", "Monarchy", "capital", "is in", "Paris", "City")],
}

DICTIONARY = {
    "3343": {"wikipedia_title": "Belgium", "short_description": "Country in Western Europe",
             "wikipedia_summary": "Belgium is a country.", "wikidata_id": "Q31"},
    "7": {"wikipedia_title": "Philippe of Belgium", "short_description": "King of the Belgians",
          "wikipedia_summary": "Philippe is King of the Belgians.", "wikidata_id": "Q155004"},
    "20": {"wikipedia_title": "Brussels Airport", "short_description": "Airport",
           "wikipedia_summary": "An airport near Brussels.", "wikidata_id": "Q213"},
    "30": {"wikipedia_title": "Paris", "short_description": "Capital of France",
           "wikipedia_summary": "Paris is a city.", "wikidata_id": "Q90"},
    "40": {"wikipedia_title": "France", "short_description": "Country",
           "wikipedia_summary": "France is a country.", "wikidata_id": "Q142"},
}


def linker(row):
    """Stand-in for the linking model."""
    want = {"Philippe of Belgium": "Philippe of Belgium", "Belgium": "Belgium", "Paris": "Paris"}
    if row["mention"] == "Brussels":
        return "None of the candidates"
    if row["mention"] == "France":
        return "Maybe 40 or 30"                       # unparseable: two IDs
    title = want[row["mention"]]
    shown = row["candidates"][row["candidate_titles"].index(title)]
    return f"Answer: {shown}." if row["anchor_text"] == "It" else shown


def main():
    fails = []
    check = lambda ok, msg: ok or fails.append(msg)

    # answer parsing
    cands = ["11", "22"]
    for text, want in [("22", ("22", "exact")), (" 'Answer: 11.' ", ("11", "exact")),
                       ("None of the candidates", (None, "exact")), ("The answer is 22.", ("22", "recovered")),
                       ("11 or 22", (None, "unparseable")), ("99", ("99", "not_a_candidate")),
                       ("<think></think>\n11", ("11", "exact")), (None, (None, "unparseable"))]:
        check(parse_link_answer(text, cands) == want, f"parse {text!r}: {parse_link_answer(text, cands)}")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "onto.ttl").write_text(ONTOLOGY)
        (d / "dict.json").write_text(json.dumps(DICTIONARY))
        onto = load_ontology([d / "onto.ttl"])

        # windows -> model -> grounding -> merging
        results = []
        for c in Chunker(window=2, stride=1).chunks(TEXT):
            key = next(k for k in MODEL if c.text.startswith(k))
            grounded, issues = ground_triplets(c, MODEL[key])
            check(not issues, f"grounding issues: {issues}")
            results.append((c, grounded))
        merged, _ = merge_triplets(results)
        check(len(merged) == 6, f"{len(merged)} merged triplets, expected 6")

        # linking
        gen = CandidateGenerator(DictionarySource(str(d / "dict.json")))
        rows = linking_prompts("doc1", TEXT, merged, gen, shuffle=True)
        check("1830" not in [r["anchor_text"] for r in rows], "a literal anchor got a linking prompt")
        links = {json.dumps(r["span"]): resolve_link(r, linker(r)) for r in rows}

        w = KGWriter(onto, base="http://example.org/test/", link_target="wikidata",
                     extraction_model="extractor-x", linking_model="linker-y", run_id="r1")
        w.add_document("doc1", TEXT, merged, links)
        report = w.serialize(str(d / "kg.ttl"), str(d / "prov.ttl"))
        kg, prov = Graph().parse(d / "kg.ttl"), Graph().parse(d / "prov.ttl")

    WD, DBO = "http://www.wikidata.org/entity/", "http://dbpedia.org/ontology/"
    belgium, brussels = URIRef(WD + "Q31"), URIRef("http://example.org/test/entity/Brussels")
    france = URIRef("http://example.org/test/entity/France")
    check((belgium, URIRef(DBO + "leader"), URIRef(WD + "Q155004")) in kg, "leader triple")
    check((belgium, URIRef(DBO + "foundingYear"), Literal("1830", datatype=XSD.gYear)) in kg,
          "typed literal")
    check((belgium, URIRef(DBO + "capital"), brussels) in kg,
          "'Capital' (letter case) resolved, NIL Brussels minted")
    check((belgium, OWL.sameAs, URIRef("http://dbpedia.org/resource/Belgium")) in kg, "owl:sameAs")
    check((belgium, RDF.type, URIRef(DBO + "Country")) in kg, "rdf:type")
    check((belgium, RDFS.label, Literal("Belgium", lang="en")) in kg, "label")
    check(URIRef(DBO + "twinTown") not in set(kg.predicates()), "unknown relation written")
    check((URIRef(WD + "Q90"), URIRef(DBO + "country"), france) in kg, "unparseable answer -> minted France")
    check(report.get("triples") == 5 and report.get("skipped_unknown_relation") == 1, f"report {report}")
    check(report.get("unknown_types") == 1 and report.get("domain_range_violations") == 1,
          f"unknown type / violation: {report} {w.issues}")
    check(report.get("entities_linked") == 3 and report.get("entities_minted") == 2, f"entities {report}")

    # provenance: the pronoun "It" points to Belgium, every triple has its statement
    it = URIRef("http://example.org/test/doc/doc1#char=46,48")
    check((it, ITSRDF.taIdentRef, belgium) in prov and (it, NIF.anchorOf, Literal("It")) in prov,
          "pronoun phrase")
    check(len(set(prov.subjects(RDF.type, RDF.Statement))) == 5, "one statement per triple")
    lit_stmt = next(s for s in prov.subjects(RDF.object, Literal("1830", datatype=XSD.gYear)))
    check(len(set(prov.objects(lit_stmt, URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")))) == 1,
          "a fact seen in two overlapping windows has one evidence")
    check(len(kg) > 0 and len(prov) > len(kg), "graphs filled")

    print(f"kg: {len(kg)} triples, prov: {len(prov)} triples; report {report}")
    for i in w.issues:
        print("  issue:", i)
    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "FAIL")
    return not fails


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
