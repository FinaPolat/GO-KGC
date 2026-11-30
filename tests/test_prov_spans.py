"""The text span of each triple in prov.ttl: merge_triplets keeps each mention's window and
the window's sentences that contain its anchors; KGWriter writes them as gokgc:sentence and
gokgc:window of the evidence node. No model, network or NLTK data needed.

    python tests/test_prov_spans.py
"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "apps")]
from rdflib import Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.namespace import PROV, RDF  # noqa: E402

from go_kgc.chunking import Chunk, merge_triplets  # noqa: E402
from go_kgc.kg_writer import NIF, KGWriter  # noqa: E402
from go_kgc.ontology import load_ontology  # noqa: E402

TEXT = "Schiphol is an airport in the Netherlands. Its capital is Amsterdam. Many people fly there."
SENTS = [(0, 42), (43, 68), (69, 91)]                       # the three sentences


def sp(word, start=0):
    s = TEXT.index(word, start)
    return [[s, s + len(word)]]


def g(word, typ, start=0):
    return {"anchor_text": word, "anchor_type": typ, "span": sp(word, start)}


def triplet(s, st, r, o, ot, sa, ra, oa):
    return {"subject": s, "subject_type": st, "relation": r, "object": o, "object_type": ot,
            "subject_grounding": sa, "relation_grounding": ra, "object_grounding": oa}


def main():
    onto = load_ontology(sorted((HERE.parent / "examples" / "ontology").glob("*.ttl")))
    w0 = Chunk(0, 0, 68, TEXT[0:68], (0, 1), tuple(SENTS[0:2]))      # windows of two sentences
    w1 = Chunk(1, 43, 91, TEXT[43:91], (1, 2), tuple(SENTS[1:3]))
    t_country = triplet("Schiphol", "Airport", "country", "Netherlands", "Country",
                        g("Schiphol", "entity"), g("is an airport in", "relation"), g("Netherlands", "entity"))
    t_capital = triplet("Netherlands", "Country", "capital", "Amsterdam", "City",
                        g("Its", "entity"), g("capital is", "relation"), g("Amsterdam", "entity"))
    merged, issues = merge_triplets([(w0, [t_country, t_capital]), (w1, [t_capital])])
    assert not issues, issues
    by_rel = {t["relation"]: t for t in merged}
    m_country, m_capital = by_rel["country"]["mentions"], by_rel["capital"]["mentions"]
    assert len(m_capital) == 1, m_capital                  # the second window repeats the same spans
    assert m_country[0]["sentence_span"] == [0, 42] and m_country[0]["sentences"] == 1, m_country
    assert m_capital[0]["sentence_span"] == [43, 68] and m_capital[0]["window_span"] == [0, 68], m_capital

    # a triple whose anchors lie in two sentences: the span covers both, not nif:Sentence
    t_two = triplet("Schiphol", "Airport", "city", "Amsterdam", "City",
                    g("Schiphol", "entity"), g("is", "relation"), g("Amsterdam", "entity"))
    (two,), _ = merge_triplets([(w0, [t_two])])
    assert two["mentions"][0]["sentence_span"] == [0, 68] and two["mentions"][0]["sentences"] == 2, two

    writer = KGWriter(onto, extraction_model="test-model")
    writer.add_document("doc1", TEXT, merged + [two], {})
    with tempfile.TemporaryDirectory() as tmp:
        kg_path, prov_path = Path(tmp, "kg.ttl"), Path(tmp, "prov.ttl")
        writer.serialize(str(kg_path), str(prov_path))
        prov = Graph().parse(prov_path)
        V = Namespace("http://example.org/gokgc/vocab#")
        doc = "http://example.org/gokgc/doc/doc1"
        checked = 0
        for ev in prov.subjects(RDF.type, PROV.Entity):
            sent, win = prov.value(ev, V.sentence), prov.value(ev, V.window)
            assert sent is not None and win is not None, f"evidence without text span: {ev}"
            assert (ev, PROV.wasDerivedFrom, sent) in prov
            assert (ev, PROV.wasDerivedFrom, URIRef(f"{doc}#char=0,{len(TEXT)}")) in prov   # the document, as before
            b, e = int(prov.value(sent, NIF.beginIndex)), int(prov.value(sent, NIF.endIndex))
            assert str(prov.value(sent, NIF.anchorOf)) == TEXT[b:e]
            assert prov.value(sent, NIF.referenceContext) == URIRef(f"{doc}#char=0,{len(TEXT)}")
            one = (sent, RDF.type, NIF.Sentence) in prov
            assert one == (TEXT[b:e].count(". ") == 0), (TEXT[b:e], one)
            checked += 1
        assert checked == 3, checked
        assert (URIRef(f"{doc}#char=43,68"), NIF.anchorOf, Literal("Its capital is Amsterdam.")) in prov

        import provenance_view                              # the demo's viewer still reads the file
        run = provenance_view.ProvRun.load_files(str(prov_path), str(kg_path))
        doc_id = next(iter(run.docs))
        sts = run.statements(doc_id)
        assert len(sts) == 3 and all(s["evidence"] and s["evidence"][0]["subject"] for s in sts), sts
    print(f"PASS ({checked} evidence nodes with sentence and window spans; viewer reads {len(sts)} statements)")


if __name__ == "__main__":
    main()
