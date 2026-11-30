"""The demo chat sees the built run: kg_demo.run_material puts the pipeline record (models,
knowledge base, retrieval, settings, counts), the facts with their evidence sentences, the
entities with their IRIs and owl:sameAs, each mention's linking candidates and answer, the
documents and kg.ttl into the system prompt, in free chat and when answering from the graph. Against a fake Ollama server;
no model, network or NLTK data needed.

    python tests/test_demo_context.py
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "apps"), str(HERE)]

try:
    import gradio  # noqa: F401
except ImportError:
    print("SKIP: the demo needs Gradio: pip install -e '.[app]'")
    sys.exit(0)

import test_demo as TD  # noqa: E402  (fake Ollama server with a chat endpoint)
import test_ollama as T  # noqa: E402
import test_prov_spans as P  # noqa: E402  (a document, windows and grounded triplets)
import kg_demo as D  # noqa: E402
from go_kgc.chunking import Chunk, merge_triplets  # noqa: E402
from go_kgc.kg_writer import KGWriter, resolve_link  # noqa: E402
from go_kgc.ontology import load_ontology  # noqa: E402

ONTOLOGY = sorted((HERE.parent / "examples" / "ontology").glob("*.ttl"))


def build_run(folder):
    """kg.ttl, prov.ttl and report.json of a small run; Amsterdam linked to a KB entry with sameAs."""
    onto = load_ontology(ONTOLOGY)
    w0 = Chunk(0, 0, 68, P.TEXT[0:68], (0, 1), tuple(P.SENTS[0:2]))
    w1 = Chunk(1, 43, 91, P.TEXT[43:91], (1, 2), tuple(P.SENTS[1:3]))
    t_country = P.triplet("Schiphol", "Airport", "country", "Netherlands", "Country",
                          P.g("Schiphol", "entity"), P.g("is an airport in", "relation"), P.g("Netherlands", "entity"))
    t_capital = P.triplet("Netherlands", "Country", "capital", "Amsterdam", "City",
                          P.g("Its", "entity"), P.g("capital is", "relation"), P.g("Amsterdam", "entity"))
    merged, _ = merge_triplets([(w0, [t_country, t_capital]), (w1, [t_capital])])
    row = {"candidates": ["1"], "id_map": {"1": "844"}, "candidate_sources": ["dictionary"],
           "candidate_titles": ["Amsterdam"], "candidate_qids": ["Q727"],
           "candidate_same_as": [["https://en.wikipedia.org/?curid=844", "http://www.wikidata.org/entity/Q727"]]}
    links = {json.dumps(P.sp("Amsterdam")): resolve_link(row, "1")}
    writer = KGWriter(onto, extraction_model="go-kgc-test")
    writer.add_document("doc1", P.TEXT, merged, links)
    folder.mkdir(parents=True, exist_ok=True)
    writer.serialize(str(folder / "kg.ttl"), str(folder / "prov.ttl"))
    report = {"settings": {"model": "go-kgc-test", "api": "ollama", "window": 2, "stride": 1, "kb": "dictionary",
                           "dictionary": "/data/go-kgc/kb/entities.json", "top_k": 10, "link_target": "wikidata",
                           "strict": False, "no_shuffle": False},
              "started": "2026-11-28T20:00:00+00:00", "finished": "2026-11-28T20:01:00+00:00",
              "ontology": {"summary": "41 classes, 52 relations"},
              "extraction": {"windows": 2, "triplets": 2, "failed_requests": 0, "unparseable": 0, "truncated": 0,
                             "anchors_not_found": 0},
              "candidate_source": {"kb": "dictionary", "library": "bm25s 0.2", "k1": 1.2, "b": 0.75},
              "linking": {"mentions": 4, "exact": 1, "nil": 1, "no_candidates": 2}, "issues": {}}
    (folder / "report.json").write_text(json.dumps(report))
    rec = lambda words, name, typ, titles, qids, link: {
        "doc_id": "doc1", "span": P.sp(words),
        "anchor_text": words, "mention": name, "entity_type": typ, "candidate_titles": titles,
        "candidate_qids": qids, "link": link}
    rows = [rec("Amsterdam", "Amsterdam", "City", ["Amsterdam", "Amsterdam (disambiguation)", "Amsterdam, New York"],
                ["Q727", None, "Q463950"], {**links[json.dumps(P.sp("Amsterdam"))]}),
            rec("Its", "Netherlands", "Country", ["Caribbean Netherlands", "Netherlands Antilles"], ["Q27561", "Q25227"],
                {"status": "nil", "id": None}),
            rec("Schiphol", "Schiphol", "Airport", [], [], {"status": "no_candidates", "id": None})]
    with open(folder / "linking_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    tmp = Path(tempfile.mkdtemp())
    build_run(tmp / "run")
    state = {"kg_dir": str(tmp / "run")}
    run = D.register_run(D.ProvRun.load(tmp / "run", ontology=[str(o) for o in ONTOLOGY]), state)
    state["facts"] = D.prov_facts(run)
    assert len(state["facts"]) == 2, state["facts"]

    # 0. the provenance table: each triple's anchor span, with character offsets in the document
    by = {r[2]: r[5] for r in run.table("doc1")}
    for rel, span in by.items():
        for line in span.split("\n"):
            for part in line.split(" · "):
                words, b, e = part[3:].rsplit(" [", 1)[0].strip('"'), *map(int, part.rsplit("[", 1)[1].split("]")[0].split("-"))
                assert P.TEXT[b:e] == words, (part, P.TEXT[b:e])
    assert by["country"].startswith('S "Schiphol" [') and ' · R "is an airport in" [' in by["country"], by
    assert by["capital"] == 'S "Its" [43-46] · R "capital is" [47-57] · O "Amsterdam" [58-67]', by
    ev = {"subject": [{"words": "Its", "begin": 43, "end": 46}], "relation": [], "object": []}
    assert D.ProvRun.anchor_spans({"evidence": [ev, dict(ev)]}) == 'S "Its" [43-46] (2×)'   # same words, twice

    # 1. everything fits: summary, facts with sentences, entities with links, document, kg.ttl
    text, n, left = D.run_material(state)
    capital = next(f for f in state["facts"] if "| capital |" in f["line"])
    assert n == 2 and left == [], (n, left)
    assert f"[{capital['n']}] Netherlands [Country] | capital | Amsterdam [City] -- “Its capital is Amsterdam.” (doc1)" \
        in text, text
    assert "Documents (1): doc1" in text and "Extraction model: go-kgc-test" in text and "linked to the knowledge base: 1" in text
    # the pipeline record: models, windows, the knowledge base and its retrieval, linking counts
    assert "# Pipeline run" in text and "(served by ollama)" in text and "windows of 2 sentence(s), stride 1" in text, text
    assert "Knowledge base: a local knowledge base, searched with BM25" in text and "file entities.json" in text, text
    assert "k1 1.2" in text and "the top 10 per mention were shown to the linking model, in shuffled order" in text, text
    assert "linked to the knowledge base: 1; answered None of the candidates: 1; no candidates found (not asked): 2." in text, text
    assert "named by their wikidata IRI" in text and "Ontology: 41 classes, 52 relations." in text, text
    # the linking record: each mention's candidates and the answer
    assert "# Entity linking:" in text, text
    assert '“Amsterdam” [City] (doc1): Amsterdam (Q727); Amsterdam (disambiguation); Amsterdam, New York (Q463950) -> chose Amsterdam' in text, text
    assert '“Its” (= Netherlands) [Country] (doc1): Caribbean Netherlands (Q27561); Netherlands Antilles (Q25227) -> None of the candidates' in text, text
    assert '“Schiphol” [Airport] (doc1): none -> not asked: no candidates found' in text, text
    assert "Amsterdam [City]: <http://www.wikidata.org/entity/Q727>" in text, text          # linked, its sameAs:
    assert "<http://dbpedia.org/resource/Amsterdam>" in text and "<https://en.wikipedia.org/wiki/Amsterdam>" in text, text
    assert "Netherlands [Country]:" in text and "not linked to the knowledge base" in text, text
    assert f"# Document doc1\n{P.TEXT}" in text and "# kg.ttl" in text and "@prefix" in text, text

    # 2. too long for the context: the facts first, the rest named as left out
    text, n, left = D.run_material(state, max_chars=700)
    assert n >= 1 and "kg.ttl" in left, (n, left)
    assert text.endswith(".") and "Not included here" in text and "kg.ttl" in text.split("Not included here")[1], text

    # 3. the chat: free chat sees the run, graph mode answers only from it, no run = plain chat
    T.Fake.models = []
    T.Fake.pulls.clear()
    srv, url = TD.start()
    chat = lambda msg, hist, st, graph: TD.last(D.respond(msg, hist, st, graph, 0, D.CHAT_SYSTEM, "Q8_0", "", url))
    hist, _, _ = chat("Hello!", [], {}, False)
    prompt = TD.CHAT[-1][0]
    assert f"<|im_start|>system\n{D.CHAT_SYSTEM}<|im_end|>" in prompt, prompt       # no run: as before

    hist, _, _ = chat("Where does the capital fact come from?", [], state, False)
    prompt = TD.CHAT[-1][0]
    assert prompt.startswith(f"<|im_start|>system\n{D.CHAT_SYSTEM}{D.RUN_INTRO}"), prompt[:400]
    assert "Its capital is Amsterdam." in prompt and "# kg.ttl" in prompt and "<http://www.wikidata.org/entity/Q727>" in prompt
    assert not (hist[-1].get("metadata") or {}).get("title"), "free chat: no evidence note without citations"

    hist, _, _ = chat("Which is the capital? cite please", hist, state, False)
    assert hist[-1]["metadata"]["title"] == D.EVIDENCE_TITLE, hist[-1]                # citations: evidence shown
    assert "Its capital is Amsterdam." in D.as_text(hist[-1]["content"])

    hist, _, _ = chat("What is the capital?", [], state, True)
    prompt = TD.CHAT[-1][0]
    assert prompt.startswith(f"<|im_start|>system\n{D.GRAPH_SYSTEM}"), prompt[:300]
    assert D.RUN_INTRO not in prompt and "Its capital is Amsterdam." in prompt
    assert D.as_text(hist[-2]["content"]).startswith("_(answered from the knowledge graph: 2 of 2 facts"), hist[-2]
    assert hist[-1]["metadata"]["title"] == D.MATCH_TITLE                              # graph mode keeps its fallback

    # 4. an earlier run opened in the Provenance tab: the same material, kg.ttl from the opened file
    st2, msg, _ = D.prov_open(str(tmp / "run" / "prov.ttl"), str(tmp / "run" / "kg.ttl"), [str(o) for o in ONTOLOGY],
                              None, {})
    text2, n2, left2 = D.run_material(st2)
    assert msg.startswith("Opened") and n2 == 2 and left2 == [] and "# kg.ttl" in text2 and "Q727" in text2
    assert "# Pipeline run" in text2 and "Knowledge base:" not in text2 and "# Entity linking" not in text2  # no records
    st3, msg, _ = D.prov_open(str(tmp / "run" / "prov.ttl"), str(tmp / "run" / "kg.ttl"), [str(o) for o in ONTOLOGY],
                              [str(tmp / "run" / "report.json"), str(tmp / "run" / "linking_predictions.jsonl")], {})
    text3 = D.run_material(st3)[0]
    assert "file entities.json" in text3 and "-> chose Amsterdam" in text3, text3                      # with records
    srv.shutdown()
    print(f"PASS (run material: {len(D.run_material(state)[0])} characters; free chat, graph mode, opened run)")


if __name__ == "__main__":
    main()