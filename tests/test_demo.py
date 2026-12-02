"""kg_demo.py against a fake Ollama server (no Ollama, GPU or network).

    python tests/test_demo.py

Checks: chat in non-thinking mode (the raw Qwen3 prompt with the empty think block,
Qwen3's chat sampling, streamed); an unwanted reasoning block shown as a collapsed note
and kept out of the next prompt; the model pulled on first use; history trimmed to the
context; building a KG through the pipeline (with a dictionary) and its summary in the
chat; answering from the graph (the facts in the system prompt, the context note kept out
of the history); a clear message when Ollama is not running or the build fails.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "apps")]
sys.path.insert(0, str(HERE))

try:
    import gradio  # noqa: F401
except ImportError:
    print("SKIP: the demo needs Gradio: pip install -e '.[app]'")
    sys.exit(0)

import test_ollama as T  # noqa: E402  (fake server, documents, ontology, dictionary)
import kg_demo as D  # noqa: E402
from kg_app import model_name  # noqa: E402
DEFAULT_MODEL = model_name("Q8_0")   # the version the tests below ask for

CHAT = []   # (prompt, options) of every streamed request


def chat_reply(prompt):
    user = prompt.rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    if "Facts:" in prompt and "cite" in user:
        n = prompt.split("| capital |")[0].rsplit("[", 2)[-2].split("]")[0]   # the capital fact's number
        return f"Brussels [{n}]."
    if "Facts:" in prompt:
        return "Brussels is the capital of Belgium, according to the graph."
    if "think please" in user:
        return "<think>\nThe user wants a greeting.\n</think>\n\nHi!"
    if "empty think" in user:
        return "<think>\n\n</think>\n\nPlain answer."
    return "Hello there, how can I help?"


class Handler(T.Handler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        raw = self.rfile.read(length)
        req = json.loads(raw)
        if self.path == "/api/generate" and req.get("stream"):
            CHAT.append((req["prompt"], req["options"]))
            text = chat_reply(req["prompt"])
            chunks = [text[i:i + 5] for i in range(0, len(text), 5)]
            body = "".join(json.dumps({"response": c, "done": False}) + "\n" for c in chunks)
            body += json.dumps({"response": "", "done": True, "done_reason": "stop"}) + "\n"
            body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        # everything else (tags, pull, non-streamed extraction/linking): the app's fake
        import io
        self.rfile = io.BytesIO(raw)
        return super().do_POST()


def start():
    from http.server import ThreadingHTTPServer
    import threading
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def last(gen):
    out = None
    for out in gen:
        pass
    return out


def collect(gen):
    """Every update a handler yields, with a copy of the chat at that moment (as Gradio sends it)."""
    return [tuple(list(x) if isinstance(x, list) else x for x in step) for step in gen]


def texts(history):
    return [D.as_text(m["content"]) for m in history]


def main():
    T.Fake.models = []                    # the default model is not there yet: pulled on first use
    T.Fake.pulls.clear()
    srv, url = start()
    chat = lambda msg, hist, state=None, graph=False, temp=0.7: last(D.respond(
        msg, hist, state or {}, graph, temp, D.CHAT_SYSTEM, "Q8_0", "", url))

    # 0. versions: a bare quantization is the 8B model; "<size>:<quant>" picks the size
    assert model_name("Q8_0") == "hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0"
    assert D.current_model("14B:Q4_K_M", "") == "hf.co/FinaPolat/Qwen3-14B-GO-KGC-joint-gguf:Q4_K_M"
    assert D.current_model("32B:Q6_K", " my-model ") == "my-model"

    # 1. split_thinking
    assert D.split_thinking("Hi") == ("", "Hi", True)
    assert D.split_thinking("<think>\nwhy\n</think>\n\nHi") == ("why", "Hi", True)
    assert D.split_thinking("<think>\nhalf way") == ("half way", "", False)
    assert D.split_thinking("<think>\n\n</think>\n\nHi") == ("", "Hi", True)

    # 2. first message: model pulled, then a streamed answer in non-thinking mode
    hist, cleared, _ = chat("Hello!", [])
    assert T.Fake.pulls == [DEFAULT_MODEL], T.Fake.pulls
    assert cleared == "" and texts(hist) == ["Hello!", "Hello there, how can I help?"], hist
    prompt, opts = CHAT[-1]
    assert D.CHAT_SYSTEM.startswith("You are a knowledge graph construction assistant")
    assert prompt == (f"<|im_start|>system\n{D.CHAT_SYSTEM}<|im_end|>\n<|im_start|>user\nHello!"
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), prompt
    assert opts["temperature"] == 0.7 and opts["top_k"] == 20 and opts["top_p"] == 0.8, opts
    assert opts["num_ctx"] == 10240 and "<|im_end|>" in opts["stop"] and opts["repeat_penalty"] == 1.0

    # 3. the model reasons anyway: collapsed note above the answer, kept out of the next prompt
    hist, _, _ = chat("think please", hist)
    note, answer = hist[-2], hist[-1]
    assert note["metadata"]["title"] == D.REASONING_TITLE and note["metadata"]["status"] == "done"
    assert D.as_text(note["content"]) == "The user wants a greeting." and D.as_text(answer["content"]) == "Hi!"
    hist, _, _ = chat("and now?", hist, temp=0)
    prompt, opts = CHAT[-1]
    assert "The user wants a greeting" not in prompt and "<|im_start|>assistant\nHi!<|im_end|>" in prompt, prompt
    assert opts["temperature"] == 0 and opts["top_k"] == 1
    assert T.Fake.pulls == [DEFAULT_MODEL], "pulled again"
    hist2, _, _ = chat("empty think", [])
    assert texts(hist2) == ["empty think", "Plain answer."], hist2    # an empty block is no reasoning

    # 4. the history is trimmed to the context, starting with a user turn
    long = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 3000} for i in range(40)]
    msgs = D.model_messages(long + [{"role": "user", "content": "last"}], "S")
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and msgs[-1]["content"] == "last"
    assert sum(len(m["content"]) for m in msgs) <= (D.NUM_CTX - D.CHAT_MAX_TOKENS) * D.CHARS_PER_TOKEN

    # 5. build a KG through the pipeline; its summary in the chat
    tmp = Path(tempfile.mkdtemp())
    (tmp / "belgium.txt").write_text(T.DOC, encoding="utf-8")
    (tmp / "places.ttl").write_text(T.ONTOLOGY, encoding="utf-8")
    (tmp / "dict.json").write_text(json.dumps(T.DICTIONARY), encoding="utf-8")
    steps = collect(D.build([str(tmp / "belgium.txt")], "", [str(tmp / "places.ttl")], str(tmp / "dict.json"),
                            "auto", "Q8_0", "", url, hist, {}))
    assert "Building a knowledge graph" in D.as_text(steps[0][2][-1]["content"])
    log, files, hist, state, graph_box = steps[-1]
    summary = D.as_text(hist[-1]["content"])
    assert summary.startswith(D.KG_NOTE + " **Knowledge graph built** from 1 document(s): 2 triples"), summary
    assert "| Belgium | Country | capital | Brussels | City |" in summary, summary
    assert "linked to the knowledge base: 3" in summary, summary
    assert not any("Building a knowledge graph" in t for t in texts(hist)), "progress note left behind"
    assert {Path(f).name for f in files} >= {"kg.ttl", "prov.ttl", "report.json"}
    capital = next(f for f in state["facts"] if f["line"] == "Belgium [Country] | capital | Brussels [City]")
    assert "Brussels" in capital["sentence"] and capital["doc_id"] == "belgium", capital   # from prov.ttl
    assert state.get("prov") in D._runs, state
    assert graph_box["interactive"] is True and graph_box["value"] is True

    # 6. answering from the graph: facts in the system prompt; app notes not in the history
    hist, _, _ = chat("What is the capital of Belgium?", hist, state, graph=True)
    prompt, _ = CHAT[-1]
    assert f"[{capital['n']}] Belgium [Country] | capital | Brussels [City]" in prompt, prompt
    assert "Cite the facts you use" in prompt
    assert "Knowledge graph built" not in prompt and D.KG_NOTE not in prompt, prompt
    answer, note = hist[-2], hist[-1]
    assert D.as_text(answer["content"]).startswith("_(answered from the knowledge graph: 2 of 2 facts"), answer
    assert note["metadata"]["title"] == D.MATCH_TITLE, note        # no citation: honest fallback
    assert "capital" in D.as_text(note["content"]) and "↳ belgium:" in D.as_text(note["content"]), note
    hist, _, _ = chat("Which is the capital? cite please", hist, state, graph=True)
    note = hist[-1]
    assert note["metadata"]["title"] == D.EVIDENCE_TITLE, note
    assert f"**[{capital['n']}]** Belgium [Country] — *capital* — Brussels [City]" in D.as_text(note["content"]), note
    assert capital["sentence"].strip() in D.as_text(note["content"])
    hist, _, _ = chat("Thanks!", hist, state, graph=True)
    assert "_(answered from" not in CHAT[-1][0], "context note sent back to the model"
    assert "↳" not in CHAT[-1][0] and "Evidence" not in CHAT[-1][0], "evidence note sent back to the model"

    # 6b. the Provenance tab after the build
    info, docs, text, table, card, rdf, query = D.prov_refresh(state)
    assert "1 document(s), 2 triples with evidence" in info and "ontology checks: on" in info, info
    assert docs["choices"] in ([("belgium", "belgium")], ["belgium"]) and docs["value"] == "belgium", docs
    assert "<mark" in text and [r[1:4] for r in table] == [["Belgium", "capital", "Brussels"],
                                                          ["Belgium", "population", "11500000"]], table
    assert card == D.EMPTY_CARD and rdf == "" and query == ""

    class Evt:
        index = [0, 1]
    text, card, rdf, query = D.prov_select(state, "belgium", Evt())
    assert "Where it is in the text" in card and "Domain and range" in card or "domain" in card.lower(), card
    assert "rdf:Statement" in rdf and "prov:wasDerivedFrom" in rdf, rdf
    assert "SELECT ?evidence" in query and str(D.run_of(state).statements("belgium")[0]["id"]) in query
    assert all(x == {"__type__": "update"} for x in D.prov_select(state, "belgium", None))

    # 6c. opening an earlier run's files: prov.ttl alone, then with kg.ttl and the records
    kg_dir = Path(state["kg_dir"])
    st2, msg, box = D.prov_open(str(kg_dir / "prov.ttl"), None, None, None, {})
    run = D.run_of(st2)
    assert msg.startswith("Opened") and run is not None and box["interactive"] is True
    assert "no kg.ttl" in D.prov_refresh(st2)[0]
    assert [r[1:4] for r in run.table("belgium")][0] == ["Belgium", "capital", "Brussels"]  # names from anchors
    st3, msg, _ = D.prov_open(str(kg_dir / "prov.ttl"), str(kg_dir / "kg.ttl"), None,
                              [str(kg_dir / "extraction_predictions.jsonl"), str(kg_dir / "linking_predictions.jsonl")],
                              {})
    assert "pipeline records (window, raw answer, candidates; not in prov.ttl): extraction, linking" in \
        D.prov_refresh(st3)[0]
    card = D.prov_select(st3, "belgium", Evt())[1]
    assert "pipeline record" in card.lower() or "extraction_predictions" in card, card
    assert D.prov_open(None, None, None, None, {})[1] == "Add the run's prov.ttl."
    assert D.prov_refresh({})[0].startswith("No run yet")

    # 7. failures: a build without ontology, and no Ollama
    steps = collect(D.build([str(tmp / "belgium.txt")], "", [], None, "none", "Q8_0", "", url, [], {}))
    assert "could not be built" in D.as_text(steps[-1][2][-1]["content"]) and steps[-1][4] == {"__type__": "update"}
    hist, _, _ = last(D.respond("Hi", [], {}, False, 0.7, "", "Q8_0", "", "http://127.0.0.1:1"))
    assert "cannot reach Ollama" in D.as_text(hist[-1]["content"]), hist
    assert not any("Preparing" in t for t in texts(hist)), hist

    # 8. the page itself builds
    D.build_ui()
    srv.shutdown()
    print("test_demo: all checks passed")


if __name__ == "__main__":
    main()