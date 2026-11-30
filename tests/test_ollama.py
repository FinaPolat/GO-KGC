"""The Ollama backend and kg_app.py against a fake Ollama server (no Ollama, GPU or network).

    python tests/test_ollama.py

Checks: the default model pulled from Hugging Face on first use (and not again), the raw Qwen3 prompt with the empty think block, greedy options (temperature 0,
repeat_penalty 1, num_ctx), the graph and links of kg_app.py with a dictionary, a rerun
answered from the cache (no requests), retries on 503, a missing model or server stopped
before any request, --ollama_prompt_format template via /api/chat, and the output files
that evaluate.py --run_dir reads.
"""
import json
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "apps")]   # go_kgc/ and the apps

from go_kgc.ollama_client import OllamaClient, qwen3_prompt  # noqa: E402
import go_kgc.candidates as candidates  # noqa: E402
import kg_app  # noqa: E402
from go_kgc import pipeline  # noqa: E402

# ---- fake Wikipedia (knows Belgium only) and Wikidata (knows both) APIs, in-process
WP_PAGES = {3343: {"title": "Belgium", "qid": "Q31", "desc": "Country in Western Europe",
                   "extract": "Belgium is a country in Northwestern Europe."},
            9999: {"title": "Belgium, Wisconsin", "qid": "Q2327", "desc": "Village in Wisconsin",
                   "extract": "Belgium is a village in Ozaukee County."}}
WD_ITEMS = {"Belgium": [("Q2327", "Belgium (village)", "village in Wisconsin"), ("Q31", "Belgium", "country in Western Europe")],
            "Brussels": [("Q239", "Brussels", "capital of Belgium")]}
API_CALLS = []


def fake_http_get(url, params, user_agent, timeout=30):
    API_CALLS.append((url, params.get("action"), params.get("gsrsearch") or params.get("search") or params.get("pageids")))
    assert user_agent.startswith("GO-KGC-app/1.0"), user_agent
    if "wikidata" in url:
        return {"search": [{"id": q, "label": l, "description": d} for q, l, d in WD_ITEMS.get(params["search"], [])]}
    if params.get("generator") == "search":
        hits = [pid for pid, pg in WP_PAGES.items() if params["gsrsearch"] in pg["title"]]
        return {"query": {"pages": [{"pageid": pid, "title": WP_PAGES[pid]["title"], "index": i + 1,
                                     "pageprops": {"wikibase_item": WP_PAGES[pid]["qid"]}} for i, pid in enumerate(hits)]}}
    pages = [{"pageid": int(pid), "title": WP_PAGES[int(pid)]["title"], "extract": WP_PAGES[int(pid)]["extract"],
              "description": WP_PAGES[int(pid)]["desc"], "pageprops": {"wikibase_item": WP_PAGES[int(pid)]["qid"]}}
             for pid in params["pageids"].split("|")]
    return {"query": {"pages": pages}}


ONLINE = {"ok": True}
candidates._http_get = fake_http_get
pipeline.unreachable_apis = lambda kb, ua, timeout=20: {} if ONLINE["ok"] else {
    n: "ConnectionError: offline" for n in kb.split("+") if n in ("wikipedia", "wikidata")}

ONTOLOGY = """@prefix ex: <http://example.org/onto#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:Place a owl:Class .
ex:Country a owl:Class ; rdfs:subClassOf ex:Place .
ex:City a owl:Class ; rdfs:subClassOf ex:Place .
ex:capital a owl:ObjectProperty ; rdfs:domain ex:Country ; rdfs:range ex:City .
ex:population a owl:DatatypeProperty ; rdfs:domain ex:Place ; rdfs:range xsd:integer .
"""
DOC = "Brussels is the capital of Belgium. It has a population of 11500000."
DICTIONARY = {
    "3343": {"wikipedia_title": "Belgium", "short_description": "Country in Western Europe",
             "wikipedia_summary": "Belgium is a country in Northwestern Europe.", "wikidata_id": "Q31"},
    "3708": {"wikipedia_title": "Brussels", "short_description": "Capital of Belgium",
             "wikipedia_summary": "Brussels is the capital of Belgium.", "wikidata_id": "Q239"},
    "9999": {"wikipedia_title": "Belgium, Wisconsin", "short_description": "Village in Wisconsin",
             "wikipedia_summary": "Belgium is a village in Ozaukee County.", "wikidata_id": "Q2327"},
}


def g(text, typ):
    return {"anchor_text": text, "anchor_type": typ}


def extraction_answer(window):
    triplets = []
    if "capital of Belgium" in window:
        triplets.append({"subject_grounding": g("Belgium", "entity"), "subject": "Belgium", "subject_type": "Country",
                         "relation_grounding": g("capital", "relation"), "relation": "capital",
                         "object_grounding": g("Brussels", "entity"), "object": "Brussels", "object_type": "City"})
    if "population of" in window:
        triplets.append({"subject_grounding": g("It", "entity"), "subject": "Belgium", "subject_type": "Country",
                         "relation_grounding": g("population", "relation"), "relation": "population",
                         "object_grounding": g("11500000", "literal"), "object": "11500000",
                         "object_type": "xsd:integer"})
    return "```json\n" + json.dumps({"anchors": [], "triplets": triplets}) + "\n```"


def linking_answer(prompt):
    refers = re.search(r"Refers to: (.*)", prompt).group(1).strip()
    for pid, title in re.findall(r"^ID: (\d+) \| ([^|\n]*?)(?: \|.*)?$", prompt, re.M):
        if title.strip() == refers:
            return pid
    return "None of the candidates"


class Fake:
    requests, fail_next, models, pulls = [], 0, ["gokgc:latest"], []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            return self._send(200, {"version": "0.12.0"})
        if self.path == "/api/tags":
            return self._send(200, {"models": [{"name": m, "model": m, "digest": "sha256:abc"} for m in Fake.models]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._send(200, {"model_info": {"qwen3.context_length": 40960}})
        if self.path == "/api/pull":
            Fake.pulls.append(req["model"])
            if req["model"].startswith("hf.co/FinaPolat/"):
                events = [{"status": "pulling manifest"},
                          {"status": "pulling abc", "digest": "sha256:abc", "total": 8_700_000_000, "completed": 0},
                          {"status": "pulling abc", "digest": "sha256:abc", "total": 8_700_000_000,
                           "completed": 8_700_000_000},
                          {"status": "verifying sha256 digest"}, {"status": "success"}]
                Fake.models.append(req["model"])
            else:
                events = [{"status": "pulling manifest"}, {"error": "pull model manifest: file does not exist"}]
            body = "".join(json.dumps(e) + "\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        Fake.requests.append((self.path, req))
        if Fake.fail_next:
            Fake.fail_next -= 1
            return self._send(503, {"error": "server busy"})
        if self.path == "/api/generate":
            prompt = req["prompt"]
            user = prompt.split("<|im_start|>user\n", 1)[1]
        else:
            prompt = user = req["messages"][-1]["content"]
        if user.startswith("Extract a knowledge graph"):
            window = json.loads(re.search(r"Input text:\n(.*)\n\nOntology schema:", user, re.S).group(1))
            text = extraction_answer(window)
        else:
            text = linking_answer(user)
        if self.path == "/api/generate":
            return self._send(200, {"response": text, "done": True, "done_reason": "stop",
                                    "prompt_eval_count": 100, "eval_count": 20})
        self._send(200, {"message": {"role": "assistant", "content": text}, "done": True, "done_reason": "stop"})


def start():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def expect_exit(fn, words):
    try:
        fn()
    except SystemExit as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError(f"expected SystemExit mentioning {words}")


def main():
    srv, url = start()
    tmp = Path(tempfile.mkdtemp())
    (tmp / "docs").mkdir()
    (tmp / "docs" / "belgium.txt").write_text(DOC, encoding="utf-8")
    (tmp / "onto").mkdir()
    (tmp / "onto" / "places.ttl").write_text(ONTOLOGY, encoding="utf-8")
    (tmp / "dict.json").write_text(json.dumps(DICTIONARY), encoding="utf-8")

    # 1. the prompt format
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert qwen3_prompt(msgs) == ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
                                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # 2. the app, end to end
    out = tmp / "kg"
    code = kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--dictionary", str(tmp / "dict.json"),
                        "--out", str(out), "--ollama_url", url])
    assert code == 0, code
    assert Fake.pulls == [kg_app.DEFAULT_MODEL], Fake.pulls
    sent = len(Fake.requests)
    assert sent > 0
    for path, req in Fake.requests:
        assert path == "/api/generate" and req["raw"] is True and req["model"] == kg_app.DEFAULT_MODEL
        o = req["options"]
        assert o["temperature"] == 0 and o["top_k"] == 1 and o["repeat_penalty"] == 1.0, o
        assert o["num_ctx"] == 10240 and o["num_predict"] == 4096 and "<|im_end|>" in o["stop"], o
        assert req["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    kg = (out / "kg.ttl").read_text()
    assert "wd:Q31" in kg and "wd:Q239" in kg, kg                  # linked through the dictionary
    assert "Q2327" not in kg                                       # not the village
    assert ":capital wd:Q239" in kg, kg
    assert ":population 11500000" in kg, kg                        # the pronoun's fact, an xsd:integer
    for f in ("prov.ttl", "report.json", "triplets.jsonl", "extraction_predictions.jsonl",
              "linking_predictions.jsonl", "ollama_cache.jsonl"):
        assert (out / f).is_file(), f
    report = json.loads((out / "report.json").read_text())
    assert report["llm"][kg_app.DEFAULT_MODEL]["backend"] == "ollama" and report["writer"]["triples"] == 2, report["writer"]
    links = [json.loads(l)["link"] for l in open(out / "linking_predictions.jsonl")]
    assert {l["qid"] for l in links} == {"Q31", "Q239"}, links

    # 3. rerun: everything from the cache
    Fake.requests.clear()
    assert kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--dictionary", str(tmp / "dict.json"),
                        "--out", str(out), "--ollama_url", url]) == 0
    assert not Fake.requests, Fake.requests
    assert Fake.pulls == [kg_app.DEFAULT_MODEL], "pulled again"
    assert (out / "kg.ttl").read_text().count("wd:Q31") == kg.count("wd:Q31")

    # 4. retries on 503
    c = OllamaClient(url, "gokgc", retries=2)
    Fake.fail_next = 1
    ans = c.chat_many([[{"role": "user", "content": "Entity linking\nRefers to: Belgium\nID: 7 | Belgium"}]])
    assert ans[0] is not None and c.stats["requests"] == 1, (ans, c.stats)

    # 5. no dictionary and no internet: auto -> no linking; and the template format through /api/chat
    ONLINE["ok"] = False
    Fake.requests.clear()
    out2 = tmp / "kg_nolink"
    assert kg_app.main([str(tmp / "docs" / "belgium.txt"), "--schema", str(tmp / "onto" / "places.ttl"),
                        "--out", str(out2), "--ollama_url", url, "--model", "gokgc",
                        "--", "--ollama_prompt_format", "template"]) == 0
    assert Fake.requests and all(p == "/api/chat" for p, _ in Fake.requests)
    assert "ex:Belgium a" in (out2 / "kg.ttl").read_text()               # minted, not linked
    assert not (out2 / "linking_predictions.jsonl").exists()
    assert kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(tmp / "q4"),
                        "--ollama_url", url, "--quant", "Q4_K_M"]) == 0
    ONLINE["ok"] = True

    # 5b. linking through the online APIs (no dictionary)
    def run_kb(name, *kb):
        o = tmp / f"kb_{name}"
        assert kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(o),
                            "--ollama_url", url, *kb]) == 0
        links = {json.loads(l)["mention"]: json.loads(l)["link"] for l in open(o / "linking_predictions.jsonl")}
        return (o / "kg.ttl").read_text(), links, json.loads((o / "report.json").read_text())
    API_CALLS.clear()
    kg_w, links, rep = run_kb("auto")                                    # auto, online -> Wikipedia
    assert rep["settings"]["kb"] == "wikipedia" and API_CALLS and all("wikipedia" in u for u, _, _ in API_CALLS)
    assert links["Belgium"]["id"] == "3343" and links["Belgium"]["qid"] == "Q31"
    assert links["Brussels"]["status"] == "no_candidates"               # not in the fake Wikipedia
    assert rep["linking"]["no_candidates"] == 1, rep["linking"]          # counted once
    assert "wd:Q31 a" in kg_w and "dbr:Belgium" in kg_w and "ex:Brussels" in kg_w, kg_w
    calls = len(API_CALLS)
    run_kb("auto")                                                      # rerun: searches from the cache
    assert len(API_CALLS) == calls, API_CALLS[calls:]
    kg_d, links, rep = run_kb("wikidata", "--kb", "wikidata")
    assert links["Belgium"]["id"] == "Q31" and links["Brussels"]["id"] == "Q239", links
    assert "wd:Q31 a" in kg_d and "wd:Q239 a" in kg_d and "Q2327" not in kg_d, kg_d
    kg_c, links, rep = run_kb("combined", "--kb", "wikipedia+wikidata")
    assert links["Belgium"]["source"] == "wikipedia" and links["Brussels"]["source"] == "wikidata", links
    assert "wd:Q31 a" in kg_c and "wd:Q239 a" in kg_c and "dbr:Belgium" in kg_c, kg_c
    ONLINE["ok"] = False
    expect_exit(lambda: kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(tmp / "off"),
                                     "--ollama_url", url, "--kb", "wikidata"]), ["cannot reach the Wikidata API"])
    ONLINE["ok"] = True
    assert Fake.pulls[-1] == "hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M", Fake.pulls

    # 6. stopped before any request: unknown model, no server
    Fake.requests.clear()
    expect_exit(lambda: kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(tmp / "x"),
                                     "--ollama_url", url, "--model", "nope"]), ["cannot pull nope", "does not exist"])
    expect_exit(lambda: kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(tmp / "z"),
                                     "--ollama_url", url, "--model", "other", "--", "--no_pull"]),
                ["other", "not in Ollama", "ollama pull other"])
    expect_exit(lambda: kg_app.main([str(tmp / "docs"), "--schema", str(tmp / "onto"), "--out", str(tmp / "y"),
                                     "--ollama_url", "http://127.0.0.1:1"]), ["cannot reach Ollama"])
    assert not Fake.requests
    srv.shutdown()
    print("test_ollama: all checks passed")


if __name__ == "__main__":
    main()
