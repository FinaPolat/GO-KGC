"""End-to-end test of `pipeline.py run` against a fake OpenAI-compatible server (real
HTTP on localhost), which answers like the extraction and linking models.

    python tests/test_pipeline.py
"""
import json
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from go_kgc import pipeline
import test_kg_writer as W          # the document, ontology, model outputs and dictionary

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

REQUESTS = []


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        user = body["messages"][-1]["content"]
        if user.startswith("Extract a knowledge graph"):
            text = json.loads(re.search(r"Input text:\n(\".*?\")\n\nOntology schema:", user, re.S).group(1))
            key = next(k for k in W.MODEL if text.startswith(k))
            answer = json.dumps({"anchors": [], "triplets": W.MODEL[key]}, indent=2)
        else:
            refers = re.search(r"Refers to: (.*)", user).group(1)
            anchor = re.search(r"Mention as written: (.*)", user).group(1)
            cands = dict((t, i) for i, t in re.findall(r"ID: (\d+) \| ([^|\n]+?)(?: \||$)", user, re.M))
            row = {"mention": refers, "anchor_text": anchor,
                   "candidates": list(cands.values()), "candidate_titles": list(cands.keys())}
            answer = W.linker(row)
        out = {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


OPENAI_REQUESTS = []
OPENAI_STATE = {"rate_limited": 3}
VLLM_ONLY = ("top_k", "min_p", "chat_template_kwargs", "max_tokens")


class FakeOpenAI(FakeModel):
    """Behaves like the OpenAI API: a key is required, unknown parameters are refused,
    the reasoning model refuses temperature, and the first requests are rate limited."""

    def _send(self, status, obj, headers=()):
        data = json.dumps(obj).encode()
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        if self.headers.get("Authorization") != "Bearer sk-test":
            self._send(401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}})
            return False
        return True

    def do_GET(self):
        if not self._authorized():
            return
        model = self.path.rsplit("/", 1)[-1]
        if model in ("gpt-test", "o-reasoner"):
            self._send(200, {"id": model, "object": "model"})
        else:
            self._send(404, {"error": {"message": f"The model `{model}` does not exist"}})

    def do_POST(self):
        if not self._authorized():
            self.rfile.read(int(self.headers["Content-Length"]))
            return
        length = int(self.headers["Content-Length"])
        raw = self.rfile.read(length)
        body = json.loads(raw)
        OPENAI_REQUESTS.append(body)
        bad = [k for k in VLLM_ONLY if k in body]
        if bad:
            return self._send(400, {"error": {"message": f"Unrecognized request argument supplied: {bad[0]}",
                                              "param": None}})
        if body["model"] == "o-reasoner" and "temperature" in body:
            return self._send(400, {"error": {"message": "Unsupported value: 'temperature' does not support 0.0 "
                                                         "with this model. Only the default (1) value is supported.",
                                              "type": "invalid_request_error", "param": "temperature",
                                              "code": "unsupported_value"}})
        if OPENAI_STATE["rate_limited"] > 0:
            OPENAI_STATE["rate_limited"] -= 1
            return self._send(429, {"error": {"message": "Rate limit reached"}}, [("Retry-After", "0")])
        # answer as the fake GO-KGC model does
        self.rfile = __import__("io").BytesIO(raw)
        self.headers.replace_header("Content-Length", str(len(raw)))
        FakeModel.do_POST(self)
        REQUESTS.pop()


def openai_checks(d, args, kg, check):
    """--api openai against FakeOpenAI: same graph as the vLLM run, only accepted parameters."""
    import os
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    base = [x for x in args]
    i = base.index("--server_info")
    base = base[:i] + base[i + 2:]
    old_key = os.environ.get("OPENAI_API_KEY")
    try:
        os.environ["OPENAI_API_KEY"] = "sk-test"
        oa = base[:-1] + [str(d / "out_openai")] + ["--api", "openai", "--url", url, "--model", "gpt-test"]
        rc = pipeline.main(oa)
        check(rc == 0, f"openai run exit code {rc}")
        check(Graph().parse(d / "out_openai" / "kg.ttl").isomorphic(kg), "openai run: graph differs from vLLM run")
        first = OPENAI_REQUESTS[0]
        check(not any(k in first for k in VLLM_ONLY), f"vLLM-only parameters sent: {sorted(first)}")
        check(first.get("temperature") == 0.0 and first.get("max_completion_tokens") == 4096,
              f"openai decoding {first}")
        rep = json.loads((d / "out_openai" / "report.json").read_text())
        stats = rep["llm"]["gpt-test"]
        check(stats["failed"] == 0 and stats["api"] == "openai", f"openai stats {stats}")
        check("OPENAI_API_KEY" not in json.dumps(rep) and "sk-test" not in json.dumps(rep), "key in report.json")

        # a reasoning model that refuses temperature: dropped once, run completes
        n = len(OPENAI_REQUESTS)
        orr = base[:-1] + [str(d / "out_o")] + ["--api", "openai", "--url", url, "--model", "o-reasoner",
                                                "--reasoning_effort", "low", "--max_tokens", "16000"]
        rc = pipeline.main(orr)
        rep = json.loads((d / "out_o" / "report.json").read_text())
        stats = rep["llm"]["o-reasoner"]
        later = OPENAI_REQUESTS[-1]
        check(rc == 0 and stats["failed"] == 0 and stats.get("parameters_dropped") == ["temperature"],
              f"reasoning model run {rc} {stats}")
        check("temperature" not in later and later.get("reasoning_effort") == "low" and
              later.get("max_completion_tokens") == 16000, f"reasoning payload {later}")
        check(Graph().parse(d / "out_o" / "kg.ttl").isomorphic(kg), "reasoning run: graph differs")

        # checks before any request: wrong key, unknown model, no key
        for env, model, want in (("sk-wrong", "gpt-test", "API key was refused"),
                                 ("sk-test", "gpt-nope", "not found"), (None, "gpt-test", "needs the OPENAI_API_KEY")):
            if env is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = env
            n = len(OPENAI_REQUESTS)
            try:
                pipeline.main(base[:-1] + [str(d / "out_bad_oa")] + ["--api", "openai", "--url", url, "--model", model])
                check(False, f"no error for {want}")
            except SystemExit as e:
                check(want in str(e), f"message for {want}: {e}")
            check(len(OPENAI_REQUESTS) == n, f"requests sent although: {want}")

        # a request error that retrying cannot fix fails at once, with its message in report.json
        os.environ["OPENAI_API_KEY"] = "sk-test"
        import importlib
        llm_mod = sys.modules[pipeline.LLMClient.__module__]
        orig = llm_mod.LLMClient.payload
        llm_mod.LLMClient.payload = lambda self, m: {**orig(self, m), "top_k": 1}
        try:
            n = len(OPENAI_REQUESTS)
            rc = pipeline.main(base[:-1] + [str(d / "out_fail")] + ["--api", "openai", "--url", url,
                                                                  "--model", "gpt-test", "--kb", "none"])
        finally:
            llm_mod.LLMClient.payload = orig
        rep = json.loads((d / "out_fail" / "report.json").read_text())
        stats = rep["llm"]["gpt-test"]
        check(rc == 1 and len(OPENAI_REQUESTS) - n == rep["extraction"]["windows"],
              f"fatal errors retried: {len(OPENAI_REQUESTS) - n} requests for {rep['extraction']['windows']} windows")
        check(any("Unrecognized request argument" in m for m in stats.get("errors", {})), f"error message {stats}")
    finally:
        server.shutdown()
        if old_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = old_key


def main():
    fails = []
    check = lambda ok, msg: ok or fails.append(msg)
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "docs").mkdir()
        (d / "docs" / "doc1.txt").write_text(W.TEXT)
        (d / "onto.ttl").write_text(W.ONTOLOGY)
        (d / "dict.json").write_text(json.dumps(W.DICTIONARY))
        info = d / "server_info_1.json"
        info.write_text(json.dumps({"job_id": "1", "node": "127.0.0.1", "port": server.server_port,
                                    "model": "fake/GO-KGC", "served_model_name": "fake/GO-KGC"}))
        args = ["run", str(d / "docs"), "--ontology", str(d / "onto.ttl"), "--server_info", str(info),
                "--kb", "dictionary", "--dictionary", str(d / "dict.json"),
                "--base", "http://example.org/test/", "--out_dir", str(d / "out")]
        rc = pipeline.main(args)
        n_first = len(REQUESTS)
        kg, prov = Graph().parse(d / "out" / "kg.ttl"), Graph().parse(d / "out" / "prov.ttl")
        report = json.loads((d / "out" / "report.json").read_text())
        linking = [json.loads(l) for l in open(d / "out" / "linking_predictions.jsonl")]
        windows = [json.loads(l) for l in open(d / "out" / "extraction_predictions.jsonl")]
        merged = [json.loads(l) for l in open(d / "out" / "triplets.jsonl")]
        check(not (d / "out" / "extractions.jsonl").exists() and not (d / "out" / "linking.jsonl").exists(),
              "old output names still written")

        # the requests are made as in async_client_inference.py
        first = REQUESTS[0]
        check({k: first.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "max_tokens")} ==
              {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "max_tokens": 4096},
              f"decoding {first}")
        check(first.get("chat_template_kwargs") == {"enable_thinking": False}, "thinking not off")
        check(first.get("model") == "fake/GO-KGC", "model name from the server info file")

        WD, DBO = "http://www.wikidata.org/entity/", "http://dbpedia.org/ontology/"
        check((URIRef(WD + "Q31"), URIRef(DBO + "foundingYear"), Literal("1830", datatype=XSD.gYear)) in kg,
              "pronoun-linked literal triple")
        check((URIRef(WD + "Q31"), URIRef(DBO + "leader"), URIRef(WD + "Q155004")) in kg, "leader triple")
        check(report["writer"].get("triples") == 5, f"writer {report['writer']}")
        check(report["extraction"]["windows"] == 3 and report["extraction"]["triplets"] == 6,
              f"extraction {report['extraction']}")
        check(report["linking"].get("exact", 0) == 5 and report["linking"]["mentions"] == 7 and
              report["linking"].get("nil") == 1 and report["linking"].get("unparseable") == 1,
              f"linking {report['linking']}")
        check(all(r["link"]["status"] for r in linking) and len(linking) == 7, "linking_predictions.jsonl")
        # the raw model answers are kept as written
        check(len(windows) == 3 and all(w["status"] == "ok" and w["model"] == "fake/GO-KGC" for w in windows),
              f"extraction_predictions rows {[(w['window'], w['status']) for w in windows]}")
        w0 = windows[0]
        key = next(k for k in W.MODEL if w0["text"].startswith(k))
        check(w0["prediction"] == json.dumps({"anchors": [], "triplets": W.MODEL[key]}, indent=2) and
              w0["finish_reason"] == "stop" and w0["triplets_predicted"] == len(W.MODEL[key]),
              "extraction prediction differs from the model's answer")
        check(W.TEXT[w0["start"]:w0["end"]] == w0["text"], "window offsets")
        fr = next(r for r in linking if r["mention"] == "France")
        check(fr["prediction"] == "Maybe 40 or 30" and fr["link"]["status"] == "unparseable",
              f"linking prediction kept as written: {fr['prediction']!r}")
        check(len(merged) == 1 and merged[0]["doc_id"] == "doc1" and len(merged[0]["triplets"]) == 6,
              "triplets.jsonl")
        it = next(r for r in linking if r["anchor_text"] == "It")
        check(it["mention"] == "Belgium" and it["link"]["qid"] == "Q31", f"pronoun link {it['link']}")
        check(rc == 0, f"exit code {rc}")

        # rerun: everything from the cache
        rc2 = pipeline.main(args)
        check(len(REQUESTS) == n_first and rc2 == 0, f"rerun sent {len(REQUESTS) - n_first} requests")
        check(Graph().parse(d / "out" / "kg.ttl").isomorphic(kg), "rerun gives the same graph")

        # --kb wikipedia: the live API, mocked; the run keeps its own cache
        import test_candidates as TC
        from unittest import mock
        cand_mod = sys.modules[pipeline.WikipediaSource.__module__]
        ok_get = mock.Mock(return_value=mock.Mock(raise_for_status=lambda: None))
        n_before = len(REQUESTS)
        with mock.patch.object(cand_mod, "_http_get", TC.fake_http), \
                mock.patch.object(cand_mod.time, "sleep", lambda s: None), \
                mock.patch("requests.get", ok_get):
            wp_args = [x for x in args if x not in ("dictionary", str(d / "dict.json"), "--dictionary")]
            wp_args = [("wikipedia" if x == "--kb" else x) for x in wp_args]
            wp_args = wp_args[:wp_args.index("wikipedia")] + ["--kb", "wikipedia"] + \
                wp_args[wp_args.index("wikipedia") + 1:]
            wp_args = wp_args[:-1] + [str(d / "out_wp")]
            rc_wp = pipeline.main(wp_args)
        kg_wp = Graph().parse(d / "out_wp" / "kg.ttl")
        check(rc_wp == 0 and (URIRef(WD + "Q31"), URIRef(DBO + "leader"), URIRef(WD + "Q155004")) in kg_wp,
              "--kb wikipedia: Belgium and Philippe linked from the (mocked) API")
        check((d / "out_wp" / "wikipedia_cache" / "search_cache.json").is_file() and
              (d / "out_wp" / "wikipedia_cache" / "descriptions.json").is_file(), "run's Wikipedia cache")
        check(ok_get.called, "Wikipedia reachability not checked")

        # Wikipedia unreachable: stop before any model request
        n_before = len(REQUESTS)
        with mock.patch("requests.get", side_effect=ConnectionError("no route")):
            try:
                pipeline.main(wp_args[:-1] + [str(d / "out_wp2")])
                check(False, "unreachable Wikipedia did not stop the run")
            except SystemExit as e:
                check("cannot reach the Wikipedia API" in str(e) and "--kb dictionary" in str(e),
                      f"message: {e}")
        check(len(REQUESTS) == n_before, "requests sent although Wikipedia was unreachable")

        # --kb dictionary without a usable file
        for extra, want in ((["--dictionary", str(d / "missing.json")], "dictionary not found"), ([], "needs --dictionary")):
            bad = [x for x in args if x not in (str(d / "dict.json"), "--dictionary")] + extra
            try:
                pipeline.main(bad[:-1] + [str(d / "out_bad")] if not extra else
                              bad[:bad.index("--out_dir") + 1] + [str(d / "out_bad")] + bad[bad.index("--out_dir") + 2:])
                check(False, f"no error for {extra}")
            except SystemExit as e:
                check(want in str(e), f"message for {extra}: {e}")

        # no linking
        pipeline.main(args[:-2] + ["--out_dir", str(d / "out_none"), "--kb", "none"])
        kg0 = Graph().parse(d / "out_none" / "kg.ttl")
        check(not any(str(s).startswith(WD) for s in kg0.subjects()), "--kb none must not link")
        check((URIRef("http://example.org/test/entity/Belgium"), URIRef(DBO + "leader"),
               URIRef("http://example.org/test/entity/Philippe_of_Belgium")) in kg0, "minted IRIs")
        openai_checks(d, args, kg, check)
    server.shutdown()
    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "FAIL")
    return not fails


if __name__ == "__main__":
    sys.exit(0 if main() else 1)