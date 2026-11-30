"""GO-KGC: build a knowledge graph from documents, an ontology and a knowledge base.

    go-kgc run data/go-kgc/documents/dev/docs/1_Airport \\
        --ontology data/go-kgc/documents/dev/ontologies/1_Airport \\
        --server_info server_registry/server_info_<JOB_ID>.json \\
        --kb dictionary --dictionary data/go-kgc/kb/entities.json \\
        --out_dir out/

Steps, per document: split into sentence windows (chunking.Chunker) -> one extraction
prompt per window (prompts.extraction_messages, the training prompt) -> the model's
anchors found in the text and the windows' triplets merged (chunking) -> one linking
prompt per entity mention, with candidates from the chosen knowledge base
(candidates.linking_prompts) -> the linker's answers -> kg.ttl and prov.ttl
(kg_writer.KGWriter).

Inputs: .txt and .md files, or folders of them; the document ID is the file name
without its extension.

Knowledge bases (--kb, required):
    dictionary   BM25 over a candidate dictionary (--dictionary), e.g. the dataset's
                 data/go-kgc/kb/entities.json; offline
    wikipedia    the live Wikipedia API, the same requests as for the linking training
                 data; online, cached in <out_dir>/wikipedia_cache/
    wikidata     Wikidata's name search (labels and aliases); online, cached there too
    wikipedia+wikidata   Wikipedia's candidates, then Wikidata items not among them
    none         no linking: every entity gets a minted IRI

Models: --server_info (from serve_vllm.sh) or --url + --model. The joint GO-KGC model
does extraction and linking; --linking_server_info / --linking_url + --linking_model
give a separate linker. --api ollama --model <name> uses a local Ollama model instead
(go_kgc/ollama_client.py; the user-facing wrapper is kg_app.py).

Outputs in --out_dir: kg.ttl, prov.ttl; extraction_predictions.jsonl (per window: the
model's raw answer in "prediction"); triplets.jsonl (per document: the triplets merged
from those predictions, with spans); linking_predictions.jsonl (per entity mention: the
candidates, the model's raw answer in "prediction", and the link read from it);
report.json (settings, counts, every issue); llm_cache.jsonl (rerunning the same command
sends only what is missing).
"""
import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path

from .candidates import CandidateGenerator, CombinedSource, DictionarySource, WikidataSource, WikipediaSource, linking_prompts
from .chunking import Chunker, ground_triplets, merge_triplets
from .kg_writer import KGWriter, resolve_link
from .llm import OPENAI_URL, LLMClient, check_openai, read_server_info
from .ollama_client import DEFAULT_URL as OLLAMA_URL, OllamaClient
from .ontology import load_ontology
from .prompts import extraction_messages
from .schema_verbalizer import verbalize_schema

TEXT_SUFFIXES = {".txt", ".md"}


# ---------------------------------------------------------------- helpers

def read_documents(paths):
    """[(doc_id, text)] from files and folders (sorted), IDs made unique."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in TEXT_SUFFIXES)
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    docs, seen = [], {}
    for f in files:
        doc_id = f.stem
        seen[doc_id] = seen.get(doc_id, 0) + 1
        if seen[doc_id] > 1:
            doc_id = f"{doc_id}_{seen[doc_id]}"
        docs.append((doc_id, f.read_text(encoding="utf-8")))
    return docs


def parse_extraction(text):
    """Model output -> {"anchors", "triplets"} or None. Strips code fences and an empty
    think block, as merge_window_predictions.parse_prediction."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"<think>\s*</think>", "", text).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    for cand in (t, t[t.find("{"):t.rfind("}") + 1] if "{" in t else ""):
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, ValueError):
            continue
    return None


PLACEHOLDER_AGENT = "GO-KGC/1.0 (contact: your_email@example.com)"


def make_source(a, out):
    """dictionary: BM25 over --dictionary, offline. wikipedia: the live Wikipedia API, the
    same requests as generate_wikipedia_candidates.py and generate_wp_cand_descriptions.py
    (50 search results, descriptions of every candidate). wikidata: Wikidata's name search
    (labels and aliases; label and Wikidata description as the candidate's description).
    wikipedia+wikidata: Wikipedia's candidates, then Wikidata items that are not among
    them (entities without an English article). Caches in this run's out_dir only."""
    if a.kb == "dictionary":
        return DictionarySource(a.dictionary)
    cache = out / "wikipedia_cache"
    wp = lambda: WikipediaSource(str(cache / "search_cache.json"), str(cache / "descriptions.json"),
                                 user_agent=a.user_agent)
    wd = lambda: WikidataSource(str(cache / "wikidata_search.json"), user_agent=a.user_agent)
    if a.kb == "wikipedia":
        return wp()
    if a.kb == "wikidata":
        return wd()
    if a.kb == "wikipedia+wikidata":
        return CombinedSource([wp(), wd()])
    return None


ONLINE_APIS = {"wikipedia": "https://en.wikipedia.org/w/api.php", "wikidata": "https://www.wikidata.org/w/api.php"}


def unreachable_apis(kb, user_agent, timeout=20):
    """{name: error} of the APIs that --kb needs and this machine cannot reach."""
    import requests
    bad = {}
    for name, url in ONLINE_APIS.items():
        if name not in kb.split("+"):
            continue
        try:
            r = requests.get(url, params={"action": "query", "meta": "siteinfo", "format": "json"},
                             headers={"User-Agent": user_agent}, timeout=timeout)
            r.raise_for_status()
        except Exception as e:
            bad[name] = f"{e.__class__.__name__}: {e}"
    return bad


def check_knowledge_base(a):
    """Stop before any model request if the chosen knowledge base can't be used."""
    if a.kb == "dictionary":
        if not a.dictionary:
            raise SystemExit("--kb dictionary needs --dictionary FILE (e.g. data/go-kgc/kb/entities.json)")
        if not Path(a.dictionary).is_file():
            raise SystemExit(f"dictionary not found: {a.dictionary}")
    elif a.kb != "none":
        bad = unreachable_apis(a.kb, a.user_agent)
        if bad:
            raise SystemExit("cannot reach " + "; ".join(f"the {n.title()} API ({e})" for n, e in bad.items())
                             + " from this machine.\nRun where it is reachable, or use --kb dictionary "
                               "--dictionary data/go-kgc/kb/entities.json (offline).")
        if a.user_agent == PLACEHOLDER_AGENT:
            log("WARNING: set --user_agent with a real contact; Wikipedia and Wikidata ask for one")
        if a.kb != "wikipedia":
            log("note: the linker was trained on Wikipedia candidates (title, short description, intro); "
                "Wikidata candidates have only a label and a short description")


def make_llm(server_info, url, model, api, a, cache):
    """A client for one model, or None if none is given. With api "openai" the URL defaults
    to the OpenAI API and the key comes from the OPENAI_API_KEY environment variable (never
    from an option, so it does not end up in report.json or the shell history). With api
    "ollama" the model is a local Ollama model (--ollama_url), checked before the run."""
    if api == "ollama":
        if not model:
            return None
        return OllamaClient(a.ollama_url, model, cache=os.path.join(os.path.dirname(cache), "ollama_cache.jsonl"),
                            concurrency=a.concurrency, max_tokens=a.max_tokens, num_ctx=a.num_ctx,
                            prompt_format=a.ollama_prompt_format, timeout=a.request_timeout,
                            pull=not a.no_pull)
    if server_info:
        url, model = read_server_info(server_info)
    if not model or (api == "vllm" and not url):
        return None
    key = os.environ.get("OPENAI_API_KEY") if (api == "openai" or a.api_key_env) else None
    if api == "openai":
        if not key:
            raise SystemExit("--api openai needs the OPENAI_API_KEY environment variable: export it in the "
                             "shell (e.g. export OPENAI_API_KEY=$(cat ~/.openai_key)), never in a script")
        problem = check_openai(url or OPENAI_URL, model, key)
        if problem:
            raise SystemExit(f"OpenAI API check failed: {problem}")
    return LLMClient(url, model, cache=cache, concurrency=a.concurrency, max_tokens=a.max_tokens,
                     api_key=key, api=api, reasoning_effort=a.reasoning_effort if api == "openai" else None)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- run

def run(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    report = {"settings": {k: v for k, v in vars(a).items() if k != "func"}, "started": started.isoformat()}

    # ontology and schema
    onto = load_ontology(a.ontology)
    if a.classes or a.relations:
        split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
        onto = onto.subset(split(a.classes), split(a.relations))
    schema_block = verbalize_schema(onto.schema, style=a.schema_style)
    log(f"ontology: {onto.summary()}; schema block ~{len(schema_block) // 4:,} tokens")
    if len(schema_block) // 4 > a.schema_token_warning:
        log(f"WARNING: the schema is much larger than in training (prompts up to ~2,500 tokens); "
            f"consider --classes/--relations to cut it down")
    check_knowledge_base(a)
    report["ontology"] = {"summary": onto.summary(), "warnings": onto.warnings,
                          "schema_tokens_estimate": len(schema_block) // 4}

    # models
    cache = str(out / "llm_cache.jsonl")
    extractor = make_llm(a.server_info, a.url, a.model, a.api, a, cache)
    if extractor is None:
        raise SystemExit("give --server_info, or --url and --model (or --api openai --model), for the extraction model")
    linker = make_llm(a.linking_server_info, a.linking_url, a.linking_model, a.linking_api or a.api, a, cache) \
        or extractor
    log(f"extraction model: {extractor.model} at {extractor.url}")
    if a.kb != "none":
        log(f"linking model:    {linker.model} at {linker.url}; knowledge base: {a.kb}")

    # 1. windows and extraction
    docs = read_documents(a.inputs)
    chunker = Chunker(a.window, a.stride)
    jobs = []                                  # (doc index, chunk, messages)
    for di, (doc_id, text) in enumerate(docs):
        for c in chunker.chunks(text):
            jobs.append((di, c, extraction_messages(c.text, onto.schema, a.schema_style,
                                                    schema_block=schema_block)))
    log(f"{len(docs)} documents, {len(jobs)} windows (window={a.window}, stride={a.stride})")
    answers = extractor.chat_many([m for _, _, m in jobs],
                                  progress=lambda d, n, s: log(f"  extraction {d}/{n} {s}"))

    counts = {"windows": len(jobs), "failed_requests": 0, "unparseable": 0, "truncated": 0,
              "anchors_not_found": 0}
    per_doc = {di: [] for di in range(len(docs))}
    grounding_issues = []
    with open(out / "extraction_predictions.jsonl", "w", encoding="utf-8") as fp:
        for (di, c, _), ans in zip(jobs, answers):
            doc_id = docs[di][0]
            row = {"doc_id": doc_id, "window": f"{doc_id}@{c.start}-{c.end}", "start": c.start, "end": c.end,
                   "text": c.text, "model": extractor.model, "prediction": None, "finish_reason": None,
                   "status": "failed_request", "triplets_predicted": 0, "anchors_not_found": []}
            if ans is None:
                counts["failed_requests"] += 1
            else:
                text, finish = ans
                row.update(prediction=text, finish_reason=finish)
                counts["truncated"] += finish == "length"
                obj = parse_extraction(text)
                if obj is None:
                    counts["unparseable"] += 1
                    row["status"] = "unparseable"
                else:
                    triplets = [t for t in obj.get("triplets") or [] if isinstance(t, dict)]
                    grounded, issues = ground_triplets(c, triplets)
                    counts["anchors_not_found"] += len(issues)
                    grounding_issues += [f"{doc_id}: {i}" for i in issues]
                    per_doc[di].append((c, grounded))
                    row.update(status="ok", triplets_predicted=len(triplets), anchors_not_found=issues)
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    merged = {}
    with open(out / "triplets.jsonl", "w", encoding="utf-8") as f:
        for di, (doc_id, text) in enumerate(docs):
            triplets, issues = merge_triplets(per_doc[di])
            grounding_issues += [f"{doc_id}: {i}" for i in issues]
            merged[di] = triplets
            f.write(json.dumps({"doc_id": doc_id, "triplets": triplets}, ensure_ascii=False) + "\n")
    counts["triplets"] = sum(len(t) for t in merged.values())
    log(f"extracted {counts['triplets']} triplets; {counts}")

    # 2. linking
    links = {di: {} for di in range(len(docs))}
    if a.kb != "none":
        gen = CandidateGenerator(make_source(a, out), top_k=a.top_k)
        report["candidate_source"] = {"kb": a.kb, **getattr(gen.source, "settings", {})}
        rows = []
        for di, (doc_id, text) in enumerate(docs):
            for r in linking_prompts(doc_id, text, merged[di], gen, shuffle=not a.no_shuffle, seed=a.seed):
                rows.append((di, r))
        gen.save()
        log(f"{len(rows)} entity mentions to link; candidate source: {getattr(gen.source, 'stats', {})}")
        to_ask = [(i, r) for i, (_, r) in enumerate(rows) if r["candidates"]]
        answers = linker.chat_many([r["messages"] for _, r in to_ask],
                                   progress=lambda d, n, s: log(f"  linking {d}/{n} {s}"))
        answer_of = {i: ans for (i, _), ans in zip(to_ask, answers)}
        lcount = {"mentions": len(rows), "no_candidates": 0, "failed_requests": 0}   # counted per status below
        with open(out / "linking_predictions.jsonl", "w", encoding="utf-8") as f:
            for i, (di, r) in enumerate(rows):
                ans = answer_of.get(i)
                if i in answer_of and ans is None:
                    lcount["failed_requests"] += 1
                text, finish = ans if ans else (None, None)
                link = resolve_link(r, text) if r["candidates"] else \
                    {"status": "no_candidates", "id": None}
                if i in answer_of and ans is None:
                    link["status"] = "failed_request"
                lcount[link["status"]] = lcount.get(link["status"], 0) + 1
                links[di][json.dumps(r["span"])] = link
                head = {"doc_id": r["index"], "mention_id": r["mention_id"], "span": r["span"],
                        "anchor_text": r["anchor_text"], "mention": r["mention"], "entity_type": r["entity_type"],
                        "model": linker.model if r["candidates"] else None,
                        "prediction": text, "finish_reason": finish, "link": link}
                rest = {k: v for k, v in r.items() if k not in head and k not in ("messages", "index")}
                f.write(json.dumps({**head, **rest}, ensure_ascii=False) + "\n")
        report["linking"] = lcount
        log(f"linking: {lcount}")

    # 3. RDF
    writer = KGWriter(onto, base=a.base, link_target=a.link_target, same_as=not a.no_same_as,
                      strict=a.strict, extraction_model=extractor.model,
                      linking_model=linker.model if a.kb != "none" else None)
    for di, (doc_id, text) in enumerate(docs):
        writer.add_document(doc_id, text, merged[di], links[di])
    wrote = writer.serialize(str(out / "kg.ttl"), str(out / "prov.ttl"))
    log(f"kg.ttl: {len(writer.kg)} RDF triples, prov.ttl: {len(writer.prov)}; {wrote}")

    llm_stats = {extractor.model: extractor.summary()} if linker is extractor else \
        {"extraction": extractor.summary(), "linking": linker.summary()}
    for client in {id(extractor): extractor, id(linker): linker}.values():
        for msg, n in sorted(client.errors.items(), key=lambda kv: -kv[1])[:3]:
            log(f"WARNING: {n} failed request(s) to {client.model}: {msg}")
        if client.dropped:
            log(f"note: {client.model} rejected {', '.join(sorted(client.dropped))}; sent without it")
    report.update(extraction=counts, writer=wrote, llm=llm_stats,
                  issues={"grounding": grounding_issues, "writer": writer.issues},
                  finished=datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat())
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"-> {out}/kg.ttl, prov.ttl, extraction_predictions.jsonl, triplets.jsonl, "
        f"{'linking_predictions.jsonl, ' if a.kb != 'none' else ''}report.json")
    return 1 if counts["failed_requests"] or report.get("linking", {}).get("failed_requests") else 0


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps the line breaks of descriptions and examples; wider option column."""
    def __init__(self, prog):
        super().__init__(prog, max_help_position=34, width=100)


RUN_DESCRIPTION = """\
Build a knowledge graph from text documents.

Each document is split into overlapping sentence windows. The model extracts typed
triplets from each window, grounded in anchors (the exact words in the text); the
anchors are located in the document and the triplets of all windows are merged. Every
entity anchor is then linked to a knowledge base: candidates are retrieved for the
entity's resolved name and the same model chooses one, or "None of the candidates".
The result is written as RDF: the graph (kg.ttl) and how each triple was found
(prov.ttl).

One vLLM server (serve_vllm.sh) with the joint GO-KGC model does both extraction and
linking."""

RUN_EPILOG = """\
outputs (in --out_dir):
  kg.ttl                        the knowledge graph: entities, types, labels, triples
  prov.ttl                      provenance: anchors as NIF phrases, triples as statements, the run
  extraction_predictions.jsonl  per window: the text and the model's raw answer ("prediction")
  triplets.jsonl                per document: the triplets merged from those predictions, with spans
  linking_predictions.jsonl     per entity mention: candidates, the model's raw answer
                                ("prediction"), and the link read from it
  report.json                   settings, counts and every issue (unknown relations, failed answers)
  llm_cache.jsonl               model answers; rerunning the same command sends only what is missing
  wikipedia_cache/              with --kb wikipedia / wikidata: this run's searches and descriptions

examples:
  # offline: BM25 over the dataset's knowledge base
  go-kgc run data/go-kgc/documents/dev/docs/1_Airport --ontology data/go-kgc/documents/dev/ontologies/1_Airport \\
      --server_info server_registry/server_info_123456.json \\
      --kb dictionary \\
      --dictionary data/go-kgc/kb/entities.json \\
      --out_dir kg_out/dev/1_Airport

  # online: the Wikipedia API, as for the linking training data
  go-kgc run data/go-kgc/documents/dev/docs/1_Airport --ontology data/go-kgc/documents/dev/ontologies/1_Airport \\
      --server_info info.json --kb wikipedia --user_agent "GO-KGC/1.0 (you@uni.nl)" \\
      --out_dir kg_out/dev/1_Airport

  # extraction only, no linking
  go-kgc run docs/ --ontology onto.ttl --server_info info.json --kb none --out_dir kg_out
"""


def build_parser():
    ap = argparse.ArgumentParser(
        prog="go-kgc", formatter_class=_HelpFormatter,
        description="GO-KGC: grounded, ontology-based knowledge graph construction from text.",
        epilog="Run `go-kgc run --help` for all options of the run command.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    r = sub.add_parser("run", formatter_class=_HelpFormatter, description=RUN_DESCRIPTION,
                       epilog=RUN_EPILOG, help="build a knowledge graph from documents")

    r.add_argument("--config", metavar="FILE",
                   help="YAML or JSON file of run options (configs/pipeline/*.yaml): keys are the "
                        "option names without '--' (e.g. kb: dictionary, top_k: 10). Options given "
                        "on the command line override the file. Inputs and --out_dir stay on the "
                        "command line.")

    i = r.add_argument_group("input and ontology")
    i.add_argument("inputs", nargs="+", metavar="INPUT",
                   help="text documents: .txt or .md files, or folders searched for them "
                        "(recursively). A document's ID is its file name without the extension.")
    i.add_argument("--ontology", nargs="+", required=True, metavar="PATH",
                   help="ontology files (Turtle, RDF/XML, N-Triples, ...), or a folder of them, such "
                        "as data/go-kgc/documents/dev/ontologies/1_Airport. All files given are merged, so a folder "
                        "should hold one ontology and its constraints file; local owl:imports are "
                        "followed. (required)")
    i.add_argument("--classes", metavar="A,B,...",
                   help="keep only these classes (comma-separated) and their ancestors, to fit a "
                        "large ontology into the prompt. Default: all classes.")
    i.add_argument("--relations", metavar="r1,r2,...",
                   help="keep only these relations (comma-separated), with the classes of their "
                        "domains and ranges. Default: all relations.")
    i.add_argument("--schema_style", default="grouped", choices=["grouped", "compact", "full"],
                   help="how the ontology is written into the prompt. Must be the style the model "
                        "was trained with: grouped for the final GO-KGC models. (default: %(default)s)")
    i.add_argument("--schema_token_warning", type=int, default=4000, metavar="N",
                   help="warn when the ontology part of the prompt exceeds about N tokens; training "
                        "prompts were at most ~2,500 tokens in all. (default: %(default)s)")

    m = r.add_argument_group("model server",
                             "Give --server_info, or --url and --model, or --api openai and --model.\n"
                             "The same model does extraction and linking unless a separate linker is given.")
    m.add_argument("--server_info", metavar="FILE",
                   help="server_info_<JOB_ID>.json written by serve_vllm.sh: the node, port and model "
                        "name of the server")
    m.add_argument("--url", metavar="URL",
                   help="chat completions URL of an OpenAI-compatible server, instead of --server_info, "
                        "e.g. http://gcn12:8000/v1/chat/completions")
    m.add_argument("--model", metavar="NAME",
                   help="model name the server expects, with --url or --api openai (e.g. gpt-4.1)")
    m.add_argument("--linking_server_info", metavar="FILE",
                   help="optional: a different server for linking (e.g. a baseline). "
                        "Default: the extraction model.")
    m.add_argument("--linking_url", metavar="URL", help="optional: URL of a different linking server")
    m.add_argument("--linking_model", metavar="NAME", help="model name for --linking_url or --linking_api openai")
    m.add_argument("--api", choices=("vllm", "openai", "ollama"), default="vllm",
                   help="vllm: a server from serve_vllm.sh, requests exactly as in training "
                        "evaluation. openai: the OpenAI API (or --url of another server with the "
                        "same API); only the parameters it accepts, the key from the OPENAI_API_KEY "
                        "environment variable, and a check of key and model before the run. "
                        "ollama: a local Ollama model (--model, --ollama_url), greedy and thinking "
                        "off as with vllm. (default: %(default)s)")
    m.add_argument("--ollama_url", default=OLLAMA_URL, metavar="URL",
                   help="Ollama server, with --api ollama (default: $OLLAMA_HOST or %(default)s)")
    m.add_argument("--num_ctx", type=int, default=10240, metavar="N",
                   help="context window Ollama gives the model, sent with every request; Ollama's "
                        "own default is too small for the prompts (default: %(default)s, as vLLM's "
                        "--max-model-len)")
    m.add_argument("--ollama_prompt_format", choices=("qwen3", "template"), default="qwen3",
                   help="qwen3: the prompt is written in Qwen3's chat format with thinking off and "
                        "sent raw, exactly as vLLM fed the model. template: Ollama formats it with "
                        "the Modelfile's TEMPLATE (for other model families). (default: %(default)s)")
    m.add_argument("--no_pull", action="store_true",
                   help="with --api ollama: stop if the model is not in Ollama, instead of pulling it "
                        "(e.g. hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0 from Hugging Face)")
    m.add_argument("--request_timeout", type=int, default=900, metavar="S",
                   help="seconds to wait for one Ollama answer (default: %(default)s)")
    m.add_argument("--linking_api", choices=("vllm", "openai", "ollama"),
                   help="the --api of the linking model, if it differs (default: as --api)")
    m.add_argument("--reasoning_effort", choices=("minimal", "low", "medium", "high"),
                   help="with --api openai, for reasoning models; their reasoning counts against "
                        "--max_tokens, so raise that too (e.g. 16000)")
    m.add_argument("--api_key_env", action="store_true",
                   help="send the OPENAI_API_KEY environment variable as bearer token (for API servers; "
                        "not needed for vLLM)")
    m.add_argument("--concurrency", type=int, default=None, metavar="N",
                   help="requests sent at the same time (default: 24; 4 with --api ollama, which "
                        "answers OLLAMA_NUM_PARALLEL requests at a time and queues the rest)")
    m.add_argument("--max_tokens", type=int, default=4096, metavar="N",
                   help="output limit per answer; an answer cut off here counts as truncated "
                        "(default: %(default)s)")

    c = r.add_argument_group("chunking",
                             "Sentences come from NLTK's Punkt, with repairs for names it would\n"
                             "split (\"Albert B. White\", \"1. FC Köln\").")
    c.add_argument("--window", type=int, default=2, metavar="N",
                   help="sentences per window; the model was trained on texts of mostly 1-2 "
                        "sentences (default: %(default)s)")
    c.add_argument("--stride", type=int, default=1, metavar="N",
                   help="sentences the window moves each step; with --window 2 --stride 1 every "
                        "sentence is seen twice, once with the sentence before it, which helps "
                        "resolve pronouns (default: %(default)s)")

    k = r.add_argument_group("linking", "Only anchors of type \"entity\" are linked; literals never are.")
    k.add_argument("--kb", required=True, choices=["dictionary", "wikipedia", "wikidata", "wikipedia+wikidata", "none"],
                   help="where candidates come from. dictionary: BM25 over --dictionary, no network "
                        "needed. wikipedia: the live Wikipedia API, searched and described exactly as "
                        "for the linking training data; needs network, checked before the run starts. "
                        "wikidata: Wikidata's name search (labels and aliases). wikipedia+wikidata: "
                        "Wikipedia's candidates, then Wikidata items without an English article. "
                        "none: no linking, every entity gets a minted IRI. (required)")
    k.add_argument("--dictionary", metavar="FILE",
                   help="candidate dictionary for --kb dictionary, e.g. "
                        "data/go-kgc/kb/entities.json "
                        "({id: {title, short_description, long_description, sameAs, is_disambiguation}}; "
                        "the earlier keys work too), or JSONL with an id and the same keys per line")
    k.add_argument("--user_agent", default=PLACEHOLDER_AGENT, metavar="TEXT",
                   help="User-Agent for --kb wikipedia; Wikipedia asks for a contact address "
                        "(default: %(default)s)")
    k.add_argument("--top_k", type=int, default=10, metavar="N",
                   help="candidates shown per mention, after removing disambiguation pages; the linker "
                        "was trained with 10 (default: %(default)s)")
    k.add_argument("--no_shuffle", action="store_true",
                   help="show candidates in search order. By default they are shuffled as in training, "
                        "so the model decides from the descriptions, not the position.")
    k.add_argument("--seed", type=int, default=13, metavar="N",
                   help="seed of the candidate shuffle, per mention as in training (default: %(default)s)")

    o = r.add_argument_group("output")
    o.add_argument("--out_dir", required=True, metavar="DIR",
                   help="folder for kg.ttl, prov.ttl and the other outputs (required)")
    o.add_argument("--base", default="http://example.org/gokgc/", metavar="IRI",
                   help="namespace for IRIs the pipeline mints: unlinked entities, documents, "
                        "statements (default: %(default)s)")
    o.add_argument("--link_target", default="wikidata", choices=["wikidata", "dbpedia", "wikipedia"],
                   help="which IRI a linked entity gets: wd:Q31, dbr:Belgium or "
                        "https://en.wikipedia.org/wiki/Belgium (default: %(default)s)")
    o.add_argument("--no_same_as", action="store_true",
                   help="don't add owl:sameAs from a linked entity to its other knowledge-base IRIs")
    o.add_argument("--strict", action="store_true",
                   help="drop triples whose types fall outside the relation's domain or range. By "
                        "default they are kept and listed in report.json.")
    r.set_defaults(func=run)
    return ap


CONFIG_NOT_ALLOWED = {"inputs", "out_dir", "config", "help", "func", "command"}


def load_config(path):
    """A YAML (.yaml/.yml) or JSON file -> {option: value}."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError:
            raise SystemExit(f"{path}: reading YAML needs PyYAML (pip install pyyaml), or use a .json config")
        cfg = yaml.safe_load(text) or {}
    else:
        cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise SystemExit(f"{path}: a config is a mapping of option names to values")
    return cfg


def apply_config(parser, argv):
    """With `run --config FILE`, the file's values become the run options' defaults (so the
    command line still overrides them), after checking names, choices and flags."""
    if not argv or argv[0] != "run":
        return
    path = next((argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--config"), None) or \
        next((x.split("=", 1)[1] for x in argv if x.startswith("--config=")), None)
    if not path:
        return
    if not Path(path).is_file():
        parser.error(f"--config: {path} not found")
    cfg = load_config(path)
    run = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices["run"]
    actions = {a.dest: a for a in run._actions}
    allowed = sorted(set(actions) - CONFIG_NOT_ALLOWED)
    for key, value in cfg.items():
        act = actions.get(key)
        if act is None or key in CONFIG_NOT_ALLOWED:
            parser.error(f"--config {path}: unknown or not allowed option {key!r}; allowed: {', '.join(allowed)}")
        if isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction)) and not isinstance(value, bool):
            parser.error(f"--config {path}: {key} is a flag, give true or false (got {value!r})")
        if act.nargs in ("+", "*") and not isinstance(value, list):
            value = cfg[key] = [value]
        if act.type is not None and not isinstance(value, (bool, list)) and value is not None:
            value = cfg[key] = act.type(value)
        for v in value if isinstance(value, list) else [value]:
            if act.choices is not None and v not in act.choices:
                parser.error(f"--config {path}: {key} must be one of {', '.join(map(str, act.choices))} (got {v!r})")
        act.required = False                       # given by the file
    run.set_defaults(**cfg)


def main(argv=None):
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    apply_config(parser, argv)
    a = parser.parse_args(argv)
    if a.command == "run" and not (a.server_info or (a.url and a.model) or (a.api in ("openai", "ollama") and a.model)):
        build_parser().error("give --server_info, or --url and --model, or --api openai|ollama and --model")
    if a.command == "run" and a.concurrency is None:
        a.concurrency = 4 if a.api == "ollama" else 24
    if a.command == "run" and a.linking_api in ("openai", "ollama") and not a.linking_model:
        build_parser().error(f"--linking_api {a.linking_api} needs --linking_model")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())