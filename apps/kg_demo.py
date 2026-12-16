"""GO-KGC demo: chat with the fine-tuned model, and build a knowledge graph from your own
documents and ontology, in one browser page. The model runs locally in Ollama.

    python kg_demo.py                    # then open http://localhost:7860
    python kg_demo.py --quant Q4_K_M --port 8080
    python kg_demo.py --size 14B          # a larger GO-KGC model (needs more memory)

Two things in one page:

  Chat            free conversation with the GO-KGC model in non-thinking mode (Qwen3's
                  chat format with the empty think block, sent raw, as for extraction).
                  The model was fine-tuned only for extraction and linking, so general
                  chat is the base Qwen3's ability; if it reasons anyway, the reasoning
                  is shown collapsed above the answer.
  Build a KG      documents + ontology (+ optional dictionary) -> the GO-KGC pipeline,
                  exactly as kg_app.py runs it: the training prompts, sentence windows,
                  grounding, linking, RDF. The result appears in the chat, with downloads.
                  The chat then sees the run (run_material): the facts with the sentences
                  they were extracted from, the entities with their IRIs and links, the
                  documents and kg.ttl, as far as they fit its context. "Answer from the
                  knowledge graph" (experimental) makes it answer only from that material;
                  cited facts are shown with their sentences (from prov.ttl).
  Provenance      how each triple was extracted, read from the run's prov.ttl (and kg.ttl):
                  the text with every anchor highlighted, the triples, and per triple a
                  card: the exact words, how they became graph values, the types and the
                  ontology check, the linking, the model's window (also in prov.ttl, as
                  gokgc:window) and raw answer (from the pipeline's JSONL records), and the
                  triple's RDF. Filled after a build; or open an earlier run's files.

Extraction always goes through the pipeline, never through the chat: the model only
extracts reliably with its exact training prompt.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

from rdflib import URIRef

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]   # sibling apps, and go_kgc/ without pip install
from go_kgc.ollama_client import QWEN3_STOP, base_url, check_ollama, qwen3_prompt  # noqa: E402
from kg_app import DEFAULT_QUANT, QUANTS, SIZES, VERSIONS, model_name  # noqa: E402
from provenance_view import ProvRun  # noqa: E402

CHAT_SYSTEM = ("You are a knowledge graph construction assistant, expert in ontology-based information extraction, "
               "entity and relation recognition, coreference resolution, relation canonicalization, hierarchical "
               "type prediction, and entity linking. Use your knowledge and expertise and answer user queries carefully.")
GRAPH_SYSTEM = ("You answer questions about a knowledge graph that was extracted from the user's documents, and about "
                "how it was built. Answer from the run's material below first: the pipeline record (models, "
                "knowledge base, settings, counts), the facts, the entities and their links, the linking candidates, "
                "the documents and the graph. Facts are listed one per line as: [number] subject [type] | relation | "
                "object [type], followed by the sentence they were extracted from. "
                "Cite the facts you use with their numbers in brackets, like [3]. "
                "If the material does not contain the answer, say that the graph does not contain it, mention the "
                "relevant facts you found, and then you may add what you know yourself, saying clearly that it is "
                "your own knowledge and not from the graph.\n\n")
RUN_INTRO = ("\n\nThe user has built a knowledge graph from their documents with the GO-KGC pipeline, in which you "
             "extracted the triples and linked the entities. The run's material follows: the pipeline record (the "
             "models, the knowledge base and how candidates were retrieved, the settings and counts), the facts of the "
             "graph with the sentences they were extracted from, the entities and their links, the candidates each "
             "mention was linked from, the documents and the graph in Turtle, as far as they fit. Use it for questions "
             "about the documents, the graph, its entities, how a fact was found or how the pipeline ran, and cite "
             "the facts you use with their numbers in brackets, like [3]. Answer other questions as usual. Be friendly "
             "and helpful. Feel free to use your knowledge, but clearly state when you are using your own knowledge "
             "rather than the run's material.\n\n")
EVIDENCE_TITLE = "📎 Evidence: the cited facts and the sentences they were extracted from"
MATCH_TITLE = "📎 The model cited no fact: facts that share words with the question and answer"
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
STOP_WORDS = set("a an and are as at be by does did for from has have how in is it its of on or the this that "
                 "to was were what when where which who whom why with graph knowledge fact facts".split())
NUM_CTX, CHAT_MAX_TOKENS = 10240, 2048
CHARS_PER_TOKEN = 2.8                      # conservative, for keeping the prompt inside num_ctx: English prose
                                           # is ~4 characters per token, but Qwen3 splits numbers into single
                                           # digits (Wikidata IDs, offsets) and IRIs and Turtle split finely
CONTEXT_MAX_CHARS = 16000                  # about 5,000 tokens of run material at most; the rest is the chat
KG_NOTE = "📊"                              # app messages in the chat that the model does not see
GRAPH_NOTE_RE = re.compile(r"^_\(answered from the knowledge graph[^)]*\)_\s*")
REASONING_TITLE = "💭 Reasoning (the model reasoned despite non-thinking mode)"


# ---------------------------------------------------------------- chat with the model

def chat_options(temperature):
    """Qwen3's recommended sampling for non-thinking mode; temperature 0 = greedy."""
    if temperature <= 0:
        sampling = {"temperature": 0.0, "top_k": 1, "top_p": 1.0}
    else:
        sampling = {"temperature": float(temperature), "top_k": 20, "top_p": 0.8}
    return {**sampling, "min_p": 0.0, "repeat_penalty": 1.0, "num_ctx": NUM_CTX,
            "num_predict": CHAT_MAX_TOKENS, "stop": QWEN3_STOP}


def split_thinking(text):
    """Model output -> (reasoning, answer, reasoning_finished). The prompt ends in an empty
    think block, so normally there is no reasoning; if the model opens one anyway, it is
    separated from the answer (an empty block counts as none). Works on a partial stream:
    a tag that has only partly arrived ("<thi", "</thi") is not shown as text."""
    head = text.lstrip()
    if head and "<think>".startswith(head):                # "<thi": wait for the rest
        return "", "", False
    m = re.match(r"\s*<think>(.*?)(</think>|$)", text, re.S)
    if not m:
        return "", text, True
    reasoning, closed = m.group(1), bool(m.group(2))
    if not closed:                                         # drop a partly arrived "</think>"
        for k in range(len("</think>") - 1, 0, -1):
            if reasoning.endswith("</think>"[:k]):
                reasoning = reasoning[:-k]
                break
    return reasoning.strip(), (text[m.end():].lstrip() if closed else ""), closed


def as_text(content):
    """A Chatbot message's content (a string, or a list of parts) -> its text."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    if isinstance(content, (list, tuple)):
        return "".join(as_text(c) for c in content)
    return str(content or "")


def model_messages(history, system):
    """The visible chat -> messages for the model: user turns and answers only (no
    reasoning notes, no app messages), the oldest turns dropped to fit the context."""
    turns = []
    for m in history:
        meta = m.get("metadata") or {}
        text = as_text(m.get("content"))
        if meta.get("title") or text.startswith(KG_NOTE):
            continue
        text = GRAPH_NOTE_RE.sub("", text)
        if m.get("role") in ("user", "assistant") and text.strip():
            turns.append({"role": m["role"], "content": text})
    budget = int((NUM_CTX - CHAT_MAX_TOKENS) * CHARS_PER_TOKEN) - len(system)
    while len(turns) > 1 and sum(len(t["content"]) for t in turns) > budget:
        turns.pop(0)
    while turns and turns[0]["role"] != "user":         # start with a user turn
        turns.pop(0)
    return [{"role": "system", "content": system}] + turns


def stream_answer(url, model, messages, options, timeout=900):
    """Yields the model's output so far (raw /api/generate, streamed)."""
    import requests
    payload = {"model": model, "prompt": qwen3_prompt(messages), "raw": True, "stream": True,
               "keep_alive": "30m", "options": options}
    text = ""
    with requests.post(f"{url}/api/generate", json=payload, stream=True, timeout=(30, timeout)) as r:
        if r.status_code != 200:
            try:
                err = r.json().get("error", r.text)
            except ValueError:
                err = r.text
            raise RuntimeError(f"Ollama answered HTTP {r.status_code}: {str(err)[:300]}")
        for line in r.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            text += ev.get("response", "")
            yield text
            if ev.get("done"):
                return


_ready = set()


def ensure_model(url, model):
    """Pull the model on first use (kg_app.py does the same for extraction)."""
    if (url, model) not in _ready:
        check_ollama(url, model, pull=True)
        _ready.add((url, model))


# ---------------------------------------------------------------- the knowledge graph in the chat

def load_triplets(kg_dir):
    rows = []
    path = Path(kg_dir) / "triplets.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows += [{**t, "doc_id": row["doc_id"]} for t in row.get("triplets") or []]
    return rows


def fact_lines(triplets):
    """One line per distinct triple: subject [type] | relation | object [type]."""
    seen, out = set(), []
    for t in triplets:
        s = f"{t.get('subject')} [{t.get('subject_type') or '?'}]"
        o = f"{t.get('object')} [{t.get('object_type') or '?'}]"
        line = f"{s} | {t.get('relation')} | {o}"
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def numbered(lines):
    """Facts for the chat from plain lines (triplets.jsonl, when there is no prov.ttl)."""
    return [{"n": i, "line": line, "doc_id": "", "sentence": ""} for i, line in enumerate(lines, 1)]


def prov_facts(run):
    """Facts for the chat from prov.ttl: numbered, each with its document and evidence sentence."""
    return [{k: f[k] for k in ("n", "line", "doc_id", "sentence")} for f in run.facts()]


KB_DESCRIPTION = {"dictionary": "a local knowledge base, searched with BM25 over titles and descriptions",
                  "wikipedia": "Wikipedia, searched with its search API (descriptions from Wikipedia and Wikidata)",
                  "none": "none (entities were not linked; every entity got an IRI minted for this graph)"}
LINK_ANSWER = {"nil": "None of the candidates", "no_candidates": "not asked: no candidates found",
               "unparseable": "an answer that could not be read", "not_a_candidate": "an ID that was not a candidate",
               "failed_request": "no answer (the request failed)"}
LINK_COUNTS = {"nil": "answered None of the candidates", "no_candidates": "no candidates found (not asked)",
               "unparseable": "unreadable answers", "not_a_candidate": "answers that were not a candidate",
               "failed_requests": "failed requests"}


def run_report(state):
    """The run's report.json: in the build folder, or opened with the run's records."""
    state = state or {}
    path = state.get("report_path") or (Path(state["kg_dir"]) / "report.json" if state.get("kg_dir") else None)
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else {}
    except (OSError, ValueError):
        return {}


def pipeline_record(state, run, n_facts):
    """How the graph was built, from report.json and prov.ttl: models, ontology, windows, the
    knowledge base and candidate retrieval, linking and writing counts."""
    rep, info = run_report(state), (run.run_info() if run is not None else {})
    st, ex, link = rep.get("settings") or {}, rep.get("extraction") or {}, rep.get("linking") or {}
    lines = ["# Pipeline run (how this graph was built)", f"Facts in the graph: {n_facts}."]
    if run is not None:
        docs = [d for d, _ in run.documents()]
        lines.append(f"Documents ({len(docs)}): " + ", ".join(docs[:20]) + (" ..." if len(docs) > 20 else ""))
    models = {"Extraction model": (info.get("extractionModel") or [st.get("model")])[0],
              "Linking model": (info.get("linkingModel") or [st.get("linking_model")])[0]}
    for label, m in models.items():
        if m:
            lines.append(f"{label}: {m}" + (f" (served by {st['api']})" if st.get("api") and label.startswith("Ex")
                                            else ""))
    if rep.get("started"):
        lines.append(f"Run: started {rep['started']}" + (f", finished {rep['finished']}" if rep.get("finished") else "")
                     + " (UTC).")
    onto = [Path(unquote(u[len("file://"):])).name for u in info.get("used", []) if u.startswith("file://")]
    if onto:
        lines.append("Ontology files: " + ", ".join(onto) + ".")
    if (rep.get("ontology") or {}).get("summary"):
        lines.append(f"Ontology: {rep['ontology']['summary']}.")
    if st.get("window"):
        lines.append(f"Extraction: the documents were split into windows of {st['window']} sentence(s), stride "
                     f"{st.get('stride', 1)}; each window was one prompt, and triples found in several windows were "
                     f"merged.")
    if ex:
        lines.append(f"Windows: {ex.get('windows', 0)}; triples extracted: {ex.get('triplets', 0)}; failed requests: "
                     f"{ex.get('failed_requests', 0)}; unreadable answers: {ex.get('unparseable', 0)}; answers cut "
                     f"off at the token limit: {ex.get('truncated', 0)}; anchors not found in the text: "
                     f"{ex.get('anchors_not_found', 0)}.")
    kb = st.get("kb") or (rep.get("candidate_source") or {}).get("kb")
    if kb:
        line = f"Knowledge base: {KB_DESCRIPTION.get(kb, kb)}"
        if kb == "dictionary" and st.get("dictionary"):
            line += f", file {Path(str(st['dictionary'])).name}"
        src = {k: v for k, v in (rep.get("candidate_source") or {}).items() if k != "kb"}
        if src:
            line += " (" + ", ".join(f"{k} {v}" for k, v in src.items()) + ")"
        lines.append(line + ".")
        if kb != "none" and st.get("top_k"):
            lines.append(f"Candidates: the top {st['top_k']} per mention were shown to the linking model"
                         + (", in shuffled order" if not st.get("no_shuffle") else "") + "; it answers with one "
                         "candidate's ID or 'None of the candidates'.")
    if link:
        linked = link.get("exact", 0) + link.get("recovered", 0)
        lines.append(f"Entity mentions: {link.get('mentions', 0)}, linked to the knowledge base: {linked}"
                     + "".join(f"; {label}: {link[k]}" for k, label in LINK_COUNTS.items() if link.get(k))
                     + ".")
    if st.get("link_target"):
        lines.append(f"Entity IRIs: linked entities are named by their {st['link_target']} IRI, with owl:sameAs to "
                     f"the others; unlinked ones get an IRI minted for this graph"
                     + ("; triples outside the ontology's domains and ranges were left out" if st.get("strict")
                        else "") + ".")
    if isinstance(rep.get("writer"), dict) and rep["writer"]:
        lines.append("Graph written: " + ", ".join(f"{k} {v}" for k, v in rep["writer"].items()
                                                   if not isinstance(v, (dict, list))) + ".")
    issues = sum(len(v) for v in (rep.get("issues") or {}).values())
    if issues:
        lines.append(f"Issues reported by the pipeline (in report.json): {issues}.")
    return lines


def linking_record(run):
    """One line per linked entity mention: the candidates retrieved from the knowledge base
    (best first) and the linking model's answer."""
    rows = sorted(run.links.values(), key=lambda r: (str(r.get("doc_id")), (r.get("span") or [[0]])[0][0]))
    lines = []
    for r in rows:
        anchor, name = r.get("anchor_text") or r.get("mention"), r.get("mention")
        who = f"\u201c{anchor}\u201d" + (f" (= {name})" if name and name != anchor else "")
        titles = r.get("candidate_titles") or []
        qids = r.get("candidate_qids") or [None] * len(titles)
        cands = "; ".join(f"{t}" + (f" ({q})" if q else "") for t, q in zip(titles, qids) if t) or "none"
        link = r.get("link") or {}
        status = link.get("status")
        answer = f"chose {link.get('title') or link.get('id')}" if status in ("exact", "recovered") and \
            (link.get("title") or link.get("id")) else LINK_ANSWER.get(status, status or "not asked")
        lines.append(f"{who} [{r.get('entity_type', '')}] ({r.get('doc_id')}): {cands} -> {answer}")
    return lines


def run_material(state, max_chars=CONTEXT_MAX_CHARS):
    """The built (or opened) run as text for the chat's system prompt, most useful first and as
    much as fits in max_chars: a summary, the facts with the sentences they were extracted from,
    the entities with their IRIs and links, the documents, and kg.ttl. Whatever does not fit is
    named at the end, so the model can say where to find it.
    Returns (text, number of facts included, [what was left out])."""
    facts, run = state.get("facts") or [], run_of(state)
    kg_dir = Path(state["kg_dir"]) if state.get("kg_dir") else None
    kg_path = kg_dir / "kg.ttl" if kg_dir else (Path(run.files["kg"]) if run and run.files.get("kg") else None)
    parts, left_out = [], []
    used = lambda: sum(len(x) + 2 for x in parts)

    record = pipeline_record(state, run, len(facts))
    short = [x for x in record if x.startswith(("# Pipeline", "Facts in", "Documents", "Extraction model",
                                                "Linking model"))]
    parts.append("\n".join(short))              # always: what the graph is and which models made it

    head = "# Facts: [number] subject [type] | relation | object [type] -- the sentence it was extracted from (document)"
    lines, n = [], 0
    for f in facts:
        line = f"[{f['n']}] {f['line']}"
        if f.get("sentence"):
            line += f" -- \u201c{' '.join(f['sentence'].split())}\u201d ({f['doc_id']})"
        if used() + len(head) + sum(len(x) + 1 for x in lines) + len(line) + 1 > max_chars:
            break
        lines.append(line)
        n += 1
    if lines:
        parts.append(head + "\n" + "\n".join(lines))
    if n < len(facts):
        left_out.append(f"{len(facts) - n} of the {len(facts)} facts")

    def add(block, name):
        if used() + len(block) + 200 <= max_chars:          # room kept for the list of what is left out
            parts.append(block)
        else:
            left_out.append(name)

    details = [x for x in record if x not in short]
    if details:                                      # the rest of the pipeline record, after the facts
        add("# Pipeline settings and counts\n" + "\n".join(details), "the pipeline settings and counts")

    if run is not None:
        ents = {}
        for doc_id, _ in run.documents():
            for s in run.statements(doc_id):
                for node in (s["subject"], s["object"]):
                    if isinstance(node, URIRef) and node not in ents:
                        types = run.types(node)
                        line = f"{run.label(node)}{' [' + ', '.join(types) + ']' if types else ''}: <{node}>"
                        same = run.same_as(node)
                        if same:
                            line += "; same as " + ", ".join(f"<{x}>" for x in same)
                        if not run.is_linked(node):
                            line += " (not linked to the knowledge base: an IRI minted for this graph)"
                        ents[node] = line
        if ents:
            add("# Entities: name [types]: IRI in the graph; owl:sameAs\n" + "\n".join(ents.values()), "the entity list")
        link_lines = linking_record(run)
        if link_lines:
            head = ("# Entity linking: \u201cmention as written\u201d (= entity) [type] (document): the candidates "
                    "retrieved from the knowledge base, best first (Wikidata ID) -> the linking model's answer")
            room = max_chars - used() - len(head) - 300
            keep = []
            for line in link_lines:
                if sum(len(x) + 1 for x in keep) + len(line) + 1 > room:
                    break
                keep.append(line)
            if keep:
                parts.append(head + "\n" + "\n".join(keep))
            if len(keep) < len(link_lines):
                left_out.append(f"{len(link_lines) - len(keep)} of the {len(link_lines)} linking records")
        for doc_id, text in run.documents():
            add(f"# Document {doc_id}\n{text}", f"document {doc_id}")
    if kg_path and kg_path.is_file():
        add("# kg.ttl (the knowledge graph in Turtle)\n" + kg_path.read_text(encoding="utf-8"), "kg.ttl")
    if left_out:
        parts.append("Not included here because it does not fit the context (it is in the downloads and the "
                     "Provenance tab): " + "; ".join(left_out) + ".")
    return "\n\n".join(parts), n, left_out


def words(text):
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOP_WORDS}


def evidence_note(answer, question, facts, shown, fallback=True):
    """The note under a graph answer: the facts it cites ([n]) with their evidence sentences; when it
    cites none and fallback is on, the facts sharing most words with the question and answer,
    labelled as such."""
    by_n = {f["n"]: f for f in facts[:shown]}
    cited = []
    for m in CITE_RE.finditer(answer):
        for n in m.group(1).split(","):
            f = by_n.get(int(n))
            if f and f not in cited:
                cited.append(f)
    title = EVIDENCE_TITLE
    if not cited and not fallback:
        return None
    if not cited:
        q = words(question + " " + answer)
        scored = sorted(((len(q & words(f["line"])), -f["n"], f) for f in by_n.values()), key=lambda x: x[:2],
                        reverse=True)
        cited = [f for score, _, f in scored[:5] if score >= 1]
        title = MATCH_TITLE
    if not cited:
        return None
    lines = []
    for f in cited:
        s, r, o = (part.strip() for part in (f["line"].split(" | ") + ["", ""])[:3])
        line = f"**[{f['n']}]** {s} — *{r}* — {o}"
        if f.get("sentence"):
            line += f"  \n  ↳ {f['doc_id']}: “{f['sentence'].strip()}”"
        lines.append(line)
    lines.append("\nOpen the **Provenance** tab for how each was extracted.")
    return {"role": "assistant", "content": "\n\n".join(lines), "metadata": {"title": title}}


def md_cell(x):
    return str(x if x is not None else "").replace("|", "\\|").replace("\n", " ")


def kg_summary(kg_dir, n_docs):
    """The chat message announcing a built graph: counts and a sample of triples."""
    kg_dir = Path(kg_dir)
    report = json.loads((kg_dir / "report.json").read_text(encoding="utf-8"))
    triplets = load_triplets(kg_dir)
    writer, link = report.get("writer") or {}, report.get("linking") or {}
    lines = [f"{KG_NOTE} **Knowledge graph built** from {n_docs} document(s): "
             f"{len(triplets)} triples extracted, {writer.get('triples', 0)} written to `kg.ttl`."]
    if link:
        linked = link.get("exact", 0) + link.get("recovered", 0)
        lines.append(f"Entity mentions: {link.get('mentions', 0)}, linked to the knowledge base: {linked}, "
                     f"not linked (NIL or no candidates): {link.get('nil', 0) + link.get('no_candidates', 0)}.")
    issues = sum(len(v) for v in (report.get("issues") or {}).values())
    if issues:
        lines.append(f"{issues} issue(s) are listed in `report.json` (e.g. anchors not found, relations "
                     f"outside the ontology).")
    if triplets:
        lines += ["", "| Subject | Type | Relation | Object | Type |", "|---|---|---|---|---|"]
        for t in triplets[:12]:
            lines.append("| " + " | ".join(md_cell(t.get(k)) for k in
                                           ("subject", "subject_type", "relation", "object", "object_type")) + " |")
        if len(triplets) > 12:
            lines.append(f"\n… and {len(triplets) - 12} more: download `kg.ttl` in the panel.")
        lines += ["", "The chat now sees this run: the facts with the sentences they came from, the entities and "
                      "their links, the documents and `kg.ttl`, as far as they fit its context. With **Answer from "
                      "the knowledge graph** ticked, it answers only from the graph and cites the facts; unticked, "
                      "it chats freely and still knows the graph (experimental: the model was not trained for this, "
                      "so check its answers against the table)."]
    else:
        lines.append("No triples were extracted: check that the ontology fits the documents.")
    return "\n".join(lines)


# ---------------------------------------------------------------- the page

def current_model(quant, model):
    return (model or "").strip() or model_name(quant)


def respond(message, history, state, use_graph, temperature, system, quant, model, url):
    """Chat handler: streams the answer into the chat; yields (chat, cleared input, graph checkbox)."""
    import gradio as gr
    history = list(history or [])
    if not (message or "").strip():
        yield history, "", gr.update()
        return
    url = base_url((url or "").strip() or None)
    model = current_model(quant, model)
    history.append({"role": "user", "content": message})
    material, n = (run_material(state)[:2] if state.get("facts") else ("", 0))
    if use_graph and material:                         # only from the graph, with citations
        sys_prompt = GRAPH_SYSTEM + material
        note = f"_(answered from the knowledge graph: {n} of {len(state['facts'])} facts in context)_\n\n"
    else:                                              # free chat, which still knows the run
        sys_prompt = ((system or "").strip() or CHAT_SYSTEM) + (RUN_INTRO + material if material else "")
        note = ""
    messages = model_messages(history, sys_prompt)
    try:
        if (url, model) not in _ready:
            history.append({"role": "assistant", "content": f"{KG_NOTE} Preparing `{model}` "
                            "(the first time this downloads the model, a few GB) …"})
            yield history, "", gr.update()
            ensure_model(url, model)
            history.pop()
        reasoning_i = None
        answer = {"role": "assistant", "content": note}
        history.append(answer)
        for text in stream_answer(url, model, messages, chat_options(temperature)):
            reasoning, ans, finished = split_thinking(text)
            if reasoning and reasoning_i is None:      # a reasoning note above the answer
                reasoning_i = len(history) - 1
                history.insert(reasoning_i, {"role": "assistant", "content": reasoning,
                                             "metadata": {"title": REASONING_TITLE, "status": "pending"}})
            if reasoning_i is not None:
                history[reasoning_i] = {"role": "assistant", "content": reasoning,
                                        "metadata": {"title": REASONING_TITLE,
                                                     "status": "done" if finished else "pending"}}
            history[-1] = {"role": "assistant", "content": note + ans}
            yield history, "", gr.update()
        if reasoning_i is not None and not as_text(history[reasoning_i]["content"]).strip():
            history.pop(reasoning_i)                       # nothing was in it after all
        if not as_text(history[-1]["content"]).strip():
            history[-1] = {"role": "assistant", "content": "_(no answer)_"}
        elif material and n:                           # cited facts with their sentences
            ev = evidence_note(as_text(history[-1]["content"]), message, state["facts"], n, fallback=use_graph)
            if ev:
                history.append(ev)
        yield history, "", gr.update()
    except (SystemExit, Exception) as e:               # Ollama not running, model not pullable, ...
        if history and as_text(history[-1]["content"]).startswith(f"{KG_NOTE} Preparing"):
            history.pop()
        msg = str(e) if isinstance(e, SystemExit) else f"{e.__class__.__name__}: {e}"
        history.append({"role": "assistant", "content": f"{KG_NOTE} ⚠️ {msg}"})
        yield history, "", gr.update()


def build(doc_files, pasted, onto_files, dict_file, kb, quant, model, url, history, state):
    """Build-a-KG handler: runs the pipeline (kg_app_ui.run, as kg_app.py), then announces the graph in
    the chat; yields (progress log, downloads, chat, state, graph checkbox)."""
    import gradio as gr
    from kg_app_ui import run as run_pipeline
    history = list(history or [])
    n_docs = len(doc_files or []) + int(bool((pasted or "").strip()))
    history.append({"role": "assistant", "content": f"{KG_NOTE} Building a knowledge graph from "
                    f"{n_docs} document(s) … (progress in the panel)"})
    no_change = gr.update()
    yield "", None, history, state, no_change
    last = ("", "", None)
    for last in run_pipeline(doc_files, pasted, onto_files, dict_file, kb, quant, (model or "").strip(),
                             url or "", "", "wikidata", False, ""):
        log, _preview, files = last
        yield log, files, history, state, no_change
    log, _preview, files = last
    kg = next((Path(f) for f in files or [] if Path(f).name == "kg.ttl"), None)
    history.pop()
    if kg is None:
        reason = log.strip().splitlines()[-1] if log.strip() else "see the panel"
        history.append({"role": "assistant", "content": f"{KG_NOTE} ⚠️ The knowledge graph could not be "
                        f"built: {reason}"})
        yield log, files, history, state, no_change
        return
    state = {"kg_dir": str(kg.parent)}
    run = None
    try:                                               # the run's ontology is next to its output folder
        run = register_run(ProvRun.load(kg.parent, ontology=kg.parent.parent / "ontology"), state)
    except Exception:                                  # no or unreadable prov.ttl: plain facts
        pass
    facts = prov_facts(run) if run and run.facts() else numbered(fact_lines(load_triplets(kg.parent)))
    state["facts"] = facts
    history.append({"role": "assistant", "content": kg_summary(kg.parent, n_docs)})
    yield log, files, history, state, gr.update(interactive=bool(facts), value=bool(facts))


# ---------------------------------------------------------------- the Provenance tab

_runs = {}                     # run key (kept in the page's state) -> ProvRun


def register_run(run, state):
    key = f"run{len(_runs) + 1}"
    _runs[key] = run
    state["prov"] = key
    return run


def run_of(state):
    return _runs.get((state or {}).get("prov"))


def run_info_md(run):
    info, f = run.run_info(), run.files
    n_st = sum(len(run.statements(d)) for d, _ in run.documents())
    lines = [f"**{len(run.documents())} document(s), {n_st} triples with evidence**, from `{Path(f['prov']).name}`"
             + (" and `kg.ttl`" if f.get("kg") and Path(f["kg"]).is_file() else
                " (no kg.ttl: names are the words the text used, types the classes prov.ttl records)")]
    for k, label in (("extractionModel", "extraction model"), ("linkingModel", "linking model"),
                     ("startedAtTime", "started")):
        if info.get(k):
            lines.append(f"{label}: `{info[k][0]}`")
    if info.get("used"):
        lines.append("ontology used by the run: " + ", ".join(f"`{Path(u).name}`" for u in info["used"]))
    lines.append("ontology checks: " + ("on (domain, range, type paths)" if run.onto is not None else
                                         "off: the run's ontology files were not found; add them below"))
    lines.append("pipeline records (window, raw answer, candidates; not in prov.ttl): "
                 + (", ".join(k for k in ("extraction", "linking") if f.get(k)) or "none"))
    return "  \n".join(lines)


EMPTY_CARD = "<p style='opacity:.7'>Select a triple in the table to see how it was extracted.</p>"


def prov_refresh(state):
    """Fill the tab from the run in the state: (info, documents, text, table, card, rdf, query)."""
    import gradio as gr
    run = run_of(state)
    if run is None:
        return ("No run yet: build a knowledge graph, or open a run's files below.", gr.update(choices=[], value=None),
                "", [], EMPTY_CARD, "", "")
    docs = [d for d, _ in run.documents()]
    first = docs[0] if docs else None
    return (run_info_md(run), gr.update(choices=docs, value=first), *prov_doc(state, first))


def prov_doc(state, doc_id):
    """(text, table, card, rdf, query) for one document, nothing selected."""
    run = run_of(state)
    if run is None or not doc_id:
        return "", [], EMPTY_CARD, "", ""
    return run.document_html(doc_id), run.table(doc_id), EMPTY_CARD, "", ""


def prov_select(state, doc_id, evt=None):
    """A row of the table selected: (text with its anchors marked, card, rdf, query)."""
    run = run_of(state)
    row = None
    if evt is not None:
        idx = evt.index
        row = idx[0] if isinstance(idx, (list, tuple)) else idx
    if run is None or not doc_id or row is None:
        return gr_noop(4)
    sts = run.statements(doc_id)
    if not 0 <= row < len(sts):
        return gr_noop(4)
    s = sts[row]
    return run.document_html(doc_id, s), run.card_html(doc_id, s), run.rdf_of(s), run.statement_query(s)


def gr_noop(n):
    import gradio as gr
    return tuple(gr.update() for _ in range(n))


def by_name(paths, *names):
    return next((p for p in paths if Path(p).name in names), None)


def prov_open(prov_file, kg_file, onto_files, record_files, state):
    """Open an earlier run's files; the chat can then answer from that graph too.
    Returns (state, message, graph checkbox)."""
    import gradio as gr
    state = dict(state or {})
    if not prov_file:
        return state, "Add the run's prov.ttl.", gr.update()
    records = [str(r) for r in record_files or []]
    report = by_name(records, "report.json")
    try:
        run = ProvRun.load_files(prov_file, kg_file, [str(o) for o in onto_files] if onto_files else None,
                                 by_name(records, "extraction_predictions.jsonl"),
                                 by_name(records, "linking_predictions.jsonl"))
    except Exception as e:
        return state, f"⚠️ Could not read these files: {e.__class__.__name__}: {e}", gr.update()
    register_run(run, state)
    state["facts"] = prov_facts(run)
    state.pop("kg_dir", None)
    state.pop("report_path", None)
    if report:
        state["report_path"] = report
    return state, f"Opened `{Path(prov_file).name}`.", gr.update(interactive=bool(state["facts"]))


def build_ui(default_quant=f"8B:{DEFAULT_QUANT}", default_model="", default_url=""):
    import gradio as gr
    from kg_app_ui import ONTOLOGY_TYPES

    with gr.Blocks(title="GO-KGC demo") as ui:
        gr.Markdown("# GO-KGC demo\nChat with the fine-tuned GO-KGC model, build a knowledge graph from "
                    "your documents and ontology, and see in **Provenance** how each triple was extracted. "
                    "Everything runs locally in Ollama.")
        state = gr.State({})
        with gr.Tabs():
            with gr.Tab("Chat and build"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chat = gr.Chatbot(label="Chat", height=560)
                        msg = gr.Textbox(placeholder="Message the model (Enter to send)", show_label=False)
                        with gr.Row():
                            use_graph = gr.Checkbox(label="Answer from the knowledge graph (experimental)", value=False,
                                                    interactive=False)
                            clear = gr.Button("Clear chat", size="sm")
                        with gr.Accordion("Chat settings", open=False):
                            system = gr.Textbox(label="System prompt", value=CHAT_SYSTEM, lines=2)
                            temperature = gr.Slider(0, 1.5, value=0.7, step=0.1,
                                                    label="Temperature (0 = deterministic; 0.7 is Qwen3's advice for chat)")
                    with gr.Column(scale=2):
                        gr.Markdown("### Build a knowledge graph\nThe model extracts with its training prompt, through "
                                    "the GO-KGC pipeline: give documents and the ontology they should follow.")
                        doc_files = gr.File(label="Documents (.txt, .md)", file_count="multiple", file_types=[".txt", ".md"])
                        pasted = gr.Textbox(label="…or paste a text", lines=3)
                        onto_files = gr.File(label="Ontology (one ontology, with its classes and relations file if any)",
                                             file_count="multiple", file_types=ONTOLOGY_TYPES)
                        dict_file = gr.File(label="Candidate dictionary (optional)", file_count="single",
                                            file_types=[".json", ".jsonl"])
                        kb = gr.Dropdown([("Automatic: the dictionary if given, else Wikipedia", "auto"),
                                          ("Dictionary", "dictionary"), ("Wikipedia API", "wikipedia"),
                                          ("Wikidata API", "wikidata"), ("Wikipedia, then Wikidata", "wikipedia+wikidata"),
                                          ("No linking", "none")], value="auto", label="Link entities to")
                        go = gr.Button("Build knowledge graph", variant="primary")
                        files = gr.File(label="Download", file_count="multiple")
                        with gr.Accordion("Progress", open=False):
                            log = gr.Textbox(lines=12, max_lines=12, show_label=False, autoscroll=True)
                        with gr.Accordion("Model", open=False):
                            quant = gr.Dropdown([(v, k) for k, v in VERSIONS.items()], value=default_quant,
                                                label="GO-KGC version (downloaded once)")
                            model = gr.Textbox(label="Other Ollama model (empty: the version above)", value=default_model)
                            url = gr.Textbox(label="Ollama URL (empty: $OLLAMA_HOST or http://localhost:11434)",
                                             value=default_url)

            with gr.Tab("Provenance") as prov_tab:
                gr.Markdown("### How each triple was extracted\nRead from the run's **prov.ttl** (NIF anchors "
                            "and PROV-O evidence) and **kg.ttl**. Each part of a card says where it comes from. "
                            "Select a triple in the table.")
                prov_info = gr.Markdown("No run yet: build a knowledge graph, or open a run's files below.")
                with gr.Row():
                    with gr.Column(scale=3):
                        prov_doc_dd = gr.Dropdown([], label="Document", interactive=True, elem_id="prov_doc")
                        prov_text = gr.HTML()
                        prov_table = gr.Dataframe(headers=["#", "Subject", "Relation", "Object", "Linked",
                                                           "Anchor span"], interactive=False, wrap=True,
                                                  column_widths=["5%", "18%", "13%", "18%", "7%", "39%"],
                                                  max_height=420, label="Triples found in this document "
                                                  "(Linked: subject and object entities linked to the "
                                                  "knowledge base; Anchor span: the words the model wrote "
                                                  "for S, R and O, with their character offsets; (n×): "
                                                  "found that often, in overlapping windows)")
                    with gr.Column(scale=2):
                        prov_card = gr.HTML(EMPTY_CARD)
                        with gr.Accordion("This triple in RDF (prov.ttl) and its SPARQL query", open=False):
                            prov_rdf = gr.Code(language=None, label="Turtle", interactive=False)
                            prov_query = gr.Code(language="sql", label="SPARQL: its evidence in prov.ttl",
                                                 interactive=False)
                with gr.Accordion("Open an earlier run", open=False):
                    gr.Markdown("A run's output folder: `prov.ttl` is enough; `kg.ttl` adds the entity labels "
                                "and types; the ontology adds the type paths and domain/range checks; "
                                "`extraction_predictions.jsonl` and `linking_predictions.jsonl` add the "
                                "model's windows, raw answers and linking candidates.")
                    with gr.Row():
                        up_prov = gr.File(label="prov.ttl", file_types=[".ttl"], height=110, elem_id="up_prov")
                        up_kg = gr.File(label="kg.ttl (optional)", file_types=[".ttl"], height=110)
                    with gr.Row():
                        up_onto = gr.File(label="Ontology (optional)", file_count="multiple",
                                          file_types=ONTOLOGY_TYPES, height=110)
                        up_records = gr.File(label="Pipeline records (optional: report.json, "
                                             "extraction_predictions.jsonl, linking_predictions.jsonl)",
                                             file_count="multiple", file_types=[".jsonl", ".json"], height=110)
                    open_btn = gr.Button("Open run", variant="primary")
                    open_msg = gr.Markdown()

        chat_inputs = [msg, chat, state, use_graph, temperature, system, quant, model, url]
        msg.submit(respond, chat_inputs, [chat, msg, use_graph])
        clear.click(lambda: [], None, chat)
        prov_outputs = [prov_info, prov_doc_dd, prov_text, prov_table, prov_card, prov_rdf, prov_query]
        go.click(build, [doc_files, pasted, onto_files, dict_file, kb, quant, model, url, chat, state],
                 [log, files, chat, state, use_graph]).then(prov_refresh, state, prov_outputs)
        prov_tab.select(prov_refresh, state, prov_outputs)
        prov_doc_dd.input(prov_doc, [state, prov_doc_dd], [prov_text, prov_table, prov_card, prov_rdf, prov_query])

        def on_select(st, doc_id, evt: gr.SelectData):
            return prov_select(st, doc_id, evt)
        prov_table.select(on_select, [state, prov_doc_dd], [prov_text, prov_card, prov_rdf, prov_query])
        open_btn.click(prov_open, [up_prov, up_kg, up_onto, up_records, state], [state, open_msg, use_graph]) \
            .then(prov_refresh, state, prov_outputs)

    return ui


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None,
                    help="port of the page (default: the first free one from 7860 up)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the demo from other machines")
    ap.add_argument("--size", default="8B", choices=list(SIZES), help="default GO-KGC model size")
    ap.add_argument("--quant", default=DEFAULT_QUANT, choices=list(QUANTS), help="default GO-KGC quantization")
    ap.add_argument("--model", default="", help="preset another Ollama model")
    ap.add_argument("--ollama_url", default="", help="default Ollama URL")
    a = ap.parse_args()
    build_ui(f"{a.size}:{a.quant}", a.model, a.ollama_url).queue().launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()