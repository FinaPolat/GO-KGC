"""GO-KGC web app: upload documents and an ontology (and optionally a candidate dictionary),
get the knowledge graph back. Runs in the browser on this machine, with the model in Ollama.

    pip install gradio
    python kg_app_ui.py                 # then open http://localhost:7860
    python kg_app_ui.py --port 8080 --model gokgc --ollama_url http://localhost:11434

Each run works in its own temporary folder; the results (kg.ttl, prov.ttl, report.json)
can be downloaded separately or as one zip.
"""
import argparse
import contextlib
import io
import queue
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]   # sibling apps, and go_kgc/ without pip install
from kg_app import APP_USER_AGENT, DEFAULT_QUANT, VERSIONS, build_kg, model_name  # noqa: E402

ONTOLOGY_TYPES = [".ttl", ".owl", ".rdf", ".xml", ".nt", ".n3", ".jsonld", ".trig"]
PREVIEW_CHARS = 200_000
RESULT_FILES = ("kg.ttl", "prov.ttl", "report.json")


def _path(f):
    return Path(f if isinstance(f, (str, Path)) else getattr(f, "name", f))


def _copy_all(files, folder):
    """Copy uploads into one folder (so owl:imports between them resolve), names kept."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files or []:
        src = _path(f)
        dst, k = folder / src.name, 1
        while dst.exists():                       # two uploads with the same name
            k += 1
            dst = folder / f"{src.stem}_{k}{src.suffix}"
        shutil.copy(src, dst)
        out.append(dst)
    return out


class _Lines(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(s)
        return len(s)


def run(doc_files, pasted, onto_files, dict_file, kb, quant, model, ollama_url, user_agent, link_target,
        strict, extra):
    """Gradio handler: yields (log, kg preview, download files) while the pipeline runs."""
    work = Path(tempfile.mkdtemp(prefix="gokgc_"))
    docs = _copy_all(doc_files, work / "docs")
    if pasted and pasted.strip():
        (work / "docs").mkdir(exist_ok=True)
        (work / "docs" / "pasted_text.txt").write_text(pasted.strip() + "\n", encoding="utf-8")
        docs.append(work / "docs" / "pasted_text.txt")
    onto = _copy_all(onto_files, work / "ontology")
    if not docs:
        yield "Add at least one document (.txt / .md) or paste a text.", "", None
        return
    if not onto:
        yield "Add the ontology (schema) files.", "", None
        return
    dictionary = _copy_all([dict_file], work / "kb")[0] if dict_file else None
    out = work / "kg"

    q, result = queue.Queue(), {}

    def worker():
        sink = _Lines(q)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            try:
                result["code"] = build_kg([work / "docs"], [work / "ontology"], out, (model or "").strip() or model_name(quant),
                                          dictionary, kb=kb, user_agent=(user_agent or "").strip() or None,
                                          ollama_url=ollama_url.strip() or None,
                                          link_target=link_target, strict=strict, extra=(extra or "").split())
            except SystemExit as e:
                result["error"] = str(e.code) if e.code not in (None, 0, 1) else None
                result["code"] = e.code if isinstance(e.code, int) else 2
            except Exception as e:                          # show it in the log, keep the app up
                result["error"] = f"{e.__class__.__name__}: {e}"
                result["code"] = 2
        q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    log = f"documents: {', '.join(p.name for p in docs)}\nontology: {', '.join(p.name for p in onto)}\n" \
          f"linking: {kb}{' (dictionary ' + dictionary.name + ')' if dictionary else ''}\n\n"
    yield log, "", None
    while True:
        item = q.get()
        if item is None:
            break
        log += item
        while not q.empty():
            nxt = q.get()
            if nxt is None:
                q.put(None)
                break
            log += nxt
        yield log, "", None
    t.join()

    if result.get("error"):
        log += f"\nSTOPPED: {result['error']}\n"
    kg = out / "kg.ttl"
    if not kg.is_file():
        yield log, "", None
        return
    if result.get("code"):
        log += "\nNOTE: some model requests failed; run again to retry only those.\n"
    files = [out / f for f in RESULT_FILES if (out / f).is_file()]
    zpath = work / "gokgc_result.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    text = kg.read_text(encoding="utf-8")
    if len(text) > PREVIEW_CHARS:
        text = text[:PREVIEW_CHARS] + "\n# ... (cut; download kg.ttl for the whole graph)\n"
    yield log, text, [str(zpath)] + [str(f) for f in files]


def build_ui(default_model="", default_url=""):
    import gradio as gr
    with gr.Blocks(title="GO-KGC") as ui:
        gr.Markdown("# GO-KGC: knowledge graph from text\n"
                    "Upload documents and an ontology; the fine-tuned GO-KGC model (in Ollama) extracts "
                    "typed, grounded triples and links the entities to your dictionary.")
        with gr.Row():
            with gr.Column():
                doc_files = gr.File(label="Documents (.txt, .md)", file_count="multiple", file_types=[".txt", ".md"])
                pasted = gr.Textbox(label="...or paste a text", lines=5)
                onto_files = gr.File(label="Ontology / schema (one ontology, e.g. its classes and relations files)",
                                     file_count="multiple", file_types=ONTOLOGY_TYPES)
                dict_file = gr.File(label="Candidate dictionary (optional, .json / .jsonl)", file_count="single",
                                    file_types=[".json", ".jsonl"])
                kb = gr.Dropdown([("Automatic: the dictionary if given, else Wikipedia", "auto"),
                                  ("Dictionary", "dictionary"), ("Wikipedia API", "wikipedia"),
                                  ("Wikidata API", "wikidata"), ("Wikipedia, then Wikidata", "wikipedia+wikidata"),
                                  ("No linking", "none")], value="auto", label="Link entities to")
                quant = gr.Dropdown([(v, k) for k, v in VERSIONS.items()], value=f"8B:{DEFAULT_QUANT}",
                                    label="Model version (downloaded once, on the first run)")
                with gr.Accordion("Settings", open=False):
                    model = gr.Textbox(label="Other Ollama model (empty: the version above)", value=default_model)
                    url = gr.Textbox(label="Ollama URL (empty: $OLLAMA_HOST or http://localhost:11434)",
                                     value=default_url)
                    user_agent = gr.Textbox(label="Contact for the Wikipedia/Wikidata APIs (User-Agent)",
                                            placeholder=APP_USER_AGENT)
                    link_target = gr.Dropdown(["wikidata", "dbpedia", "wikipedia"], value="wikidata",
                                              label="IRIs of linked entities")
                    strict = gr.Checkbox(label="Drop triples outside a relation's domain or range", value=False)
                    extra = gr.Textbox(label="Extra pipeline.py options", placeholder="--window 3 --classes Airport,City")
                go = gr.Button("Build knowledge graph", variant="primary")
            with gr.Column():
                log = gr.Textbox(label="Progress", lines=14, max_lines=14, autoscroll=True)
                files = gr.File(label="Download", file_count="multiple")
                preview = gr.Code(label="kg.ttl", lines=20)
        go.click(run, [doc_files, pasted, onto_files, dict_file, kb, quant, model, url, user_agent, link_target,
                  strict, extra],
                 [log, preview, files])
    return ui


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None,
                    help="port of the page (default: the first free one from 7860 up)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the app from other machines")
    ap.add_argument("--model", default="", help="preset another Ollama model instead of the GO-KGC versions")
    ap.add_argument("--ollama_url", default="", help="default Ollama URL")
    a = ap.parse_args()
    build_ui(a.model, a.ollama_url).queue().launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()