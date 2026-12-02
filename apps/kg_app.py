"""GO-KGC app: documents + ontology (+ an optional candidate dictionary) -> knowledge graph,
with the fine-tuned GO-KGC model running locally in Ollama.

    python apps/kg_app.py examples/docs/ --schema examples/ontology/ --dictionary examples/entities.json --out my_kg
    python apps/kg_app.py report.txt notes.md --schema onto/ --out my_kg

Writes my_kg/kg.ttl (the graph) and my_kg/prov.ttl (where in the text every triple was
found), with report.json listing what was skipped or doubtful.

  documents   .txt / .md files, or folders of them
  --schema    the ontology: Turtle, RDF/XML, N-Triples, ... files, or one folder of them
              (e.g. a category's classes and relations files; they are merged)
  --dictionary  optional: entities to link to, as {id: {title, short_description,
              long_description, sameAs, is_disambiguation}} JSON (the dataset's kb/entities.json;
              the earlier keys work too), or JSONL with an id and the same keys.
  --kb        where link candidates come from. auto (default): the dictionary if given,
              else the Wikipedia API (as for the training data), else, with no internet,
              no linking (entities get minted IRIs). Or: dictionary, wikipedia, wikidata,
              wikipedia+wikidata (Wikipedia, then Wikidata items without an English
              article), none.

Ollama must be running (`ollama serve` or the Ollama app). The model is the GO-KGC GGUF
on Hugging Face (hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf); Ollama downloads it on the
first run. --size picks 8B (default), 14B or 32B, --quant the quantization (Q4_K_M default,
Q6_K, Q8_0), --model any other Ollama model. Any option of
`go-kgc run` can be added after `--`, e.g. `-- --window 3 --classes Airport,City`.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]   # sibling apps, and go_kgc/ without pip install
from go_kgc import pipeline  # noqa: E402

HF_REPO = "FinaPolat/Qwen3-8B-GO-KGC-joint-gguf"
# the published GO-KGC GGUFs: size -> Hugging Face repo, and file size in GB per quantization
SIZES = {"8B": "FinaPolat/Qwen3-8B-GO-KGC-joint-gguf",
         "14B": "FinaPolat/Qwen3-14B-GO-KGC-joint-gguf",
         "32B": "FinaPolat/Qwen3-32B-GO-KGC-joint-gguf"}
GGUF_GB = {"8B": {"Q4_K_M": 5.0, "Q6_K": 6.7, "Q8_0": 8.7},
           "14B": {"Q4_K_M": 9.0, "Q6_K": 12.1, "Q8_0": 15.7},
           "32B": {"Q4_K_M": 19.8, "Q6_K": 26.9, "Q8_0": 34.8}}
QUANTS = {"Q4_K_M": "smallest; runs without a GPU",
          "Q6_K": "in between",
          "Q8_0": "closest to the original model"}
DEFAULT_SIZE = "8B"
DEFAULT_QUANT = "Q4_K_M"   # runs without a GPU on most machines; see docs/installation.md
# every published version as "<size>:<quant>"; a bare quant ("Q4_K_M") means the 8B model
VERSIONS = {f"{s}:{q}": f"GO-KGC {s} {q} ({GGUF_GB[s][q]:g} GB; {QUANTS[q]})"
            for s in SIZES for q in QUANTS}


def split_version(version=DEFAULT_QUANT, size=None):
    """'14B:Q6_K' -> ('14B', 'Q6_K'); 'Q6_K' -> (size or '8B', 'Q6_K')."""
    s, _, q = version.rpartition(":")
    return (s or size or DEFAULT_SIZE), q


def model_name(quant=DEFAULT_QUANT, size=None):
    """The Ollama name of a published GO-KGC quantization: model_name('Q4_K_M'),
    model_name('Q4_K_M', '14B') or model_name('14B:Q4_K_M')."""
    s, q = split_version(quant, size)
    return f"hf.co/{SIZES[s]}:{q}"


DEFAULT_MODEL = model_name()
KBS = ("auto", "dictionary", "wikipedia", "wikidata", "wikipedia+wikidata", "none")
# Wikimedia asks every client for a User-Agent with a way to reach its maintainer
APP_USER_AGENT = f"GO-KGC-app/1.0 (https://huggingface.co/{HF_REPO})"


def resolve_kb(kb, dictionary, user_agent):
    """The knowledge base to use; "auto" -> dictionary, else wikipedia, else none (offline)."""
    if kb == "auto":
        if dictionary:
            return "dictionary"
        bad = pipeline.unreachable_apis("wikipedia", user_agent, timeout=10)
        if bad:
            print(f"WARNING: no dictionary given and Wikipedia is not reachable ({bad['wikipedia']}); "
                  f"entities are not linked", flush=True)
            return "none"
        print("linking: no dictionary given, so candidates come from the Wikipedia API", flush=True)
        return "wikipedia"
    if kb == "dictionary" and not dictionary:
        raise SystemExit("--kb dictionary needs --dictionary FILE")
    if dictionary and kb != "dictionary":
        print(f"note: --kb {kb}: the dictionary is not used", flush=True)
    return kb


def build_kg(documents, schema, out_dir, model=DEFAULT_MODEL, dictionary=None, kb="auto",
             user_agent=None, ollama_url=None, link_target="wikidata", strict=False, extra=()):
    """Run the pipeline with the Ollama model; returns its exit code (0 = all requests answered).
    Raises SystemExit with a message for unusable inputs (no Ollama, unknown model, ...)."""
    user_agent = user_agent or APP_USER_AGENT
    kb = resolve_kb(kb, dictionary, user_agent)
    argv = ["run", *map(str, documents), "--ontology", *map(str, schema), "--api", "ollama",
            "--model", model, "--kb", kb, "--out_dir", str(out_dir), "--link_target", link_target]
    if kb == "dictionary":
        argv += ["--dictionary", str(dictionary)]
    if kb not in ("dictionary", "none"):
        argv += ["--user_agent", user_agent]
    if ollama_url:
        argv += ["--ollama_url", ollama_url]
    if strict:
        argv.append("--strict")
    return pipeline.main(argv + list(extra))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="kg_app.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("documents", nargs="+", help=".txt / .md files or folders of them")
    ap.add_argument("--schema", nargs="+", required=True, metavar="PATH",
                    help="ontology files, or a folder of them (required)")
    ap.add_argument("--dictionary", metavar="FILE", help="candidate dictionary to link entities to (optional)")
    ap.add_argument("--kb", default="auto", choices=KBS,
                    help="where link candidates come from (default: auto = the dictionary if given, "
                         "else the Wikipedia API, else no linking)")
    ap.add_argument("--user_agent", help="User-Agent for the Wikipedia/Wikidata APIs, with your contact, "
                                         f"e.g. 'my-app/1.0 (me@uni.nl)' (default: {APP_USER_AGENT})")
    ap.add_argument("--out", default="kg_out", help="output folder (default: %(default)s)")
    ap.add_argument("--size", default=DEFAULT_SIZE, choices=list(SIZES),
                    help="GO-KGC model size (default: %(default)s); larger sizes need more "
                         "memory: " + "; ".join(f"{s} {GGUF_GB[s]['Q4_K_M']:g}-{GGUF_GB[s]['Q8_0']:g} GB"
                                                for s in SIZES))
    ap.add_argument("--quant", default=DEFAULT_QUANT, choices=list(QUANTS),
                    help="quantization: " + "; ".join(f"{k} {v}" for k, v in QUANTS.items())
                         + " (default: %(default)s)")
    ap.add_argument("--model", help="any other Ollama model instead, e.g. a local build (overrides --quant)")
    ap.add_argument("--ollama_url", help="Ollama server (default: $OLLAMA_HOST or http://localhost:11434)")
    ap.add_argument("--link_target", default="wikidata", choices=["wikidata", "dbpedia", "wikipedia"],
                    help="IRI form of linked entities (default: %(default)s)")
    ap.add_argument("--strict", action="store_true",
                    help="drop triples outside the relation's domain or range (default: keep and report)")
    a = ap.parse_args(argv)
    return build_kg(a.documents, a.schema, a.out, a.model or model_name(a.quant, a.size), a.dictionary, a.kb, a.user_agent,
                    a.ollama_url, a.link_target, a.strict, extra)


if __name__ == "__main__":
    sys.exit(main())