# GO-KGC apps: build a knowledge graph on your own computer

Three ways to use the fine-tuned GO-KGC model locally, with [Ollama](https://ollama.com).
No GPU is needed; a GPU makes it faster.

| App | What it is | Start |
|---|---|---|
| `apps/kg_app.py` | command line: documents + ontology → `kg.ttl`, `prov.ttl` | `python apps/kg_app.py docs/ --schema onto/ --out my_kg` |
| `apps/kg_app_ui.py` | the same in a browser page | `python apps/kg_app_ui.py`, then open the address it prints |
| `apps/kg_demo.py` | demo: chat with the model, build a graph, ask about it, see how each triple was found | `python apps/kg_demo.py`, then open the address it prints |

All three run the same pipeline as our experiments (`go-kgc run` with the Ollama
backend): the training prompts, sentence windows, grounding, linking and RDF output.

## 1. Install

**Ollama.** Download it from [ollama.com/download](https://ollama.com/download):

- **macOS, Windows:** the installer. Ollama then runs in the background (menu bar / tray).
- **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`
  ([Linux instructions](https://docs.ollama.com/linux)). Without root rights, for example on a
  cluster: download the package and unpack it in your home folder,

  ```bash
  mkdir -p ~/.local && curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar x -C ~/.local
  export PATH=$HOME/.local/bin:$PATH
  ```

Check that it runs:

```bash
ollama -v              # prints the version; if it says it cannot connect, start the server:
ollama serve           # in a separate terminal (not needed when the Ollama app is running)
```

**GO-KGC.** From the repository's folder, with Python 3.10 or later (on a Mac, `python3` is
often Apple's 3.9: `brew install python@3.12`, then `python3.12 -m venv .venv && source
.venv/bin/activate`). `bash scripts/quickstart.sh` does all of this section and the next, and
builds the example graph:

```bash
pip install -e ".[app]"            # the pipeline, plus Gradio for the browser pages
python -m nltk.downloader punkt_tab
```

`docs/installation.md` lists the other installs (GPU, training, evaluation) and the memory
each model version needs.

## 2. The model in Ollama

The GO-KGC models are published as GGUF files on Hugging Face, in three sizes and three
quantizations each. The apps download the one they need on first use, so the commands below
are only needed to download ahead of time, check, or free disk space.

| Size | Hugging Face | Q4_K_M (default) | Q6_K | Q8_0 |
|---|---|---|---|---|
| **8B** (default; 4 epochs, recommended) | [Qwen3-8B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf) | 5.0 GB | 6.7 GB | 8.7 GB |
| 14B (1 epoch) | [Qwen3-14B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-14B-GO-KGC-joint-gguf) | 9.0 GB | 12.1 GB | 15.7 GB |
| 32B (1 epoch) | [Qwen3-32B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-32B-GO-KGC-joint-gguf) | 19.8 GB | 26.9 GB | 34.8 GB |

The Ollama name is `hf.co/<repo>:<quantization>`, e.g.
`hf.co/FinaPolat/Qwen3-14B-GO-KGC-joint-gguf:Q4_K_M`. A model needs about its file size in
memory (RAM, or GPU memory if it fits there) plus 1-2 GB for the context: the 8B Q4_K_M runs
in 8 GB of RAM without a GPU; the 32B needs a machine with 24 GB or more. Q4_K_M is the
smallest; on the test set, all three 8B versions score within 0.4 points of the full-precision
model (test triple F1, exact match: Q8_0 87.8, Q6_K 88.0, Q4_K_M 87.5; full precision 87.6).

```bash
M=hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf

ollama pull $M:Q4_K_M        # download (once); rerunning it fetches only updates
ollama list                  # downloaded models and their sizes
ollama show $M:Q4_K_M        # details: parameters, quantization, context, template
ollama ps                    # models loaded in memory now, and on GPU or CPU
ollama stop $M:Q4_K_M        # unload it from memory (it stays on disk)
ollama rm $M:Q4_K_M          # delete it from disk
```

- The apps pick the model with `--size` (8B, 14B, 32B) and `--quant` (or *Model version* in
  the browser pages); any other Ollama model can be given with `--model`.
- Models are stored in `~/.ollama/models` (macOS, and Linux when you start `ollama serve`
  yourself), `/usr/share/ollama/.ollama/models` (Linux service) or
  `C:\Users\<you>\.ollama\models` (Windows). To store them elsewhere, for example on a larger
  disk, set `OLLAMA_MODELS=/path/to/folder` before starting the server
  ([Ollama FAQ](https://docs.ollama.com/faq)).
- Ollama keeps a model in memory for 5 minutes after its last request, then unloads it.
- Another machine's Ollama (a workstation, a GPU node): start it there with
  `OLLAMA_HOST=0.0.0.0:11434 ollama serve` and give the apps `--ollama_url http://<host>:11434`.

## 3. Command line: `kg_app.py`

The repository has a small example in `examples/`: two documents about airports
(`examples/docs/`), the Airport ontology of the dataset (`examples/ontology/`:
`1_Airport_classes.ttl` and `1_Airport_relations.ttl`) and a knowledge base of the entities
to link to (`examples/entities.json`).

```bash
python apps/kg_app.py examples/docs/ --schema examples/ontology/ \
       --dictionary examples/entities.json --out my_kg
```

It downloads the model if needed, extracts the triples sentence window by sentence window,
links every entity to the dictionary, and writes to `my_kg/`:

| File | Content |
|---|---|
| `kg.ttl` | the knowledge graph: typed entities (classes of the ontology), relations, literals; linked entities have Wikidata IRIs |
| `prov.ttl` | where each triple was found: the document, the exact words (character offsets), the sentence and the window, as NIF and PROV-O |
| `report.json` | settings, counts, and every issue (triples outside the ontology, unparseable answers, unlinked entities) |
| `extraction_predictions.jsonl`, `linking_predictions.jsonl` | the model's raw answers per window and per entity mention |
| `llm_cache.jsonl` | the answers by prompt: a rerun of the same command asks the model only what is new |

To look at the result:

```bash
head -40 my_kg/kg.ttl
python -c "import json; print(json.dumps(json.load(open('my_kg/report.json'))['writer'], indent=1))"
```

More examples:

```bash
# one document, the ontology's two files named, the bigger model version
python apps/kg_app.py examples/docs/1_Airport_doc1.txt \
       --schema examples/ontology/1_Airport_classes.ttl examples/ontology/1_Airport_relations.ttl \
       --dictionary examples/entities.json --quant Q8_0 --out my_kg_q8

# link to Wikipedia instead of a dictionary (needs internet; as for the training data)
python apps/kg_app.py examples/docs/ --schema examples/ontology/ --kb wikipedia --out my_kg_wp

# no linking: every entity gets an IRI minted for this graph
python apps/kg_app.py examples/docs/ --schema examples/ontology/ --kb none --out my_kg_nolink

# your own documents and ontology; only triples that fit the ontology's domains and ranges
python apps/kg_app.py my_docs/ --schema my_ontology.ttl --strict --out my_kg

# any option of `go-kgc run` after --, e.g. larger windows, one request at a time (CPU, 8 GB RAM)
python apps/kg_app.py examples/docs/ --schema examples/ontology/ --out my_kg -- --window 3 --concurrency 1
```

`python apps/kg_app.py --help` lists every option.

To run and score a whole split of the dataset (all categories, as in our experiments) on your own
machine, with Ollama on a CPU or GPU or with vLLM on a GPU: `scripts/run_split.py`, see
[`docs/pipeline.md`](pipeline.md#on-your-own-machine-no-cluster).

### Inputs

| Input | Format |
|---|---|
| documents | `.txt` / `.md` files or folders; a document's ID is its file name |
| schema | ontology files (Turtle, RDF/XML, N-Triples, ...) or one folder of them; a category's classes and relations files are merged; keep to one ontology per run |
| dictionary (optional) | `{id: {title, short_description, long_description, sameAs, is_disambiguation}}` JSON (the format of the dataset's `kb/entities.json`; see `docs/local_kb.md`), or JSONL with an `id` and the same keys |

### Linking

`--kb`, or *Link entities to* in the browser app,: where each entity's
candidates come from. The model then picks one of them, or none.

| `--kb` | Candidates from | Internet |
|---|---|---|
| `auto` (default) | the dictionary if one is given, else the Wikipedia API; with no internet, no linking (with a warning) | if no dictionary |
| `dictionary` | BM25 over `--dictionary` | no |
| `wikipedia` | Wikipedia search, exactly as for the linking training data | yes |
| `wikidata` | Wikidata's name search (labels and aliases) | yes |
| `wikipedia+wikidata` | Wikipedia's candidates, then Wikidata items not among them, for entities without an English article | yes |
| `none` | no linking: entities get IRIs under `--base` | no |

- `wikipedia` is what the linker was trained on, and its scores carry over.
- With `wikidata`, a candidate is shown with only its label and short description, not a
  Wikipedia intro, and labels carry no qualifier ("Belgium" can be the country or a
  village). Expect somewhat lower linking accuracy, and evaluate it before relying on it.
- Linked entities get Wikidata IRIs (`wd:Q31`) in every case (`--link_target`).
- The searches are cached in `<out>/wikipedia_cache/`, so a rerun asks again only for
  new names.
- Wikimedia asks every client for a User-Agent with a contact. The app sends
  `GO-KGC-app/1.0 (<model repo URL>)`; for heavy use, set your own with
  `--user_agent "my-project/1.0 (me@uni.nl)"`.

## 4. In the browser: `kg_app_ui.py`

```bash
python apps/kg_app_ui.py          # then open the address it prints, e.g. http://127.0.0.1:7860
```

With the example files:

1. **Documents:** drop `examples/docs/1_Airport_doc1.txt` and `1_Airport_doc2.txt` in
   *Documents*, or paste a text in *...or paste a text*.
2. **Ontology:** drop both files of `examples/ontology/` in *Ontology / schema*.
3. **Dictionary:** drop `examples/entities.json` in *Candidate dictionary*.
4. **Link entities to:** keep *auto* (the dictionary when one is given).
5. **Model version:** GO-KGC 8B Q4_K_M, or a larger quantization or size if you have the memory.
6. Press **Build knowledge graph**. *Progress* shows the pipeline's log; when it is done,
   *kg.ttl* shows the graph and *Download* has `kg.ttl`, `prov.ttl`, `report.json` and a zip
   of all three.

The advanced settings hold the same options as the command line: another Ollama model or
server, the contact for the Wikipedia/Wikidata APIs, the form of the entity IRIs, the
domain/range filter, and extra `go-kgc run` options. `--host 0.0.0.0` makes the page
reachable from other machines. The page uses the first free port from 7860 up (so the app
and the demo can run side by side); `--port` sets one.

### Troubleshooting

- `Cannot find empty port`: give a port with `--port 8080`. On Windows, Hyper-V, WSL or
  Docker can reserve ports; `netsh int ipv4 show excludedportrange protocol=tcp` lists them.
- `cannot reach Ollama`: start it, or give `--ollama_url http://host:11434`.
- `cannot reach the Wikipedia API`: no internet, or a proxy blocks it; give a `--dictionary`, or `--kb none`.
- `cannot pull ...`: check the internet connection, or pull by hand:
  `ollama pull hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M`.
- Slow, or requests time out (CPU only): use `-- --concurrency 1`, or
  `-- --request_timeout 1800`.
- Many `unparseable` or `truncated` windows in `report.json`: don't lower `--num_ctx`.

## 5. Demo: `kg_demo.py`

One browser page to show GO-KGC: chat with the fine-tuned model, build a knowledge graph
from your own documents and ontology, ask questions about it, and see how each triple was
extracted. It uses the app's pipeline (`kg_app.py`) and changes nothing in it.

```bash
python apps/kg_demo.py                     # Q4_K_M; then open the address it prints
python apps/kg_demo.py --quant Q8_0        # the 8B model, closest to full precision
python apps/kg_demo.py --size 14B          # the 14B model (Q4_K_M, 9 GB)
```

A first try with the example files:

1. **Build:** on the right, drop both files of `examples/docs/` in the documents, both files
   of `examples/ontology/` in the ontology and `examples/entities.json` in the dictionary, and press *Build knowledge graph*. The chat announces
   the result with the first triples.
2. **Ask about the graph:** with *Answer from the knowledge graph* ticked, ask for example
   "Which airports are in the graph, and where are they located?" or "How long are the
   runways of Abilene Regional Airport?". The answer cites facts as `[3]`; the 📎 Evidence
   note under it shows the sentence each cited fact came from.
3. **Chat freely:** untick the box. The model still sees the run, so you can ask about the
   documents or the ontology as well.
4. **Provenance:** in the second tab, pick a document and a triple to see its words
   highlighted, how they became graph values, the type check, the linking candidates and
   the RDF.

The page has two tabs: **Chat and build**, and **Provenance**.

### What it does

**Chat** (left). Free conversation with the GO-KGC model in non-thinking mode: the same
raw Qwen3 prompt with the empty think block that the app uses for extraction, streamed.

- The model was fine-tuned only for extraction and linking. General chat is therefore
  the base Qwen3's ability, not what GO-KGC was trained or evaluated on.
- If the model reasons anyway, the reasoning appears as a collapsed "💭 Reasoning" note
  above the answer, and is not sent back to the model in later turns.
- Sampling follows Qwen3's advice for non-thinking chat: temperature 0.7, top-p 0.8,
  top-k 20. Temperature 0 makes it deterministic.
- The default system prompt describes the model as a knowledge graph construction
  assistant (extraction, coreference, canonicalization, typing, linking); it can be
  changed under *Chat settings*.
- Long conversations drop their oldest turns to stay within the 10,240-token context.

**Build a knowledge graph** (right). Give documents (or paste a text), the ontology, and
optionally a candidate dictionary, then press *Build knowledge graph*.

- It runs exactly the pipeline of `kg_app.py`: the training prompts, sentence windows,
  grounding, merging, linking and RDF.
- The result is announced in the chat, with the counts and the first triples as a
  table. `kg.ttl`, `prov.ttl`, `report.json` and a zip of all three can be downloaded in
  the panel, and the pipeline's log is under *Progress*.
- Extraction never goes through the chat: the model only extracts reliably with its exact
  training prompt, so "extract a KG from this text" typed into the chat won't work well.

**The chat sees the run.** After a build, or after opening an earlier run under
*Provenance*, the run's material goes into the system prompt, as much as fits in about
16,000 characters (about 5,000 tokens of the 10,240-token context), in this order:

1. the run: number of facts and documents, the extraction and linking models;
2. the facts, numbered, `[n] subject [type] | relation | object [type]`, each with the
   sentence it was extracted from (from `prov.ttl`) and its document;
3. the pipeline's settings and counts, from `report.json`: run time, ontology, sentence
   windows, extraction counts (failed, unreadable, cut-off answers, anchors not found), the
   knowledge base (file, BM25 or Wikipedia search, its settings), how many candidates the
   linker saw, the linking counts, the IRI scheme, and the number of issues;
4. the entities with their IRIs and `sameAs` links, entities not in the knowledge base
   marked as minted for this graph;
5. entity linking, one line per mention from `linking_predictions.jsonl`: the candidates
   retrieved from the knowledge base (best first, with Wikidata IDs) and the linking model's
   answer, e.g. `“Its” (= Netherlands) [Country] (doc1): Caribbean Netherlands (Q27561);
   Netherlands Antilles (Q25227) -> None of the candidates`;
6. the document texts;
7. `kg.ttl` itself.

What does not fit is named at the end of the prompt, so the model can say it does not see
it. In free chat the material follows the normal system prompt: the model can answer
questions about the graph, the documents and how the pipeline ran, and answers anything
else as usual. It may use its own knowledge too, and is asked to say when it does. For a run
opened under *Provenance*, items 3 and 5 need the run's `report.json` and
`linking_predictions.jsonl` among the pipeline records.

**Answer from the knowledge graph** (experimental). After a build, this box is ticked,
and the chat answers from the run's material first. When the material does not contain the
answer, the model says so, names the related facts it found, and may add its own knowledge,
marked as such.

- Each answer says how many of the facts were in context.
- The model is asked to cite the facts it uses, like `[3]`. Under the answer, a collapsed
  "📎 Evidence" note lists each cited fact with the sentence it was extracted from (from
  `prov.ttl`). In free chat the note appears when the model cites a fact.
- The model was not trained for this and may not cite. Then the note is titled "The model
  cited no fact" and lists the facts that share the most words with the question and
  answer, so it doesn't present a guess as a citation.
- Untick the box to chat freely again (still with the run's material in context).

### Provenance

How each triple was extracted, read from the run's `prov.ttl`. It is filled after a build,
or under *Open an earlier run* from a run's files (for example a run on Snellius). Opening
a run also lets the chat answer from that graph.

- **Document.** The text with every anchor highlighted: entities, relations and literals.
  Hovering over an anchor shows the entity and class it denotes.
- **Triples.** The triples found in the document. *Linked* counts the subject and object
  entities linked to the knowledge base; *Anchor span* shows the words the model wrote for the subject (S), relation (R)
  and object (O), with their character offsets in the document; `(2×)` means the same
  anchoring was found twice, in overlapping windows.
- **Card.** Select a triple to outline its words in the text (S, R, O) and see its card:
  1. where it is in the text: the exact words the model wrote, per evidence node. When
     overlapping windows extracted the same sentence twice, the card says so;
  2. from words to graph values: e.g. a pronoun resolved to the entity it refers to, a
     number normalized to a literal, the relation words mapped to the ontology relation;
  3. types and the ontology: the class path, and whether the triple fits the relation's
     domain and range;
  4. linking: the knowledge base entity, and the candidates the linker saw;
  5. the model's window and raw answer.
- **RDF.** The triple's part of `prov.ttl` in Turtle, and a SPARQL query that finds its
  evidence, to reuse on the full file.

Each part of the card names its source:

| Part | Source |
| --- | --- |
| Text, anchors, evidence, entity per anchor, class per anchor, the run | `prov.ttl` |
| Entity labels, types, `owl:sameAs` | `kg.ttl`, optional |
| Class paths, domain and range check | the ontology, computed by the demo; `prov.ttl` records no checks |
| Linking candidates, the window, the raw answer | `linking_predictions.jsonl`, `extraction_predictions.jsonl`, optional; not in `prov.ttl` |

With `prov.ttl` alone, names are the words the text used most often for each entity (a
minted entity's name comes from its IRI), and types are the classes `prov.ttl` gives its
anchors. The ontology is found automatically when the run's files are still where the run
used them; otherwise add them under *Open an earlier run*.

### Settings

- `--size` (8B, the default; 14B; 32B) and `--quant` (Q4_K_M, the default; Q6_K; Q8_0) pick
  the model; the page has the same choice under *Model*.
- `--model` presets another Ollama model, and `--ollama_url` another Ollama server.
- `--host 0.0.0.0` makes the page reachable from other machines on your network, and
  `--port` changes the port.

## Tests

```bash
python tests/test_ollama.py       # kg_app.py against a fake Ollama server
python tests/test_demo.py         # the demo (needs Gradio)
python tests/test_demo_context.py # what the demo's chat sees of a run (needs Gradio)
```

These run against a fake Ollama server: no Ollama, model or network needed.

```bash
python tests/test_demo.py
```

This runs against a fake Ollama server: no Ollama, model or network needed. It checks:

- the non-thinking prompt and the chat sampling;
- an unwanted reasoning block, including one that arrives in pieces while streaming, and
  that it stays out of the next prompt;
- the model pulled on first use, and the history trimmed to the context;
- a KG build with its summary, and answering from the graph with numbered facts;
- the evidence note for a cited answer, and the labelled fallback when nothing is cited;
- the Provenance tab after a build: the documents, the highlighted text, the table, a
  card, the RDF and the query;
- opening an earlier run: `prov.ttl` alone, then with `kg.ttl` and the JSONL records;
- a failed build, and Ollama not running.