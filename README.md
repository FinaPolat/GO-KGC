# GO-KGC

A family of finetuned models for **G**rounded, **O**ntology-based **K**nowledge **G**raph
**C**onstruction, with entities linked.

🤗 **Models and dataset:** [GO-KGC collection on Hugging Face](https://huggingface.co/collections/indelab/go-kgc)

Our [**paper**](https://arxiv.org/abs/2612.31092) describing GO-KGC is under review at the ESWC 2027 Resources Track.

GO-KGC builds an RDF knowledge graph from text under a given ontology, using fine-tuned
Qwen3 models (8B, 14B or 32B) that run locally, on a GPU server or, quantized to 4 bits, on a laptop
without a GPU. **To try it on your own computer, go to the [Quick start](#quick-start-about-15-minutes).**
- **Extraction:** the model extracts triples whose subject, relation and object are each
  grounded in a text span, typed by the most specific class of the target ontology.
- **Linking:** the same model links the entity mentions, including pronouns and other
  coreferent phrases, to Wikipedia/Wikidata or to your own knowledge base.
- **Provenance:** every triple in the output graph traces back to the words and the
  sentence it was read from (NIF 2.0 and PROV-O).

| Resource | Where | Licence |
|---|---|---|
| Pipeline, apps, evaluation, training, dataset construction (this repository) | [https://github.com/FinaPolat/GO-KGC](https://github.com/FinaPolat/GO-KGC) | Apache-2.0 |
| GO-KGC dataset: 10,171 texts with grounded triples, DBpedia-aligned ontologies, entity links, KB, prompts, annotation record | Zenodo, [10.5281/zenodo.24691470](https://doi.org/10.5281/zenodo.24691470); the texts and prompts also on Hugging Face, [FinaPolat/GO-KGC](https://huggingface.co/datasets/FinaPolat/GO-KGC), with a dataset viewer | CC BY-NC-SA 4.0 (Wikipedia text CC BY-SA 4.0) |
| Model, full precision | [FinaPolat/Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC) (finetuned for 4 epochs; see [Results](#results)) | see the model card |
| Model, GGUF (Q8_0, Q6_K, Q4_K_M) | [FinaPolat/Qwen3-8B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf), of the same model; used by the apps | see the model card |
| Larger models (1 epoch), full precision and GGUF | 14B: [FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1](https://huggingface.co/FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1), [GGUF](https://huggingface.co/FinaPolat/Qwen3-14B-GO-KGC-joint-gguf); 32B: [FinaPolat/Qwen3-32B-GO-KGC-sft-joint-epoch1](https://huggingface.co/FinaPolat/Qwen3-32B-GO-KGC-sft-joint-epoch1), [GGUF](https://huggingface.co/FinaPolat/Qwen3-32B-GO-KGC-joint-gguf) | see the model cards |

**Contents:**
[Quick start](#quick-start-about-15-minutes) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[1. The apps](#1-the-apps) ·
[2. Memory and speed](#2-memory-and-speed) ·
[3. The pipeline](#3-the-pipeline) ·
[4. The dataset](#4-the-dataset) ·
[5. Reproducing the experiments](#5-reproducing-the-experiments) ·
[Troubleshooting](#troubleshooting)

## Quick start (about 15 minutes)

Everything runs on your own computer (Linux, macOS or Windows) with
[Ollama](https://ollama.com); no GPU, cluster or account is needed. Ollama uses an NVIDIA, AMD
or Apple GPU automatically when there is one, and the CPU otherwise (which works, but slowly).

**What you need:** Python 3.10 or later, [Ollama](https://ollama.com/download), 8 GB of
memory or more (16 GB recommended), about 8 GB of free disk space (the model is 5 GB) and an
internet connection for the first run.

**Option A: one command** (Linux and macOS). It checks Python, Ollama and the memory, installs
GO-KGC in `.venv`, downloads the model, builds a knowledge graph from the two example
documents in `examples/` and checks the result:

```bash
git clone https://github.com/FinaPolat/GO-KGC && cd GO-KGC
bash scripts/quickstart.sh             # --check: only check the setup; --category: also run and score one dataset category
```

**Option B: step by step** (any system):

```bash
# 1. Ollama: the installer from ollama.com/download (macOS, Windows) or, on Linux,
#    curl -fsSL https://ollama.com/install.sh | sh. Check that it runs:
ollama -v                              # if it cannot connect: `ollama serve` in a second terminal

# 2. GO-KGC, in a virtual environment (Python 3.10 or later: python3 --version)
git clone https://github.com/FinaPolat/GO-KGC && cd GO-KGC
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,eval]"           # the pipeline, the browser apps, the evaluation and plotting (~1 minute)
python -m nltk.downloader punkt_tab    # the sentence splitter's model

# 3. the model, once (5 GB; shows its progress)
ollama pull hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M

# 4. a first knowledge graph: 2 documents about airports, the Airport ontology, a local
#    knowledge base to link to (works offline once the model is downloaded)
python apps/kg_app.py examples/docs/ --schema examples/ontology/ \
       --dictionary examples/entities.json --out my_kg
```

**Did it work?** The last lines of the output name the files written to `my_kg/`:
- `kg.ttl`: the knowledge graph, with the ontology's classes and relations and the entities
  linked to Wikidata (for example, an airport with its location and runway names);
- `prov.ttl`: for every triple, the words and the sentence it was read from;
- `report.json`: what was extracted (`"extraction": {"triplets": ...}`), how the entities
  were linked (`"linking"`), and any problems (`failed_requests` should be 0).

`scripts/quickstart.sh` prints the number of triples, the linking counts and three example
triples for you.

**Next:** open the demo in the browser, build the same graph by dropping in the example
files, chat about it and see where each triple comes from ([1. The apps](#1-the-apps)):

```bash
python apps/kg_demo.py                 # then open the address it prints, e.g. http://127.0.0.1:7860
```

To build a graph from your own documents, ontology and knowledge base, use the same command
with your files, the browser page `python apps/kg_app_ui.py`, or the pipeline
([3. The pipeline](#3-the-pipeline)); to run the pipeline on the dataset and score it, see
[3. The pipeline](#3-the-pipeline). If something goes wrong, see
[Troubleshooting](#troubleshooting).

## How it works

1. **Sliding Windows.** A document is split into overlapping windows of sentences (2 sentences,
   moving 1 at a time), so every sentence is read twice, once with each neighbour.
2. **Extraction.** For each window, the model gets the ontology as a schema (classes,
   relations with domains and ranges, class hierarchy) and returns triples. Each subject,
   relation and object comes with its anchor: the words in the text it was read from, typed
   as entity, relation or literal.
3. **Merging.** The windows' triples are mapped back to document offsets and merged. A fact
   found in several places keeps every place.
4. **Linking.** For every entity anchor, candidates are retrieved from Wikipedia, Wikidata or
   a local KB with BM25. The model picks the entity the mention refers to, or answers "None of
   the candidates". The model links the canonical entity, not the anchor, so a pronoun is
   linked to the entity it refers to.
5. **RDF.** `kg.ttl` holds the knowledge graph: ontology IRIs, linked entities with
   `owl:sameAs`, typed literals. `prov.ttl` holds the provenance: the document as a
   `nif:Context`, every anchor as a `nif:Phrase`, every triple as an `rdf:Statement` with its
   evidence (the anchors, the sentence and the window), and the run as a `prov:Activity`.

## Results

Full pipeline on the GO-KGC multi-sentence documents (windows, extraction, merging, linking),
Qwen3-8B, scores in %. The checkpoint was chosen on the development set: after **4 epochs** it
had the best triple F1 and the best end-to-end linking F1; it is published as
[Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC).

| Training epochs | Dev triple F1 | Dev linking F1 | Test triple F1 | Test typing F1 | Test structural similarity | Test anchor F1 | Test schema conformance | Test linking F1 |
|---|---|---|---|---|---|---|---|---|
| 2 | 86.9 | 87.8 | 86.0 | 91.6 | 66.3 | 83.8 | 95.8 | 86.6 |
| 3 | 88.1 | 87.8 | 87.9 | 92.1 | **68.1** | **84.3** | **96.6** | 86.6 |
| **4 (Qwen3-8B-GO-KGC)** | **88.3** | **89.4** | 87.6 | **92.5** | **68.1** | 84.1 | 96.4 | **87.4** |
| 5 | 88.2 | 88.8 | 87.9 | 91.5 | 66.6 | 83.6 | 96.2 | 87.1 |
| 6 | 88.0 | 88.9 | **88.6** | 92.3 | 67.0 | 83.5 | 96.2 | 87.1 |
| 7 | 87.3 | 88.7 | 87.6 | 91.7 | 66.5 | 83.3 | 95.6 | 86.9 |

- **Triple F1:** a predicted triple counts when subject, relation and object all match a gold
  triple exactly (AEVS exact match, after WebNLG normalisation, pooled over all triples).
- **Typing F1:** the (entity, class) pairs.
- **Structural similarity:** the OSKGC graph-level similarity of the predicted and gold graphs,
  using the class hierarchy.
- **Anchor F1:** the text spans the triples are grounded in.
- **Schema conformance:** the share of triples whose relation is in the ontology and whose
  subject and object classes fit its domain and range.
- **Linking F1:** end-to-end entity linking over all gold mentions, so a mention that extraction
  missed counts as a miss. These runs retrieve candidates from the GO-KGC dictionary, which
  contains the gold pages, so linking is optimistic compared with retrieval from all of
  Wikipedia (`--kb wikipedia`).

All metrics are described in [docs/pipeline.md](docs/pipeline.md#evaluation). Every checkpoint
of 1 to 7 epochs, and models trained without three domains, are on the Hub to reproduce these
experiments; [docs/reproducing.md](docs/reproducing.md#2-evaluation) shows how to score them and
plot the results.

**The quantized model on your own computer.** The apps and the Quick start use the 4-bit GGUF
version of the same model (Q4_K_M). On the test set, all three GGUF versions score within
0.4 points of the full-precision model (pipeline on llama.cpp, same settings):

| Version | Test triple F1 | Test linking F1 |
|---|---|---|
| Full precision (vLLM, the table above) | 87.6 | 87.4 |
| Q8_0 | 87.8 | 87.4 |
| Q6_K | 88.0 | 87.3 |
| Q4_K_M (the apps' default) | 87.5 | 87.2 |

## 1. The apps

Three ways to use the model on your own computer, with Ollama running (Quick start). The
4-bit model (5 GB) is downloaded on first use if it is not there yet. The repository has a small example in `examples/`: two
documents about airports, the Airport ontology of the dataset, and a knowledge base to link to.

```bash
# command line: documents + ontology -> kg.ttl, prov.ttl, report.json
python apps/kg_app.py examples/docs/ --schema examples/ontology/ \
       --dictionary examples/entities.json --out my_kg

# the same in a browser page (open the address it prints)
python apps/kg_app_ui.py

# demo: build a graph, chat about it (the model sees the facts, entities, linking
# candidates and pipeline settings, and cites facts as [n]), and see each triple's provenance
python apps/kg_demo.py
```

Other versions of the model: `--quant Q8_0` or `--quant Q6_K`; the larger models:
`--size 14B` (9 GB) or `--size 32B` (20 GB), see [2. Memory and speed](#2-memory-and-speed)
for what fits; any Ollama model: `--model <name>`. To link to Wikipedia instead of a local KB:
`--kb wikipedia` (needs internet, and is slower); your own entities:
[docs/local_kb.md](docs/local_kb.md). Any option of `go-kgc run` goes after `--`, e.g.
`-- --concurrency 1`.

Details: [docs/apps.md](docs/apps.md): installing Ollama, managing the models
(`ollama pull/list/rm`), every option of the three apps, the demo's chat and provenance
view, and troubleshooting.

**A walk through the demo.** With Ollama running, start it and open the address it prints
(e.g. http://127.0.0.1:7860):

```bash
python apps/kg_demo.py
```

On the right, drop the two files of `examples/docs/`, the two files of `examples/ontology/`
and `examples/entities.json`, and press *Build knowledge graph*. The model (5 GB, downloaded
on first use) extracts the triples, links the entities and writes the graph. Then:
- **ask about the graph** in the chat, e.g. "Which airports are in the graph, and where are
  they located?"; the answer cites facts as `[3]`, with the sentence each came from;
- **ask how it was built**, e.g. "Which knowledge base did you use?" or "Which candidates
  did you consider for Abilene?";
- **open the Provenance tab** and pick a triple: its words are highlighted in the text, with
  the type check against the ontology, the linking candidates and the RDF.

[docs/apps.md](docs/apps.md#5-demo-kg_demopy) walks through the demo in full.

## 2. Memory and speed

**Which model fits your computer.** A model needs about its file size in memory, plus its
context: about 1.5 GB (8B), 1.7 GB (14B) or 2.7 GB (32B) for each request answered at the same
time. On a GPU this is GPU memory (on Apple Silicon, about two thirds to three quarters of the
shared memory); a model that does not fit there runs partly on the CPU, which is much slower
(`ollama ps` shows `100% GPU` when it fits).

| Memory | Model (`--size`, `--quant`) | Requests at the same time |
|---|---|---|
| 8 GB | 8B Q4_K_M (the default) | 1 (`-- --concurrency 1`) |
| 16 GB | 8B Q4_K_M or Q6_K | 4 (the default) |
| 24-32 GB | 8B Q8_0; 14B Q4_K_M or Q6_K | 4 |
| 36 GB or more | 32B Q4_K_M (48 GB for Q6_K, 64 GB for Q8_0) | 1-2 |

The 8B model is the recommended one: it was trained for 4 epochs and chosen on the
development set; the 14B and 32B models were trained for 1 epoch.

**Making it faster.**
- **Let Ollama answer several requests at once.** The apps and the pipeline send 4 requests
  at a time, but Ollama answers `OLLAMA_NUM_PARALLEL` of them at once (by default 1) and
  queues the rest. With 16 GB or more, start Ollama with 4:
  ```bash
  OLLAMA_NUM_PARALLEL=4 ollama serve
  ```
  For the Ollama app, set the variable as the [Ollama FAQ](https://docs.ollama.com/faq)
  describes for your system (macOS: `launchctl setenv OLLAMA_NUM_PARALLEL 4`; Windows: a user
  environment variable), then restart the app.
  With 8 GB, keep 1 and add `-- --concurrency 1` to the commands instead.
- **Or use llama.cpp's `llama-server` instead of Ollama.** It is the engine of our GGUF
  results and answers several requests at once without further setup. Install llama.cpp
  (`brew install llama.cpp` on macOS and Linux, `winget install llama.cpp` on Windows, or a
  release from [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases)),
  start the server, which downloads the model on first use, and run the pipeline in a second
  terminal:
  ```bash
  # terminal 1: the model server
  llama-server -hf FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M --alias go-kgc \
      -c 40960 -np 4 -ngl 999 --jinja --reasoning-format none --seed 42 --port 8080

  # terminal 2: the same run as the Quick start's kg_app.py command
  go-kgc run examples/docs/ --ontology examples/ontology/ \
      --config configs/pipeline/go-kgc_llamacpp.yaml \
      --url http://localhost:8080/v1/chat/completions --model go-kgc --concurrency 4 \
      --dictionary examples/entities.json --out_dir my_kg
  ```
  For your own data, replace the `examples/` paths with your documents, ontology and
  knowledge base. `--model` is the server's `--alias`, `--concurrency` matches its `-np`
  (requests answered at the same time), and `-c` is `-np` times the 10,240-token context of
  the evaluated runs. `-ngl 999` puts the model on the GPU if there is one; with 8 GB of
  memory, use `-c 10240 -np 1` and `--concurrency 1`. Other versions: `:Q6_K`, `:Q8_0`, or
  the 14B and 32B repos.
- **Keep the model loaded.** Ollama unloads a model 5 minutes after its last request, and
  loading it again takes a while. Between runs, set `OLLAMA_KEEP_ALIVE=1h` the same way as
  above.
- **Use the smallest version that fits.** Q4_K_M is the fastest and the smallest, and scores
  within 0.4 points of full precision ([Results](#results)).
- **Link to a local knowledge base.** `--dictionary` (the example's `examples/entities.json`,
  or the dataset's `kb/entities.json`) works offline; `--kb wikipedia` asks the Wikipedia API
  for every mention.
- **Rerunning is cheap.** The model's answers are cached in the output folder: a run that was
  interrupted, or the same command again, asks the model only what is not answered yet.
- **Run one thing at a time.** The apps, the demo and the pipeline share one Ollama.

[docs/pipeline.md](docs/pipeline.md#on-your-own-machine-no-cluster) has settings for other
hardware, from a CPU to an A100.

## 3. The pipeline

`go-kgc run` is the pipeline the apps and the experiments use: documents and an ontology in,
`kg.ttl`, `prov.ttl` and `report.json` out. It talks to a model server over HTTP: Ollama, or
llama.cpp's `llama-server` (the engine of our GGUF results), vLLM or an OpenAI-compatible API.

**a. Your own text, ontology and knowledge base.** We recommend trying GO-KGC on your own
data: a folder of `.txt`/`.md` documents, your ontology (Turtle, RDF/XML, ... files, or a
folder of them) and, to link the entities, your own knowledge base as JSON
([docs/local_kb.md](docs/local_kb.md) shows the format). With Ollama running:

```bash
go-kgc run my_docs/ --ontology my_ontology/ --config configs/pipeline/go-kgc_ollama.yaml \
    --dictionary my_kb.json --out_dir my_kg
```

- To try it first on the repository's example: `examples/docs/`, `examples/ontology/` and
  `examples/entities.json`.
- With llama.cpp's `llama-server` instead of Ollama, see
  [Making it faster](#2-memory-and-speed).
- `--kb wikipedia --user_agent "my-project/1.0 (me@example.org)"` links to Wikipedia instead
  of a local knowledge base; `--kb none` mints an IRI for each entity;
  `--strict` keeps only the triples that fit the relations' domains and ranges;
  `go-kgc run --help` lists every option.

**b. One category of the dataset, scored** (about 10 minutes with the download). Each of the
57 categories has its own documents and ontology. This needs the dataset in `data/go-kgc/`
([4. The dataset](#4-the-dataset)), or let `bash scripts/quickstart.sh --category` download it:

```bash
python scripts/run_split.py data/go-kgc/documents/dev --config configs/pipeline/go-kgc_ollama.yaml \
    --categories 1_Airport
# -> kg_out/dev_go-kgc_ollama/1_Airport/ (the graph) and results/dev_go-kgc_ollama/report.txt (the scores)
```

**c. A whole split** (hours on a laptop). The test split, 237 documents in 57 categories with
their ontologies and gold, is in this repository (`data/go-kgc/documents/test/`). Linking uses
the dataset's knowledge base, so download the dataset first ([4. The dataset](#4-the-dataset)),
or link to Wikipedia instead by adding `-- --kb wikipedia --user_agent "my-project/1.0 (me@example.org)"`.
An interrupted run resumes when the same command is run again:

```bash
python scripts/run_split.py data/go-kgc/documents/test --config configs/pipeline/go-kgc_ollama.yaml
```

The main Results table comes from the full-precision model on a GPU server (vLLM); a run
with Q4_K_M scores within 0.4 points ([Results](#results)). The cluster setups (vLLM for the
full-precision model, llama.cpp for the GGUFs) are in
[docs/reproducing.md](docs/reproducing.md#1-the-pipeline-on-a-cluster).

Details: [docs/pipeline.md](docs/pipeline.md) (every step and option, own-machine runs,
OpenAI models, outputs, the metrics) and [configs/README.md](configs/README.md) (the config
and model server of every experiment).

## 4. The dataset

The pipeline on the dataset (3b, 3c), training, evaluation and the dataset rebuild read the
dataset from `data/go-kgc/` in the repository folder. The apps and the demo run without it.
The repository already holds the test split's documents (`data/go-kgc/documents/test/`); the
rest comes from the release.

**1. Download** the release from Zenodo,
[10.5281/zenodo.24691470](https://doi.org/10.5281/zenodo.24691470): `GO-KGC-dataset-v1.0.zip`
(97 MB). The zip holds one folder, `GO-KGC-dataset-v1.0/`, whose contents go into
`data/go-kgc/` next to the test documents already there (they are the same files):

```bash
curl -L -o GO-KGC-dataset-v1.0.zip "https://zenodo.org/records/24691470/files/GO-KGC-dataset-v1.0.zip?download=1"
unzip -q GO-KGC-dataset-v1.0.zip
mkdir -p data/go-kgc && cp -R GO-KGC-dataset-v1.0/. data/go-kgc/ && rm -r GO-KGC-dataset-v1.0 GO-KGC-dataset-v1.0.zip
```

**2. Check that it is complete:**

```bash
(cd data/go-kgc && shasum -a 256 -c SHA256SUMS --quiet) && echo "dataset complete"     # macOS
(cd data/go-kgc && sha256sum -c SHA256SUMS --quiet) && echo "dataset complete"         # Linux
```

**Only to look at the data:** Hugging Face,
[FinaPolat/GO-KGC](https://huggingface.co/datasets/FinaPolat/GO-KGC), has the texts with their
triples and entities (`data/`) and the extraction and linking prompts (`prompts/`), with a
dataset viewer; `datasets` loads them: `load_dataset("FinaPolat/GO-KGC", "texts")`. It does
not have the pipeline's documents, ontologies or knowledge base, so the pipeline needs the
Zenodo release.

If the data lives elsewhere (e.g. on a scratch disk), give its path instead of
`data/go-kgc/...` in the commands (`--dictionary`, the split folder, `--source`).

**3. Only to rebuild the dataset** ([docs/reproducing.md](docs/reproducing.md#4-rebuilding-the-dataset)): the DBpedia ontology, which is not
redistributed, goes next to it:

```bash
curl -L -o data/dbo.ttl https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl
```

The repository then looks like this (`data/` and `build/` are in `.gitignore`, except the
test documents):

```
GO-KGC/
├── go_kgc/  apps/  configs/  docs/  training/  evaluation/  ...
├── data/
│   ├── go-kgc/                 the dataset
│   │   ├── README.md           the dataset card: contents, format, licences
│   │   ├── data/               train / dev / test.jsonl: texts, ontology, grounded triples, entities
│   │   ├── documents/          dev/, test/ (also in the repository), train/: the pipeline's input
│   │   ├── ontology/           classes/, relations/ (DBpedia-aligned), alignments/, hierarchy.xml
│   │   ├── prompts/            extraction/ and linking/ training and evaluation prompts
│   │   ├── kb/entities.json    the closed knowledge base
│   │   ├── candidates/         the top-50 linking candidates per mention
│   │   ├── annotation/         the stored LLM, Wikipedia and human steps
│   │   ├── sources/oskgc/      the OSKGC sources (CC BY-NC-SA 4.0)
│   │   └── reports/  SHA256SUMS  MANIFEST.json  croissant.json  CITATION.cff  LICENSE
│   └── dbo.ttl                 only for the rebuild
└── build/                      written by the rebuild
```

All commands run from the repository root.

## 5. Reproducing the experiments

Everything that needs a GPU cluster is in [docs/reproducing.md](docs/reproducing.md):

| What | Where it runs | Details |
|---|---|---|
| The pipeline on a split with the full-precision model (vLLM) or the GGUFs (llama.cpp), on Slurm | GPU cluster | [docs/reproducing.md §1](docs/reproducing.md#1-the-pipeline-on-a-cluster) |
| Evaluation at three levels (extraction, linking, end to end), the tables and figures | GPU for predictions, CPU for scoring | [§2](docs/reproducing.md#2-evaluation), [docs/component_inference.md](docs/component_inference.md) |
| Training the released model (4 epochs), the ablations, the 14B/32B and held-out models, quantization | GPU cluster | [§3](docs/reproducing.md#3-training), [docs/training.md](docs/training.md), [docs/quantization.md](docs/quantization.md) |
| Rebuilding the dataset byte for byte from its inputs | CPU, about a minute | [§4](docs/reproducing.md#4-rebuilding-the-dataset), [dataset_construction/README.md](dataset_construction/README.md) |
| Changing the prompts | CPU, then training | [§5](docs/reproducing.md#5-changing-the-prompts), [docs/prompts.md](docs/prompts.md) |

Training, vLLM and quantization have their own GPU environments; [docs/installation.md](docs/installation.md)
lists what each use needs.

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `requires a different Python` / `Package 'go-kgc' requires ... >=3.10` | install Python 3.10 or later (e.g. on macOS, whose own `python3` is 3.9: `brew install python@3.12`) and create the environment with it: `python3.12 -m venv .venv` |
| `command not found: go-kgc` or `No module named go_kgc` | activate the environment: `source .venv/bin/activate` |
| `cannot reach Ollama at http://localhost:11434` | start Ollama: open the app, or `ollama serve` in another terminal |
| `Connection refused` on port 8080 (`llama-server`) | the server is still loading or downloading the model; wait for `server is listening`, or check its `--port` |
| `model '...' is not in Ollama` / `cannot pull ...` | check the internet connection, or pull it by hand: `ollama pull hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M` |
| `Resource punkt_tab not found` | `python -m nltk.downloader punkt_tab` |
| Very slow, the computer swaps, `TimeoutError` | a smaller version (`--quant Q4_K_M`), one request at a time (`-- --concurrency 1`), more time per request (`-- --request_timeout 1800`); `ollama ps` should show `100% GPU` |
| The first request takes long | the model is being loaded into memory; later requests are faster |
| `Cannot find empty port` (browser apps) | another app uses the ports from 7860 up: `--port 8080` |
| `cannot reach the Wikipedia API` | no internet, or a proxy: use `--dictionary` (a local KB) or `--kb none` |
| Many `unparseable` or `truncated` windows in `report.json` | don't lower `--num_ctx` (10240) |
| `data/go-kgc/... not found` | the dataset is not downloaded: [4. The dataset](#4-the-dataset) |

More: [docs/apps.md](docs/apps.md#troubleshooting).

## Repository layout

```
go_kgc/                the pipeline package: windows, prompts, merging, candidates, linking,
                       RDF writer, model clients (vLLM, llama.cpp, Ollama, OpenAI)
apps/                  command-line app, web UI, demo and provenance viewer (Ollama)
configs/               pipeline settings of each experiment (go-kgc run --config ...)
serving/               model servers: vllm/ (full precision), llamacpp/ and ollama/ (GGUF)
training/              fine-tuning (one or several GPUs), domain splits
quantization/          GGUF conversion (Q8_0, Q6_K, Q4_K_M), Hugging Face files, Ollama evaluation
evaluation/            evaluate.py (all metrics and the error analysis); component/ (levels 1 and 2)
dataset_construction/  the dataset, stage by stage (1_ontology ... 7_release)
scripts/               quickstart.sh (one-command setup and first run), run_split.py (a split on
                       your own machine), plot_results.py, paper_tables.py, rebuild_prompts.sh,
                       prepare_data.py;
                       slurm/ (cluster jobs)
tests/                 CPU tests (no GPU, model or network)
examples/              a small document set, ontology and knowledge base
docs/                  the detailed documentation; reproducing.md for the cluster experiments
```

## Tests

```bash
for t in tests/test_*.py; do python "$t"; done
```

They need no GPU, model or network. The demo tests need Gradio (`pip install -e ".[app]"`)
and are skipped without it; `test_prompts.py` and `test_chunking.py` take data files as
arguments, and each test prints how to call it.

## Licence

The code is Apache-2.0 (`LICENSE`). The dataset and the models have their own licences;
see their cards.

## Citation

If you use the code, the models or the dataset, please cite the software and the dataset:

```bibtex
@software{polat2026gokgc,
  title     = {{GO-KGC}: grounded, ontology-based knowledge graph construction},
  author    = {Polat, Fina and Tiddi, Ilaria and Groth, Paul},
  url       = {https://github.com/FinaPolat/GO-KGC},
  year      = {2026}
}

@dataset{polat2026gokgc_data,
  title     = {{GO-KGC} dataset},
  author    = {Polat, Fina and Tiddi, Ilaria and Groth, Paul},
  version   = {1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24691470},
  year      = {2026}
}
```

## Acknowledgements

This work is funded by the European Union's Horizon Europe research and innovation
programme within the ENEXA project (grant agreement no. 101070305).

Fina Polat (University of Amsterdam), Ilaria Tiddi (Vrije Universiteit Amsterdam), Paul Groth
(University of Amsterdam). Contact: f.yilmazpolat@uva.nl
