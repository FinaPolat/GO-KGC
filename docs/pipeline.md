# GO-KGC: knowledge graph construction pipeline

GO-KGC (Grounded Ontology-based Knowledge Graph Construction from Text) extracts a
knowledge graph from text that conforms to a given ontology. Every entity, relation
and literal is grounded in a textual anchor, every subject and object is typed with
the most specific class in the ontology hierarchy, and every entity is linked to a
knowledge base.

This folder turns the trained model into an application: given text documents, an
ontology and a knowledge base, `go-kgc run` writes the knowledge graph as RDF
(`kg.ttl`) together with how each triple was found (`prov.ttl`). One vLLM server with
the joint GO-KGC model does both extraction and entity linking. `evaluate.py` then
scores a run against the gold of the OSKGC documents: extraction, error analysis and
linking, in one report.

Every step that the model sees is built exactly as in training: the extraction and
linking prompts, the ontology schema in the prompt and the Wikipedia candidates are
checked against the training data (see [Tests](#tests)).

## Contents

Paths are relative to the repository root; run every command from there.

```
go-kgc/
├── go_kgc/                   the package (go-kgc run = go_kgc/pipeline.py)
│   ├── pipeline.py           the command: go-kgc run
│   ├── chunking.py           sentences, windows, anchors -> spans, merging across windows
│   ├── anchor_checks.py      whole-word span search (same file as in the anchor annotation)
│   ├── prompts.py            extraction and linking prompts, identical to training
│   ├── schema_verbalizer.py  the schema verbalizer (the only copy; the dataset scripts use it too)
│   ├── ontology.py           ontology files -> the schema format of the training data
│   ├── candidates.py         candidate generation (dictionary + BM25, or the Wikipedia API)
│   ├── llm.py                client for the vLLM / llama.cpp / OpenAI server, with a response cache
│   ├── ollama_client.py      client for Ollama
│   ├── kg_writer.py          RDF output: kg.ttl and prov.ttl
│   ├── documents.py          joins dev texts into long documents (for the long-document test)
│   ├── build_window_prompts.py     long-document test: window prompts + document gold
│   └── merge_window_predictions.py long-document test: window predictions -> documents
├── scripts/
│   ├── prepare_data.py       builds a split's documents and ontologies per category
│   └── slurm/run_gokgc.sh, run_gokgc_openai.sh   Slurm jobs for the pipeline
├── serving/vllm/serve_vllm.sh                    the model server
├── evaluation/evaluate.py    scores a run against the gold: extraction, errors, linking
├── configs/pipeline/*.yaml   the settings of each experiment (--config)
├── data/go-kgc/              the dataset release (Zenodo), with documents/<split>/:
│   └── documents/dev/
│       ├── docs/<category>/<doc_id>.txt
│       ├── ontologies/<category>/<category>_classes.ttl, <category>_relations.ttl
│       ├── documents_source.jsonl
│       └── categories.txt
├── build/                    files rebuilt by dataset_construction/ (build/full, build/linked)
└── tests/                    one test per module, plus an end-to-end test
```

## Requirements

- Python 3.10 or later
- the package and its requirements (`rdflib`, `aiohttp`, `requests`, `bm25s`, `nltk` 3.9 or later), with NLTK's sentence model, installed once:

```bash
pip install -e .
python -m nltk.downloader punkt_tab
```

Pin the NLTK version you use for reported runs: a different version or `punkt_tab`
download can split a few sentences differently, which changes the windows.

`evaluate.py` also needs `unidecode` (and `python-dateutil` for `--normalize_dates`):

```bash
pip install unidecode python-dateutil
```

The model server is `serving/vllm/serve_vllm.sh`; the pipeline
needs no GPU itself.

## Quick start

Four steps on Snellius: build the input folders once, start the model server, run the
pipeline, evaluate. Details follow in [Data](#data), [Running the pipeline](#running-the-pipeline)
and [Evaluation](#evaluation).

**1. Build the input folders** (once per split). The dataset release already has them in
`data/go-kgc/documents/`; to rebuild them from the linked data:

```bash
python scripts/prepare_data.py --data build/linked/dev_full.jsonl \
    --classes_dir data/go-kgc/ontology/classes \
    --relations_dir data/go-kgc/ontology/relations --out_dir build/documents
```

This writes `build/documents/dev/docs/<category>/` (the category's documents, 10 texts each) and
`build/documents/dev/ontologies/<category>/` (that category's two ontology files), the same as
`data/go-kgc/documents/dev/` in the release. For the test split, give
`--data build/linked/test_full.jsonl`; it goes to `build/documents/test/`. The commands below
use the release's folders.

**2. Start the model server**:

```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)      # needed for private models
sbatch serving/vllm/serve_vllm.sh <hf_model> 8000
# -> Submitted batch job <JOB_ID>; the server writes server_registry/server_info_<JOB_ID>.json
```

**3. Run the pipeline** on one category (submit right away, the job waits for the server):

```bash
sbatch --dependency=after:<JOB_ID> scripts/slurm/run_gokgc.sh server_registry/server_info_<JOB_ID>.json kg_out/dev/1_Airport \
    data/go-kgc/documents/dev/docs/1_Airport -- \
    --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json
```

The results are in `kg_out/dev/1_Airport/` (`kg.ttl`, `prov.ttl`, `report.json`, ...),
and the job's log is `slurm-<JOB_ID>.out` in the folder you submitted from. For online linking through the
Wikipedia API, replace the last line with `--kb wikipedia --user_agent "GO-KGC/1.0
(your.name@uva.nl)"`. To run every category of the split in one job, see
[All categories](#all-categories). Cancel the server when done: `scancel <JOB_ID>`.

**4. Evaluate** (no server or GPU needed):

```bash
python evaluation/evaluate.py --run_dir kg_out/test --source data/go-kgc/documents/test/documents_source.jsonl \
    --output_dir results/test
```

`--run_dir` is one category's output folder or the folder that holds all of them;
`--source` is the `documents_source.jsonl` of the same split. The scores are in
`results/test/report.txt`; see [Evaluation](#evaluation).

**With an OpenAI model instead**, steps 2 to 4 are one CPU job (key in
`~/.openai_api_key`; see [Step 2c](#step-2c-an-openai-model)):

```bash
sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1
```

## On your own machine (no cluster)

`scripts/run_split.py` runs every category of a split, each with its own ontology, and
scores the split, exactly as the Slurm jobs do. It is plain Python, so it works on Windows,
macOS and Linux. The model runs on whatever the machine has.

**Ollama (any machine: CPU, laptop GPU, workstation GPU).** Install Ollama
(`docs/apps.md`, section 1) and keep it running. It uses an NVIDIA, AMD or Apple GPU
automatically when there is one, and the CPU otherwise. The model is downloaded on the
first run.

```bash
python scripts/run_split.py data/go-kgc/documents/test --config configs/pipeline/go-kgc_ollama.yaml
```

This runs Q4_K_M with the reference settings (windows of 2 sentences, stride 1, the closed
KB, top 10, `num_ctx` 10240). Pick the version and the number of parallel requests for the
hardware; everything after `--` goes to `go-kgc run`:

| Hardware | Version | Parallel requests | Command after `--` |
|---|---|---|---|
| CPU only, 8-16 GB RAM | Q4_K_M | 1 | `--concurrency 1` |
| Laptop GPU, 8 GB VRAM | Q4_K_M | 1-2 | `--concurrency 2` |
| GPU with 16-24 GB | Q8_0 | 4 (the default) | `--model hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0` |
| A100 / H100 (40-80 GB) | Q8_0 | 8 | `--model ...:Q8_0 --concurrency 8` |

Ollama answers `OLLAMA_NUM_PARALLEL` requests at a time (default 1; more requests wait), so
for more than one, set it before starting the server, e.g.
`OLLAMA_NUM_PARALLEL=8 ollama serve` (Windows: set it as a user environment variable and
restart Ollama). Each parallel request needs about 1.5 GB more memory (the 10,240-token
context). `ollama ps` shows whether the model runs on the GPU (`100% GPU`) or partly on the
CPU, which is much slower: then use a smaller version or fewer parallel requests.

On a CPU, expect a split to take hours (the test split has 237 documents, each several
windows plus one linking prompt per entity mention). Try a few categories first:
`--categories 1_Airport 2_Building`. An interrupted run resumes where it stopped: run the
same command again.

**vLLM (a Linux machine with a GPU of 24 GB or more): the full-precision model**, the
setting of our main results. Start the server in one terminal, in vLLM's own
environment (`serving/vllm/requirements.txt`), with the settings of `serve_vllm.sh`:

```bash
vllm serve FinaPolat/Qwen3-8B-GO-KGC --dtype bfloat16 --max-model-len 10240 \
    --gpu-memory-utilization 0.9 --seed 42 --port 8000
```

and run the split in another, in the go-kgc environment:

```bash
python scripts/run_split.py data/go-kgc/documents/test --config configs/pipeline/go-kgc.yaml -- \
    --url http://localhost:8000/v1/chat/completions --model FinaPolat/Qwen3-8B-GO-KGC
```

The 8B model in bf16 needs about 17 GB of GPU memory plus the KV cache: an A100 runs it
with the config's 24 parallel requests; on 24 GB, add `--concurrency 8`. vLLM does not run
on Windows itself (use WSL2, or Ollama).

**llama.cpp's `llama-server`** (the engine of our GGUF results; no Ollama needed),
built on your own machine: start it as `serve_gguf.sh` does (`-ngl 999 -c $((4*10240)) -np 4
--jinja --reasoning-format none --seed 42`, see `docs/llamacpp.md`), then run the split with
`--config configs/pipeline/go-kgc_llamacpp.yaml -- --url http://localhost:8080/v1/chat/completions
--model <the name given with --alias> --concurrency 4`.

**Output** (all three): the graphs in `kg_out/<split>_<model or config>/<category>/`, the scores
in `results/<split>_<model or config>/report.txt` (`--out` and `--results` to change them).
`python scripts/run_split.py --help` lists the options.

## Data

`data/` holds the pipeline's input for the OSKGC experiments, built once with
`prepare_data.py`: per category, a folder of documents and a folder with that
category's ontology files, so each pipeline run gets one pair.

```bash
python scripts/prepare_data.py \
    --data            build/linked/dev_full.jsonl \
    --classes_dir    data/go-kgc/ontology/classes \
    --relations_dir data/go-kgc/ontology/relations \
    --out_dir         data
# -> 990 texts -> 124 documents in 57 categories (1792 gold triplets; 127 repeated facts kept once)
#    gold links: 2446 of 2502 entity anchors have a Wikipedia page (56 NIL)
```

| In `data/<split>/` | Content |
|---|---|
| `docs/<category>/<doc_id>.txt` | the category's documents, each of 10 texts (`--texts_per_doc`) joined (separated by a space) in the order of their number, written exactly as joined: `1_Airport/1_Airport_doc1.txt` holds texts `1_Airport_dev_1` ... `dev_10`, `doc2` the next 10, and so on. With `--texts_per_doc 0`, one document per category: `1_Airport/1_Airport.txt` |
| `ontologies/<category>/` | copies of `<category>_classes.ttl` and `<category>_relations.ttl` from `ontology/classes/` and `ontology/relations/` |
| `documents_source.jsonl` | the documents' gold in the format of the full data file: the `--source` for `evaluate.py`, with the gold links; per document also `parts`, the texts it holds and where |
| `categories.txt` | the categories, one per line |

- **The split** is taken from the file name (`dev_full.jsonl` -> `data/go-kgc/documents/dev/`) or given
  with `--split`, so `data/go-kgc/documents/test/` can sit next to it.
- **The documents and their gold are those of `build_window_prompts.py`**: both are
  built by `go_kgc/documents.py`, and `documents_source.jsonl` is byte-identical to the
  one `build_window_prompts.py` writes with the same `--texts_per_doc` (both default to
  10). A document's file name is its ID (`1_Airport_doc1.txt` -> `1_Airport_doc1`),
  which is also the pipeline's document ID. The number is a group number: `doc3` holds
  the category's 21st to 30th text, not the text `1_Airport_dev_3`.
- **How the gold of a document is made.** Each text's gold triplets and anchors are
  shifted by the position where the text starts in the document (its `parts`), so a
  gold anchor at characters 0-7 of the second text becomes 72-79, where the pipeline's
  anchors land too. A fact stated in two texts of one document is kept once, as the
  pipeline's merge keeps it once. Documents are always scored against
  `documents_source.jsonl`, matched by document ID, never against `dev_full.jsonl`.
- **Gold links.** `--data` can be the linked file of `build/linked/` (written by
  `add_links_to_data.py`) or the full file of `build/full/`; both give the same
  documents, with the same texts, triplets and anchors. With the linked file, every
  entity anchor in `documents_source.jsonl` also keeps its gold link
  (`wikipedia_pageid`, `wikidata_id`, `wikipedia_title`, `link_status`) at its document
  span: the gold for scoring the pipeline's linking on documents. In dev, 2,446 of the
  2,502 entity anchors have a Wikipedia page and 56 are NIL. The linked file has no
  prompts, so `build_window_prompts.py` keeps reading `build/full/dev_full.jsonl`.
- **A category's texts all have the same number of triples**: the prefix
  is that number (every `1_Airport` text has 1 triple, every `3_Airport` text 3). The
  three Airport categories are one domain, with slightly different ontologies.
- **An ontology folder must hold only one category's files.** The pipeline merges every
  file it is given, so pointing `--ontology` at `data/go-kgc/ontology/` itself would give
  one schema of all 57 categories.
- `prepare_data.py` refuses to write into a split folder that already has `docs/` or
  `ontologies/`, so no file of an earlier build is left behind; remove them to rebuild.

Check that every ontology folder gives exactly the schema the model was trained on:

```bash
python tests/test_ontology.py --ontology_folders data/go-kgc/documents/dev/ontologies --data build/linked/dev_full.jsonl
```

## Running the pipeline

Three steps: start the model server, run the pipeline against it, then check the
results. Build the input folders first (see [Data](#data)).

### Step 1: start the model server

The pipeline sends its prompts to a vLLM server started with the inference folder's
`serve_vllm.sh`. One server with the joint model does both extraction and linking.

```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)      # private models: see below
sbatch serving/vllm/serve_vllm.sh <hf_model> 8000        # e.g. FinaPolat/<your joint model>-epoch1
# -> Submitted batch job 29492085
```

- The job writes `server_registry/server_info_<JOB_ID>.json` (node, port, model name)
  as soon as it starts. The pipeline reads everything from that file, so the model name
  is never typed twice.
- **Private models need `HF_TOKEN`.** `serve_vllm.sh` moves `HF_HOME` to the node's
  `$TMPDIR`, so the token saved by `hf auth login` is not found there; without
  `HF_TOKEN` in the environment, a private repo fails with `404 Repository Not Found`.
  `sbatch` passes on the environment of the shell you submit from, so export it there
  (as above), or add this line to `serve_vllm.sh` before `export HF_HOME=...`:
  `export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}`.
- The exact repo names: `python -c "from huggingface_hub import HfApi; print([m.id for m
  in HfApi().list_models(author='FinaPolat', search='GO-KGC')])"`.
- `squeue -u $USER` shows whether the server runs; its log `slurm-<JOB_ID>.out` shows the
  model loading. The server keeps its GPU until its time limit, so cancel it when you
  are done: `scancel <JOB_ID>`.
- **The server's time limit must cover the pipeline run.** `serve_vllm.sh` sets 40
  minutes (`#SBATCH -t 00:40:00`), enough for a few categories. For a whole split in one
  job (`--split`, below), raise it to the pipeline job's 3 hours, e.g.
  `sbatch -t 03:00:00 serving/vllm/serve_vllm.sh <hf_model> 8000`.

### Step 2a: submit `run_gokgc.sh` (recommended)

`run_gokgc.sh` has two modes: one input per job (below), or a whole split in one job
(`--split`, see [All categories](#all-categories)).

```bash
sbatch scripts/slurm/run_gokgc.sh <server_info.json> <out_dir> <input> [<input> ...] -- [pipeline options]
```

| Argument | Meaning |
|---|---|
| `<server_info.json>` | the file `serve_vllm.sh` writes, e.g. `server_registry/server_info_29492085.json` |
| `<out_dir>` | where the results go; one folder per run, e.g. `kg_out/dev/1_Airport` |
| `<input>` | one or more documents or folders of documents, e.g. `data/go-kgc/documents/dev/docs/1_Airport` |
| `-- [pipeline options]` | everything after `--` goes to `go-kgc run`: at least `--ontology` and `--kb` |

Offline linking, with BM25 over the linking data's candidate descriptions:

```bash
sbatch --dependency=after:<JOB_ID> scripts/slurm/run_gokgc.sh server_registry/server_info_<JOB_ID>.json kg_out/dev/1_Airport \
    data/go-kgc/documents/dev/docs/1_Airport -- \
    --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json
```

Online linking through the Wikipedia API, as in training (the node must reach
Wikipedia; the pipeline checks before it starts):

```bash
sbatch --dependency=after:<JOB_ID> scripts/slurm/run_gokgc.sh server_registry/server_info_<JOB_ID>.json kg_out/dev/1_Airport \
    data/go-kgc/documents/dev/docs/1_Airport -- \
    --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
    --kb wikipedia --user_agent "GO-KGC/1.0 (your.name@uva.nl)"
```

- **Submit right after the server.** The job waits for the server info file (up to
  about 3.5 hours, while the server waits in the queue), then up to 30 minutes for the
  model to load, checks that the server serves the model named in the file, and only
  then runs the pipeline. The job needs no GPU.
- **Submit from the repository root**: the job runs the `go_kgc` of the folder it is
  submitted from (or the one set with `sbatch --export=ALL,ROOT=/path/to/go-kgc ...`), with
  the environment `~/.venv`.
- **Its log** is `slurm-<JOB_ID>.out` in the folder you submitted from: the server checks, then the
  pipeline's progress and counts. `tail -f slurm-<JOB_ID>.out` follows it.
- **Time limit**: 3 hours (`#SBATCH -t` at the top of the script), meant for a whole
  split; a single category of the dev data takes minutes. Override it per submission,
  e.g. `sbatch -t 00:30:00 scripts/slurm/run_gokgc.sh ...`.
- **Exit code 1** means some requests still failed after all retries. Submit the same
  command again: answers already received are in `<out_dir>/llm_cache.jsonl`, so only
  the missing ones are sent.

### Step 2b: run `pipeline.py` directly

On any machine that can reach the server's node and port (check with
`curl http://<node>:<port>/health`), for example in an interactive job
(`salloc -p rome -t 01:00:00`, then `srun --pty bash`):

```bash
source ~/.venv/bin/activate
go-kgc run data/go-kgc/documents/dev/docs/1_Airport \
    --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
    --server_info server_registry/server_info_<JOB_ID>.json \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json \
    --out_dir kg_out/dev/1_Airport
```

Here the pipeline does not wait for the server: start it once the server's log shows
the model is loaded. Instead of `--server_info`, `--url http://<node>:<port>/v1/chat/completions
--model <served model name>` works too. Any documents and ontology work the same way:
`INPUT` is a file or folder of `.txt` / `.md` documents, and `--ontology` takes ontology
files or a folder of them. `go-kgc run --help` lists every option with its
default.

### Step 2c: an OpenAI model

Any OpenAI chat model can take the place of the GO-KGC model, for example as a baseline:
it gets the same prompts, which describe the task and the exact answer format, and its
output goes through the same grounding, merging, linking and RDF steps. No vLLM server
or GPU is needed; the node only has to reach `api.openai.com`.

**The API key** goes in `~/.openai_api_key` (one line, `chmod 600`), or is exported as
`OPENAI_API_KEY` in the shell you submit from. Never write it in a script or a command.

**A whole split as a Slurm job** on a CPU node (`rome`), with `scripts/slurm/run_gokgc_openai.sh`:

```bash
sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1
```

| Argument | Meaning |
|---|---|
| `<split_dir>` | a folder built by `prepare_data.py`, e.g. `data/go-kgc/documents/test`: its `categories.txt` gives the categories |
| `<out_root>` | one output folder per category; one folder per model keeps runs apart, e.g. `kg_out_openai/test/gpt-4.1` |
| `<model>` | the OpenAI model name, e.g. `gpt-4.1` |
| `-- [pipeline options]` | passed to every run, e.g. `--kb wikipedia --user_agent "..."`; default `--kb dictionary` with `data/go-kgc/kb/entities.json`. Not `--ontology`, `--out_dir`, `--api` or `--model`, which the script sets |

- **What the job does.** It reads the key, checks that the node can reach the API, runs
  `go-kgc run --api openai` per category (input `<split_dir>/docs/<category>`,
  ontology `<split_dir>/ontologies/<category>`, output `<out_root>/<category>`), and then
  scores everything with `evaluate.py` into `results/<split>_<model>/` (with
  `data/go-kgc/ontology/hierarchy.xml` for the SS score). The log is `slurm-<JOB_ID>.out`.
- **Settings**, set before `sbatch`: `CATEGORIES="1_Airport 2_Airport"` (only these),
  `CONCURRENCY` (requests at a time, default 8), `MAX_TOKENS` (default 4096),
  `REASONING_EFFORT` (for reasoning models), `RESULTS` (where the scores go),
  `EVALUATE=0` (no scoring), `HIERARCHY` (another hierarchy file).
- **A failed category doesn't stop the others.** The log ends with the categories that
  failed, and the job exits with code 1. Submit the same command again: every
  category's answers are in its `llm_cache.jsonl`, so only the missing requests are sent
  (or rerun only the failed ones with `CATEGORIES`).
- **Time limit**: 3 hours (`#SBATCH -t`). Try one category first
  (`CATEGORIES="1_Airport"`) to see how long a category takes and what it costs; override
  the limit with `sbatch -t ...`.

Examples:

```bash
# linking through the Wikipedia API instead of the dictionary
sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1 -- \
    --kb wikipedia --user_agent "GO-KGC/1.0 (your.name@uva.nl)"
# a reasoning model: its reasoning counts against the output limit
MAX_TOKENS=16000 REASONING_EFFORT=low CONCURRENCY=4 \
    sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/o4-mini o4-mini
```

**One category directly**, in an interactive job:

```bash
export OPENAI_API_KEY=$(tr -d '[:space:]' < ~/.openai_api_key)
go-kgc run data/go-kgc/documents/test/docs/1_Airport \
    --ontology data/go-kgc/documents/test/ontologies/1_Airport \
    --api openai --model gpt-4.1 --concurrency 8 \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json \
    --out_dir kg_out_openai/test/gpt-4.1/1_Airport
```

How `--api openai` works:

- **Only parameters the OpenAI API accepts**: `temperature` 0 and
  `max_completion_tokens` (`--max_tokens`), without vLLM's `top_k`, `min_p` and thinking
  switch. A model that refuses `temperature` (reasoning models) is sent the request again
  without it, once noted in the log and in `report.json` (`parameters_dropped`). The URL
  defaults to the OpenAI API; `--url` points to another server with the same API.
- **Before the first request** the pipeline checks the key and the model name (a free
  `GET /v1/models/<model>`), and stops with a message if either is wrong, as it does for
  an unreachable Wikipedia.
- **The key** is read from `OPENAI_API_KEY` only. It never appears in the command line,
  the job log, `report.json` or the cache.
- **Rate limits.** 429 and server errors are retried with backoff (honouring
  `Retry-After`); a lower `--concurrency` avoids most of them. Errors that a retry cannot
  fix (a refused parameter, an unknown model) fail at once; the messages are in the log
  and in `report.json` under `llm.<model>.errors`. Rerunning the same command sends only
  what failed, as with vLLM.
- **Reasoning models** (`--reasoning_effort low|medium|high`): their reasoning counts
  against the output limit, so raise it (`--max_tokens 16000`), or answers end as
  truncated.
- **Mixing models.** `--linking_api openai --linking_model <name>` keeps the GO-KGC model
  for extraction (`--server_info`) and lets an OpenAI model do the linking, or the other
  way round with `--api openai` and `--linking_server_info`. Run these through
  `run_gokgc.sh`, which waits for the vLLM server.
- **Cost.** Every window and every entity mention is one request with the full prompt
  (the schema alone is about 1,000 to 2,500 tokens). The test split is about 2,000
  windows and 4,000 mentions, so in the order of ten million input tokens. Check the
  price of the model you choose.

The job evaluates its output itself; to score a run by hand, use `evaluate.py --run_dir
kg_out_openai/test/gpt-4.1` as for any run (see [Evaluation](#evaluation)).

**Another OpenAI-compatible API** (e.g. a university LiteLLM proxy serving Claude or Gemini):
set `API_URL` to its base URL and put that API's key in `OPENAI_API_KEY`. List the model
names it offers first:

```bash
export OPENAI_API_KEY=$(tr -d '[:space:]' < ~/.uva_llmproxy_key)
curl -s https://llmproxy.uva.nl/v1/models -H "Authorization: Bearer $OPENAI_API_KEY" | python -m json.tool
API_URL=https://llmproxy.uva.nl/v1 REASONING_EFFORT=low MAX_TOKENS=16000 CONCURRENCY=8 \
    sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_api/test/<model>_low <model>
```

The proxy turns `reasoning_effort` into the provider's own setting (for Claude, extended
thinking). Claude refuses `temperature` 0 while thinking; the request is then sent again
without it and the model's own temperature applies (`parameters_dropped` in
`report.json`). A proxy without `GET /v1/models/<model>` is checked against its model list.
For the level-1 evaluation, `evaluation/component/run_openai_inference.sh` takes the same
`API_URL` and `REASONING_EFFORT` (with `MAX_OUTPUT_TOKENS`).

### All categories

`--split` runs every category of a split in one job: it checks the server once, then
runs the pipeline per category, with input `<split>/docs/<category>`, ontology
`<split>/ontologies/<category>` and output `<out_root>/<category>`:

```bash
sbatch --dependency=after:<JOB_ID> scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/dev server_registry/server_info_<JOB_ID>.json kg_out/dev -- \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json
```

| Argument | Meaning |
|---|---|
| `--split <split_dir>` | a folder built by `prepare_data.py`, e.g. `data/go-kgc/documents/dev`: its `categories.txt` gives the categories |
| `<server_info.json>` | as above |
| `<out_root>` | one folder per category: `kg_out/dev/1_Airport/kg.ttl`, ... |
| `-- [pipeline options]` | passed to every run; not `--ontology`, which is taken per category |

- **Scores at the end.** After the last category, the job runs `evaluate.py` on
  `<out_root>` against `<split_dir>/documents_source.jsonl`, into
  `results/<split>_<model>/` (e.g. `results/test_Qwen3-8B-GO-KGC/report.txt`),
  with `data/go-kgc/ontology/hierarchy.xml` for SS. `RESULTS=<folder>` changes where the scores go,
  `EVALUATE=0` skips them, `HIERARCHY=<file>` takes another hierarchy. If categories
  failed, what is there is scored anyway; evaluate again once they are complete.
- **Some categories only:** `sbatch --export=ALL,CATEGORIES="1_Airport 2_Airport 3_Airport" scripts/slurm/run_gokgc.sh --split ...`.
- **A failed category doesn't stop the others.** The log ends with how many categories
  finished and which failed; the job then exits with code 1. Submit the same command
  again: every category's answers are in its `llm_cache.jsonl`, so only the missing
  requests are sent (or rerun only the failed ones with `CATEGORIES`).
- **Timing.** The categories run one after the other against one server. A whole split
  needs the job's and the server's time limits to cover it (3 hours for the pipeline job;
  raise the server's, see Step 1). With `--kb dictionary`, each category rebuilds the
  BM25 index (about 7 seconds), so about 7 minutes of the run for 57 categories.

The same without Slurm, in an interactive job:

```bash
INFO=server_registry/server_info_<JOB_ID>.json
DICT=data/go-kgc/kb/entities.json
while read cat; do
  go-kgc run data/go-kgc/documents/dev/docs/$cat --ontology data/go-kgc/documents/dev/ontologies/$cat \
      --server_info $INFO --kb dictionary --dictionary $DICT --out_dir kg_out/dev/$cat
done < data/go-kgc/documents/dev/categories.txt
```

### Step 3: check the results

In `<out_dir>` (see [Outputs](#outputs)):

- **`report.json`** first: `extraction.failed_requests` and `extraction.unparseable`
  (answers that could not be used), `extraction.anchors_not_found` (anchors the model
  wrote that are not in the text), `linking` (how many mentions were linked, NIL,
  unparseable), `writer` (triples written, skipped, outside domain or range), and
  `issues` with every case.
- **`kg.ttl`** for the graph itself.
- **The scores**: run `evaluate.py` on the output (see [Evaluation](#evaluation)).
- **The model's raw answers**: `extraction_predictions.jsonl` (per window) and
  `linking_predictions.jsonl` (per mention), both in the field `prediction`. The other
  files are computed from these: `triplets.jsonl` merges the extraction predictions,
  and `link` in `linking_predictions.jsonl` is what the pipeline read from each linking
  prediction.
- Then `scancel <JOB_ID>` the server.

## What happens to a document

```mermaid
flowchart LR
    D["document"] --> C["sentence windows"]
    C --> E["extraction<br/>(one prompt per window)"]
    E --> G["anchors -> spans<br/>windows merged"]
    G --> M["entity mentions"]
    M --> K["candidates<br/>(knowledge base)"]
    K --> L["linking<br/>(one prompt per mention)"]
    L --> R["kg.ttl + prov.ttl"]
    O["ontology files"] --> E
    O --> R
```

### 1. Ontology

`ontology.py` reads the ontology files (Turtle, RDF/XML, N-Triples, ...), or every
ontology file in a folder given instead, into the schema
format of the training data: `classes`, `relations` with `domain` and `range` lists,
and `hierarchy` as `[child, parent]` pairs. The schema verbalizer then writes it into
the prompt exactly as in training.

- A category's classes and relations files are given together, as two files or as their
  folder (read in name order, so `1_Airport_classes.ttl` comes before
  `1_Airport_relations.ttl`); local `owl:imports` are followed. Repeated `rdfs:domain` / `rdfs:range` statements and `owl:unionOf` lists
  are read as "any of these", as OSKGC uses them.
- Datatypes are written as `xsd:decimal`; a text-valued property without a range gets
  `xsd:string`. Restrictions and `owl:Thing` are left out of the hierarchy.
- Names are local names (`dbo:Airport` -> `Airport`). If two IRIs share a name, the one
  from the earlier file keeps it and the other is called `prefix:Name`.
- The loader also keeps a map from every name back to its IRI, for the RDF output. A
  name the model writes in another letter case (`youthclub`) resolves to the
  ontology's name (`youthClub`) when that is unambiguous.
- Everything the loader had to decide (undeclared classes, missing domains or ranges,
  skipped restrictions, imports not found) is listed in its warnings.

**Large ontologies.** The schema of one OSKGC category is about 50 classes and 50
relations. A DBpedia-sized ontology (790 classes, 2,900 relations) gives a schema of
about 18,000 tokens, more than the server's context. `--classes` and `--relations`
keep only the named terms plus what they depend on (ancestor classes, the domain and
range classes of chosen relations); the pipeline warns when the schema is much larger
than in training (`--schema_token_warning`).

Preview what the prompt will get:

```bash
python -m go_kgc.ontology data/go-kgc/documents/dev/ontologies/1_Airport --style grouped
```

### 2. Sentence windows

`chunking.py` splits a document into sentences with NLTK's Punkt, keeping character
offsets, and forms windows of `--window` sentences (default 2) that move `--stride`
sentences at a time (default 1). With the defaults, every sentence is seen twice, once
together with the sentence before it, so a pronoun at the start of a sentence still has
its antecedent in the window. The overlap also gives a dense sentence two chances to
yield its facts: the model never produced more than 3 triplets per text in training.

Punkt breaks some names apart, so a repair step merges two pieces back when the break
is wrong:

| Rule | Example |
|---|---|
| The left piece ends in an initial or acronym | `Albert B.` \| `White`, `C.D.` \| `FAS` |
| The left piece ends in a known abbreviation (`st`, `dr`, `univ`, ...) | `St. Vincent–St.` \| `Mary High School` |
| A bare 1- or 2-digit number before a club acronym | `1.` \| `FC Köln` |
| The right piece starts lowercase, or with a word ending in `.,` | `Acta Palaeontol.` \| `Pol., is ...` |
| The right piece is a single token | `ACM Trans.` \| `Inf.` \| `Syst.` |
| The left piece is inside double quotes | `"Abh.` \| `Math.` \| ... |

When unsure, the rules merge: a wrong merge only makes a window longer, while a wrong
break cuts a name in two. A merge never grows a sentence past 1,000 characters, so a
stray quote mark cannot merge the rest of a document. On dev, Punkt alone cuts 30 gold
anchors and the repairs none; 22 of 933 real breaks (2.4%) are merged by mistake,
mostly after a club name such as `Empoli F.C.`.

### 3. Extraction

Each window gets the training prompt (`prompts.py`): the extraction instructions, the
window text and the ontology schema in the `grouped` style the final models were
trained with. The model answers with anchors and typed triplets.

### 4. Anchors to spans, and merging

The model writes anchor words, not positions. `chunking.ground_triplets` finds each
anchor in the window with the whole-word rule of `anchor_checks.py` (`in` never
matches inside `Washington`) and shifts it to document offsets. An anchor that is not
in the window is reported. The model gives no `occurrence`, so when the words occur
more than once, the occurrence is chosen in this order:

1. Avoid what the anchor annotation's control script flagged: an anchor inside the span
   of a subject or object (`Atlantic City` inside `Atlantic City International
   Airport`), and a subject and object sharing a span (`Aurakles is also known as
   Aurakles`). If every occurrence is taken, the nesting is real (`1856` in
   `09/22/1856`) and the anchor stays.
2. A relation in a sentence that contains its subject or object, so a short relation
   word such as `in` is not taken from the previous sentence.
3. Otherwise the first whole-word match.

Tested against the gold anchors of dev, with the gold triplets given as predictions
without `occurrence` (wrong spans out of 5,376 on the original texts and 5,346 in
2-sentence windows):

| Rule for choosing the occurrence | Original texts | Windows |
|---|---|---|
| First whole-word match only | 48 | 87 |
| First free match (rule 1) | 3 | 39 |
| Anchors closest together | 79 | 85 |
| All three anchors in one sentence | 39 | 44 |
| **Rules 1 to 3 (used)** | **5** | **27** |

Choosing by closeness or by sentence for subjects and objects fights the annotation
convention: the gold puts a subject at its first mention, even when the fact is in a
later sentence. The remaining errors change which sentence the provenance points to,
not the extracted facts.

`chunking.merge_triplets` then keeps one triplet per (subject, relation, object),
compared case-insensitively. Every distinct place a triplet was found goes into its
`mentions`, so a fact stated twice keeps both groundings, while the same span seen in
two overlapping windows is kept once. If two windows type the same triplet differently,
the first is kept and the conflict reported.

### 5. Entity linking

Only anchors of type `entity` are linked; literals never are. For each entity anchor,
`prompts.entity_mentions` takes the name it was resolved to (so `it` is linked as
`Belgium`) and all its types, as the gold mention files do. `candidates.py` retrieves
candidates for that name, and the same model chooses one of 10 (`--top_k`), or answers
`None of the candidates`. Where the candidates come from is chosen with `--kb`
(required):

| `--kb` | Candidates from | Network | Candidate ID | Description in the prompt |
|---|---|---|---|---|
| `dictionary` | BM25 over a candidate dictionary (`--dictionary`) | none | the dictionary key | the dictionary's fields |
| `wikipedia` | the live Wikipedia API, as for the linking training data | needed | page ID | title, short description, intro |
| `none` | no linking: every entity gets a minted IRI | | | |

- **`dictionary`, offline.** The natural dictionary is the linking data's
  `data/go-kgc/kb/entities.json`: 96,715 Wikipedia
  pages with title, short description and intro, in exactly the format the linking
  prompts were built from. Any other dictionary works too, in that format
  (`{id: {wikipedia_title, short_description, wikipedia_summary, wikidata_id}}`) or as
  JSONL with `id`, `label`, `description` and `aliases` per line.
- **How BM25 ranks.** Retrieval uses [bm25s](https://github.com/xhluca/bm25s) with
  Lucene's BM25 (k1 = 1.2, b = 0.75). Two fields are indexed separately, the title with
  its aliases, and the text (short description and the first 300 characters of the
  intro); an entry scores 3 x BM25(title) + BM25(text). Tokens are lowercase ASCII
  letters and digits with accents removed (`Perón` matches `Peron`), without stemming
  or stopwords. An entry whose title without its qualifier (`Labour Party (UK)` ->
  `Labour Party`), or one of whose aliases, equals the name ranks before all others, as
  Wikipedia search tends to rank the exact title first; ties are broken by entry ID.
  The query is the name the mention was resolved to (`Belgium` for `it`), and the top
  50 go to the same selection as for Wikipedia (no disambiguation pages, 10 shown,
  shuffled). The 96,715 entries are indexed in about 7 seconds and searched in about
  0.1 ms per name. These settings are recorded in `report.json` (`candidate_source`).
- **How well it finds the entity.** BM25 finds the gold entity among its top 10 for
  91.4% of the dev mentions, against 98.7% for Wikipedia search (see [Tests](#tests)):
  the dictionary has no redirects (`LA`, `Israeli`) and no popularity. And because
  `cand_descriptions_wp.json` holds the pages Wikipedia search returned for the gold
  names of all splits, test included, the right entity is almost always in it: scores
  with this dictionary are optimistic, a known-candidate-pool setting. Use `--kb
  wikipedia` for numbers that compare with the linking evaluation.
- **`wikipedia`, online.** The same requests as `generate_wikipedia_candidates.py` and
  `generate_wp_cand_descriptions.py`: full-text search for the name (50 results), then
  title, short description and intro of every candidate, so the candidates are those
  the linker was trained and evaluated with. Before anything is sent to the model, the
  pipeline checks that the Wikipedia API can be reached, and stops with a message if
  not. Searches and descriptions are cached in `<out_dir>/wikipedia_cache/`, so a rerun
  of the same command repeats none of them; the caches of the linking data are not
  read. Set a real contact with `--user_agent`, which Wikipedia asks for.
- **The prompt asks for an ID "copied exactly from the list (digits only)"**, so the
  shown ID is always numeric: a page ID as it is, a QID without its `Q`, any other key a
  stable number. Each linking row keeps an `id_map` back to the real ID.
- **Candidates are shuffled as in training** (`--seed 13`), so the model decides from
  the descriptions, not the position; `--no_shuffle` keeps the search order.

The linker's answer is parsed like `parse_linking_output` in `training/parsing.py`:
`exact` (an ID or `None of the candidates`, ignoring whitespace, quotes, code fences, a
trailing period, `Answer:` and an empty think block), `recovered` (one answer inside
other text), `unparseable` (none or several), or `not_a_candidate`.

### 6. RDF output

`kg_writer.py` writes two Turtle files.

**`kg.ttl`, the knowledge graph:**
- one IRI per entity: its knowledge-base IRI when linked, in the form of
  `--link_target` (`wd:Q31`, `dbr:Belgium` or `https://en.wikipedia.org/wiki/Belgium`),
  with `owl:sameAs` to its other known IRIs (`--no_same_as` leaves these out); an IRI
  key from a dictionary is used as it is;
- a minted IRI under `--base` for an entity that was not linked (`None of the
  candidates`, an answer that could not be read, or no candidates);
- `rdf:type` with the predicted classes and `rdfs:label` with the name;
- the triples with the ontology's IRIs and prefixes; literal objects keep their
  datatype (`"1830"^^xsd:gYear`).

Entities are merged by name, so `it`, `its` and `Belgium` become one entity. If its
mentions were linked to different entities, the most frequent link wins and the
conflict is reported.

**`prov.ttl`, the provenance** (NIF 2.0 and PROV-O):
- the document as `nif:Context`, and every anchor as a `nif:Phrase` with its begin and
  end offset; entity anchors point to their entity and class (`itsrdf:taIdentRef`,
  `itsrdf:taClassRef`);
- every triple as an `rdf:Statement`, with one evidence node per place it was found
  (subject, relation and object anchors), generated by the run;
- the run as a `prov:Activity`: the model, the ontology files, the start time.

**Not written, and reported in `report.json` instead:** relations not in the
ontology (the triple is skipped), classes not in the ontology (left out of the types),
literals that do not fit their datatype (kept as written). Triples whose types fall
outside the relation's domain or range are kept and reported; `--strict` drops them.

### 7. The model server

`llm.py` sends requests as `async_client_inference.py` does, so the outputs match the
evaluated runs: greedy decoding with `top_p`, `top_k` and `min_p` set explicitly,
thinking off, at most 4,096 output tokens (`--max_tokens`), up to 5 retries with
exponential backoff. Both kinds of prompt go to the same server, 24 at a time
(`--concurrency`). Every answer is stored in `llm_cache.jsonl`, so rerunning the same
command after an interruption sends only what is missing. A separate linker (for
example an API model as a baseline) can be given with `--linking_server_info` or
`--linking_url` and `--linking_model`. With `--api openai` the same client talks to the
OpenAI API instead, with only the parameters that API accepts (see
[Step 2c](#step-2c-an-openai-model)).

## Outputs

In `--out_dir`:

| File | Content |
|---|---|
| `kg.ttl` | the knowledge graph: entities, types, labels, triples |
| `prov.ttl` | provenance: anchors as NIF phrases, triples as statements, the run |
| `extraction_predictions.jsonl` | one row per window: `text` (the window), `prediction` (**the model's raw answer**, exactly as written), `finish_reason`, `status` (`ok`, `unparseable`, `failed_request`), `triplets_predicted` and `anchors_not_found` |
| `triplets.jsonl` | one row per document: the triplets the pipeline merged from the predictions of its windows, with character spans and `mentions` |
| `linking_predictions.jsonl` | one row per entity mention: `mention` (the resolved name), `entity_type`, `prediction` (**the model's raw answer**), `finish_reason`, `link` (what the pipeline read from the prediction: status, ID, title, QID), then the candidates shown |
| `report.json` | settings, counts (windows, failed and unparseable answers, links, triples) and every issue |
| `llm_cache.jsonl` | the model's answers; makes reruns free |
| `wikipedia_cache/` | with `--kb wikipedia`: this run's searches and page descriptions |

The run exits with code 1 if requests still failed after all retries; rerun to retry
them.

## Evaluation

`evaluate.py` scores pipeline output against the gold of the documents in `data/`. It
is the evaluation folder's single script (it replaces `evaluation/evaluate.py`,
`error_analysis.py`, `evaluation/evaluate.py` and the scripts they import, with the same
numbers), so the pipeline and the inference runs are scored by the same code.

```bash
python evaluation/evaluate.py --run_dir kg_out/test --source data/go-kgc/documents/test/documents_source.jsonl \
    --output_dir results/test
```

| Argument | Meaning |
|---|---|
| `--run_dir` | the pipeline output: one category's folder (`kg_out/test/1_Airport`) or the folder with all category folders (`kg_out/test`, as written by `run_gokgc.sh --split`). Only the documents found there are scored |
| `--source` | `data/go-kgc/documents/<split>/documents_source.jsonl` of the **same split**: the gold triplets, anchors, schema and links of every document, matched by document ID |
| `--output_dir` | where the report and the detail files go |
| `--hierarchy_xml` | the type hierarchy for SS and the type-error classes. Default: `hierarchy.xml` next to `evaluate.py`; there is none in `evaluation/`, so each document's own hierarchy is used. For SS comparable with OSKGC and the inference runs, give `--hierarchy_xml data/go-kgc/ontology/hierarchy.xml` |
| `--normalize_dates` | treat `6 June 1767` and `1767-06-06` as equal (gold and predictions alike) |
| `--examples`, `--seed` | how many examples per error category the report shows (default 5), and which |

`python evaluation/evaluate.py --help` lists every option. The settings used, including the
hierarchy, are at the top of `report.txt` and in `scores.json`.

### What it measures

`--run_dir` collects every category's `triplets.jsonl` into one prediction per document
(written to `collected_predictions.jsonl`) and, when the run has
`linking_predictions.jsonl`, the linked mentions. `report.txt` then has three parts:

**A. Extraction scores**, per document, also broken down by domain and by gold triple count:

| | |
|---|---|
| Triples | AEVS Partial / Strict / Exact P/R/F1 |
| OSKGC | exact triple P/R/F1, typing P/R/F1 ((entity, type) pairs), Structural Similarity SS |
| Grounding | anchor detection P/R/F1, anchor-type accuracy, predicted anchors found in the text |
| Schema | relation in the ontology, types valid, subject and object within the relation's domain and range |
| Relation cue | exact-match recall of lexical vs. structural relations |
| Health | missing, unparseable, empty and cut-off (`finish_reason` length in any window) predictions |

**B. Error analysis**: every gold triple is correct, wrong (which element, and how:
format, span boundary, partly or wholly different), reversed or missed; every extra
prediction is a duplicate, an out-of-schema relation, not in the text, or extra. Then
type errors (too general, too specific, sibling, ...), schema violations, anchor errors,
per-relation P/R/F1 with the most common confusions, and counts by domain, each with
examples.

**C. Entity linking**, matched to the gold entity anchors by span:

- **End to end**: correct links over all gold entity mentions with a page, so a mention
  that extraction missed counts as a miss; precision over all links the pipeline made.
  Also how many gold mentions were extracted with the same span, and how many predicted
  mentions have no gold anchor (these cannot be scored for linking).
- **The linker**, on the mentions that match a gold anchor: accuracy, P/R/F1, linker
  recall (only mentions whose gold page was among the candidates), and `None of the
  candidates` P/R/F1. A mention with no candidates counts as answered `None`.
- **Where the NILs come from**: the confusion matrix separates gold page shown but not
  chosen (`missed_entity`), gold page not retrieved (correct `None`, a retrieval miss)
  and true NIL entities; also wrong entities with the same name, the position of the
  chosen candidate, and accuracy by entity type.

With `--kb dictionary`, remember that the dictionary contains the gold pages (see
[Entity linking](#5-entity-linking)): linking scores are optimistic. Compare with a
`--kb wikipedia` run.

### Evaluation outputs

In `--output_dir`:

| File | Content |
|---|---|
| `report.txt` | the three parts above, with examples |
| `scores.json` | everything: `extraction` (incl. the domain x triple-count breakdown and per-type tables), `error_analysis`, `linking` (incl. `end_to_end`), `pipeline` (windows, statuses), `settings` |
| `per_row.jsonl` | the extraction metrics of each document |
| `errors.jsonl`, `errors.csv` | one row per error: document, domain, level (triple / type / schema / anchor), category, gold, prediction |
| `linking_details.jsonl` | one row per scored mention: candidates, answer, gold, outcome, error type |
| `collected_predictions.jsonl` | the pipeline's triplets as prediction rows (`index`, `category`, `prediction`) |

### Other inputs

The same script scores the inference client's predictions on the OSKGC texts, and the
window-prompt route of [Long documents](#long-documents):

```bash
# extraction (and error analysis)
python evaluation/evaluate.py --predictions <dev_messages_predictions.jsonl> \
    --source build/full/dev_full.jsonl --output_dir results/<model>/dev
# add linking predictions to the same run, or give them alone
    --linking_predictions <dev_linking_messages_predictions.jsonl> \
    --linking_gold data/go-kgc/prompts/linking/dev.jsonl
```

## Tests

Run from the repository root. The first four need no data files, network or server.
`test_pipeline`, `test_kg_writer`, `test_demo` and `test_ollama` need NLTK's `punkt_tab`.
`test_demo` and `test_demo_context` also need Gradio (`pip install -e '.[app]'`) and are
skipped without it.

| Test | Command | Checks |
|---|---|---|
| End to end | `python tests/test_pipeline.py` | `go-kgc run` against a fake model server over HTTP: decoding settings of every request, the graph, links, a pronoun linked through its name, a rerun from the cache (no requests, same graph); `--kb wikipedia` with a mocked API and its cache; a run stopped before any request when Wikipedia is unreachable or the dictionary is missing; `--kb none`; `--api openai` against a fake OpenAI API (no vLLM-only parameters, the same graph, rate limits retried, `temperature` dropped for a reasoning model, wrong key / unknown model / no key stopped before any request, unfixable errors not retried and reported) |
| RDF output | `python tests/test_kg_writer.py` | windows -> grounding -> merging -> linking -> RDF on one document, with a NIL answer, an unparseable answer, a letter-case slip, an unknown relation and class, a domain violation; both files parsed back |
| Candidates | `python tests/test_candidates.py` | the sources with mocked APIs: literals not linked, numeric shown IDs, BM25 ranking |
| Ontology | `python tests/test_ontology.py` | OSKGC-style files: union domains, split constraints with `owl:imports`, datatypes, name conflicts, subsets, name lookup |
| Chunking | `python tests/test_chunking.py <dev_annotated_final.jsonl> --window 2` | sentence repairs, and a round trip: gold triplets placed in windows come back at their gold spans, merged without duplicates |

Three more compare the application with the training data:

```bash
# prompts: system prompt, templates, all extraction and linking prompts
# (the script folders default to dataset_construction/5_extraction_prompts and 6_linking)
python tests/test_prompts.py --data build/full/dev_full.jsonl

# ontology: every dev category's schema loaded from the aligned ontology files ...
python tests/test_ontology.py \
    --classes_dir    data/go-kgc/ontology/classes \
    --relations_dir data/go-kgc/ontology/relations \
    --data            build/full/dev_full.jsonl
# ... or from the folders of data/, as the pipeline reads them
python tests/test_ontology.py --ontology_folders data/go-kgc/documents/dev/ontologies --data build/linked/dev_full.jsonl

# linking: the dev linking prompts rebuilt through the application's Wikipedia source,
# from the linking data's caches (offline), against the training prompts
python tests/test_candidates.py equivalence \
    --data         build/full/dev_full.jsonl \
    --search_cache data/go-kgc/annotation/wikipedia_mapping/search_cache.json \
    --descriptions data/go-kgc/kb/entities.json \
    --linking      data/go-kgc/prompts/linking/dev.jsonl
```

Results on dev:

| Check | Result |
|---|---|
| Extraction prompts | 990 of 990 identical, all with their category's schema |
| Linking prompts | 2,502 of 2,502 identical, with the same candidates in the same order |
| Mentions and entity types from the triplets | 2,502 of 2,502 identical |
| Schemas loaded from the ontology files | 53 of 57 categories identical against the original data; the 4 Athlete and SportsTeam categories differed only in `youthclub` / `youthClub`, which the data fix removes (see [Notes](#notes)), so expect 57 of 57 on fixed data. The folders of `data/` hold copies of the same files, so the folder check gives the same |
| Pipeline on the `documents/` folders vs the window-prompt route | identical merged triplets (types, spans, mentions) for the same model answers: 16 documents, 257 triplets, with gold triplets as answers |

`python tests/test_candidates.py bm25 --dictionary data/go-kgc/kb/entities.json
--mentions data/go-kgc/candidates/candidates_dev.jsonl` compares BM25 over a dictionary with Wikipedia
search on the dev gold mentions:

| | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|
| Wikipedia search | 0.899 | 0.980 | 0.987 | 0.990 | 0.993 |
| BM25 over the dictionary | 0.780 | 0.901 | 0.914 | 0.944 | 0.982 |

The dictionary holds every candidate the search returned for these mentions, so BM25
searches a much smaller collection than Wikipedia, and its recall here is optimistic.
The gap at R@10 (the 10 candidates shown) mainly comes from what Wikipedia search has
and the dictionary lacks: redirects as aliases (`LA`, `Israeli`) and popularity.

## Long documents

The model was trained on short texts (88% one sentence, 1 to 3 triples). To measure how
it handles longer text, the dev texts of each category are joined into documents of 10
texts (124 documents): the documents of [Data](#data). There are two ways to run the
model on them, with the same windows and the same prompts, and so the same extraction:

- **through the pipeline**, on the folders of `data/`: also gives linking and RDF, and
  is scored with `evaluate.py --run_dir` (see [Evaluation](#evaluation));
- **with window prompts**, below: fits the inference client directly, and is the route
  for reported extraction scores.

`go_kgc/build_window_prompts.py` cuts the documents into windows and writes one prompt
per window, with the document-level gold (the same as `data/go-kgc/documents/dev/documents_source.jsonl`):

```bash
python -m go_kgc.build_window_prompts --data build/full/dev_full.jsonl --out_dir long_docs --window 2
# run the inference client on long_docs/prompts_w2s1.jsonl (alone in its input folder)
python -m go_kgc.merge_window_predictions --predictions <dir>/prompts_w2s1_predictions.jsonl \
    --windows long_docs/windows_w2s1.jsonl --source long_docs/documents_source.jsonl \
    --output docs_w2s1_predictions.jsonl
python evaluation/evaluate.py --predictions docs_w2s1_predictions.jsonl \
    --source long_docs/documents_source.jsonl --output_dir results/long_docs/w2s1
```

| Output of `build_window_prompts.py` | Content |
|---|---|
| `documents_source.jsonl` | document-level gold: the `--source` for `evaluate.py` |
| `prompts_w<W>s<S>.jsonl` | one prompt per window, for the inference client |
| `windows_w<W>s<S>.jsonl` | window index -> document and offsets |
| `oracle_windows.jsonl` | original sample -> document and offsets, for the reference run |

- **Reference run.** Merge the model's normal dev predictions with
  `--windows long_docs/oracle_windows.jsonl` and score them on the same documents. The
  gap between the window run and this run is what windowing costs. Compare
  long-document scores with the reference run only: they are averaged over 124
  documents.
- **Repeated facts.** Some facts are stated in two texts of one document; the document
  gold keeps them once (1,919 gold triplets, 1,792 after 127 repeats), as the merge does.
  With `--texts_per_doc 0` (one document per category) more facts repeat: 1,669 after
  250 repeats.
- **Checked with gold as predictions:** the reference run recovers all 1,792 gold
  triplets; 2-sentence windows recover all but the 10 from texts longer than two
  sentences.
- **What these documents test.** A category's texts all have the same number of
  triples (the prefix: every `1_Airport` text has 1), and the joined texts are
  unrelated to each other. So they test chunking, merging and the 3-triplet limit, not
  coreference across sentences, which needs real documents.

## Notes

- **`youthclub` → `youthClub`.** The aligned ontologies use `dbo:youthClub`, the DBpedia
  property, but the datapoints used `youthclub` (49 triples: 21 train, 5 dev, 23 test,
  plus the schema of every Athlete and SportsTeam record). The pipeline shows the model
  the ontology's name, and the model answers `youthClub`, although it was trained on
  `youthclub`. Against the old gold that correct answer was scored as a wrong relation
  and an out-of-schema relation (in the first test run: 13 predictions). The data is
  fixed to the ontology's name with `fix_relation_name.py`, which renames the relation
  as a whole word in every field: gold triplets, the `relations` schema, prompts and
  targets (`youth club` in the texts is left alone; each original is kept as
  `<file>.orig`):

  ```bash
  python dataset_construction/5_extraction_prompts/fix_relation_name.py --dry_run build/full build/linked
  python dataset_construction/5_extraction_prompts/fix_relation_name.py build/full build/linked
  ```

  Then rerun `evaluate.py` on the existing pipeline output; no rerun of the pipeline is
  needed. `align_ontology.py` now spells the relation `youthClub`, and the dataset construction
  runs `fix_relation_name.py` on the built data, so the release has `youthClub`
  throughout (the released model's own training prompts used `youthclub`). The loader still resolves `youthclub` to
  `dbo:youthClub`, so models trained on the old data work in the application either way.
- **One schema verbalizer**: `go_kgc/schema_verbalizer.py` builds the schema both for the
  pipeline and for the dataset's extraction prompts; `tests/test_prompts.py` fails on
  every extraction prompt if a change makes them differ from the released prompts.
- **Server context length.** `serve_vllm.sh` starts vLLM with `--max-model-len 10240`,
  while its comment and the inference README say 8,192; keep the two in step.
- **The occurrence rules are fitted to the OSKGC annotation convention.** On other text
  they choose plausibly, but the agreement figures above hold for OSKGC dev. Teaching the
  model to output `occurrence` would remove most of the remaining ambiguity; the
  grounding step already uses an explicit `occurrence` as given.