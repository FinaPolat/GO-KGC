# GO-KGC

**Grounded, ontology-based knowledge graph construction with small, locally deployable
language models.**

GO-KGC builds an RDF knowledge graph from text under a given ontology, using one fine-tuned
8B model (Qwen3-8B) that runs locally, on a GPU server or, quantized to 4 bits, on a laptop
without a GPU.
- **Extraction:** the model extracts triples whose subject, relation and object are each
  grounded in a text span, typed by the most specific class of the target ontology.
- **Linking:** the same model links the entity mentions, including pronouns and other
  coreferent phrases, to Wikipedia/Wikidata or to your own knowledge base.
- **Provenance:** every triple in the output graph traces back to the words and the
  sentence it was read from (NIF 2.0 and PROV-O).

| Resource | Where | Licence |
|---|---|---|
| Pipeline, apps, evaluation, training, dataset construction (this repository) | [https://github.com/FinaPolat/GO-KGC](https://github.com/FinaPolat/GO-KGC) | Apache-2.0 |
| GO-KGC dataset: 10,171 texts with grounded triples, DBpedia-aligned ontologies, entity links, KB, prompts, annotation record | Zenodo, [10.5281/zenodo.24691470](https://doi.org/10.5281/zenodo.24691470); a copy on Hugging Face, [FinaPolat/GO-KGC](https://huggingface.co/datasets/FinaPolat/GO-KGC), with a dataset viewer | CC BY-NC-SA 4.0 (Wikipedia text CC BY-SA 4.0) |
| Model, full precision | [FinaPolat/Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC) (4 epochs; see [Results](#results)) | see the model card |
| Model, GGUF (Q8_0, Q6_K, Q4_K_M) | [FinaPolat/Qwen3-8B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf), of the same model; used by the apps | see the model card |

**Contents:**
[Results](#results) ·
[1. Quick installation](#1-quick-installation) ·
[2. The apps](#2-the-apps) ·
[3. The pipeline with a model server](#3-the-pipeline-with-a-model-server) ·
[4. Rebuilding the dataset](#4-rebuilding-the-dataset) ·
[5. Changing the prompts](#5-changing-the-prompts) ·
[6. Training](#6-training) ·
[7. Evaluation](#7-evaluation)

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
had the best end-to-end linking F1 and a triple F1 within 0.1 of the best; it is published as
[Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC).

| Training epochs | Dev triple F1 | Dev linking F1 | Test triple F1 | Test typing F1 | Test structural similarity | Test anchor F1 | Test schema conformance | Test linking F1 |
|---|---|---|---|---|---|---|---|---|
| 2 | 88.1 | 87.8 | 86.5 | 91.6 | 66.3 | 83.8 | 95.8 | 86.6 |
| 3 | 89.5 | 87.8 | 88.4 | 92.1 | **68.1** | **84.3** | **96.6** | 86.6 |
| **4 (Qwen3-8B-GO-KGC)** | 89.5 | **89.4** | 88.1 | **92.5** | **68.1** | 84.1 | 96.4 | **87.4** |
| 5 | **89.6** | 88.8 | 88.3 | 91.5 | 66.6 | 83.6 | 96.2 | 87.1 |
| 6 | 89.2 | 88.9 | **88.9** | 92.3 | 67.0 | 83.5 | 96.2 | 87.1 |
| 7 | 88.6 | 88.7 | 88.1 | 91.7 | 66.5 | 83.3 | 95.6 | 86.9 |

- **Triple F1:** a predicted triple counts when subject, relation and object all match a gold
  triple exactly.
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
experiments; [section 7](#7-evaluation) shows how to score them and plot the results.

## 1. Quick installation

The pipeline and the apps need no GPU: they talk to a model server over HTTP. Locally that
is [Ollama](https://ollama.com/download) (CPU or any GPU); on a GPU server, vLLM or
llama.cpp. With Python 3.10 or later:

```bash
git clone https://github.com/FinaPolat/GO-KGC GO-KGC && cd GO-KGC
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[app,eval]"                           # the pipeline, the apps and the evaluation
python -m nltk.downloader punkt_tab
```

`pip install -e .` installs the pipeline alone; `".[app]"` adds the browser apps, `".[eval]"`
the evaluation. Training, vLLM and quantization have their own GPU environments:
[docs/installation.md](docs/installation.md) lists what each use needs, with the memory each
model version takes.

### The dataset

The experiments, training, evaluation and the dataset rebuild read the dataset from
`data/go-kgc/` in the repository folder. The apps and the demo run without it.

**1. Download** the dataset into `data/go-kgc/`, from Zenodo or from Hugging Face; the files
are the same.

*From Zenodo*, [10.5281/zenodo.24691470](https://doi.org/10.5281/zenodo.24691470), the
`GO-KGC-dataset-v1.0.zip` (97 MB), in the browser or with `wget`. The zip holds one folder,
`GO-KGC-dataset-v1.0/`, which becomes `data/go-kgc/`:

```bash
wget -O GO-KGC-dataset-v1.0.zip "https://zenodo.org/records/24691470/files/GO-KGC-dataset-v1.0.zip?download=1"
unzip -q GO-KGC-dataset-v1.0.zip
mkdir -p data && mv GO-KGC-dataset-v1.0 data/go-kgc
```

*Or from Hugging Face*, [FinaPolat/GO-KGC](https://huggingface.co/datasets/FinaPolat/GO-KGC)
(667 MB unpacked):

```bash
huggingface-cli download FinaPolat/GO-KGC --repo-type dataset --local-dir data/go-kgc
```

**2. Check that it is complete.** The Hugging Face copy has its own `README.md` (the dataset
card with the Hub metadata), so leave that one file out of the check there:

```bash
(cd data/go-kgc && sha256sum -c SHA256SUMS --quiet) && echo "dataset complete"          # Zenodo
(cd data/go-kgc && grep -v '  README.md$' SHA256SUMS | sha256sum -c --quiet) && echo "dataset complete"   # Hugging Face
```

To only look at the data, the dataset viewer on Hugging Face shows the texts, the documents,
the prompts and the candidates, and `datasets` loads them:
`load_dataset("FinaPolat/GO-KGC", "texts")`.

If the data lives elsewhere (e.g. on a scratch disk), a link works too:
`mkdir -p data && ln -s /path/to/GO-KGC-dataset-v1.0 data/go-kgc`.

**3. Only to rebuild the dataset** (section 4): the DBpedia ontology, which is not
redistributed, goes next to it:

```bash
wget -O data/dbo.ttl https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl
```

The repository then looks like this (`data/` and `build/` are in `.gitignore`):

```
GO-KGC/
├── go_kgc/  apps/  configs/  docs/  training/  evaluation/  ...
├── data/
│   ├── go-kgc/                 the dataset
│   │   ├── README.md           the dataset card: contents, format, licences
│   │   ├── data/               train / dev / test.jsonl: texts, ontology, grounded triples, entities
│   │   ├── documents/          dev/, test/, train/: the pipeline's input documents and ontologies
│   │   ├── ontology/           classes/, relations/ (DBpedia-aligned), alignments/, hierarchy.xml
│   │   ├── prompts/            extraction/ and linking/ training and evaluation prompts
│   │   ├── kb/entities.json    the closed knowledge base
│   │   ├── candidates/         the top-50 linking candidates per mention
│   │   ├── annotation/         the stored LLM, Wikipedia and human steps
│   │   ├── sources/oskgc/      the OSKGC sources (CC BY-NC-SA 4.0)
│   │   └── reports/  SHA256SUMS  MANIFEST.json  croissant.json  CITATION.cff  LICENSE
│   └── dbo.ttl                 only for the rebuild
└── build/                      written by the rebuild (section 4)
```

All commands below run from the repository root.

**Explore the system with the demo first.** With Ollama running, start it and open the
address it prints (e.g. http://127.0.0.1:7860):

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

## 2. The apps

Three ways to use the model on your own computer, with Ollama running. The 4-bit model
(5 GB) is downloaded on first use. The repository has a small example in `examples/`: two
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

Other versions of the model: `--quant Q8_0` or `--quant Q6_K`; any Ollama model:
`--model <name>`. To link to Wikipedia instead of a local KB: `--kb wikipedia`; your own
entities: [docs/local_kb.md](docs/local_kb.md).

Details: [docs/apps.md](docs/apps.md): installing Ollama, managing the models
(`ollama pull/list/rm`), every option of the three apps, the demo's chat and provenance
view, and troubleshooting.

## 3. The pipeline with a model server

`go-kgc run` is the pipeline the apps and the experiments use. It runs on documents and an
ontology, with the settings of a config file:

```bash
go-kgc run my_docs/ --ontology my_ontology.ttl --config configs/pipeline/go-kgc_ollama.yaml --out_dir my_kg
go-kgc run --help
```

For a whole split of the dataset (each of the 57 categories with its own ontology, then
scored), there are three setups.

**On your own machine, with Ollama** (CPU, laptop GPU or a large GPU; no cluster):

```bash
python scripts/run_split.py data/go-kgc/documents/test --config configs/pipeline/go-kgc_ollama.yaml
python scripts/run_split.py data/go-kgc/documents/dev --config configs/pipeline/go-kgc_ollama.yaml \
    --categories 1_Airport 2_Airport -- --concurrency 1                       # a first try on a CPU
```

**On a cluster, with vLLM** (the full-precision model; Slurm). Start the model server, then
the pipeline job, which starts when the server starts:

```bash
S=$(sbatch --parsable -t 02:30:00 serving/vllm/serve_vllm.sh FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1)
sbatch -t 02:00:00 --dependency=after:$S scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test \
    server_registry/server_info_$S.json kg_out/test -- --config configs/pipeline/go-kgc.yaml
# when the pipeline job is done:
scancel $S
```

**On a cluster, with llama.cpp** (the GGUF versions, the engine Ollama runs on):

```bash
S=$(sbatch --parsable -t 03:30:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M)
sbatch -t 03:00:00 --dependency=after:$S scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test \
    server_registry/server_info_$S.json kg_out/test_Q4_K_M -- --config configs/pipeline/go-kgc_llamacpp.yaml
```

The graphs go to `kg_out/.../<category>/` (`kg.ttl`, `prov.ttl`, `report.json`, the model's
answers), the scores to `results/test_<model>/report.txt`.

Details:
- [docs/pipeline.md](docs/pipeline.md): every step and option, own-machine runs (with a
  table of settings per hardware), OpenAI models, outputs;
- [docs/llamacpp.md](docs/llamacpp.md): the GGUF server, including the number of parallel
  requests for 14B and 32B models;
- [docs/ollama.md](docs/ollama.md): what the Ollama backend keeps the same as vLLM;
- [configs/README.md](configs/README.md): the config and model server of every experiment
  in our experiments (GO-KGC, base model, ablations, quantized models, GPT baseline, open KB).

## 4. Rebuilding the dataset

The GO-KGC dataset adapts the OSKGC benchmark:
- its 57 ontologies are aligned to DBpedia;
- 4,027 gold entity links are corrected and 901 recovered;
- every subject, relation and object of the 19,763 triples is grounded in a text span;
- every entity is linked to DBpedia, Wikipedia and Wikidata per mention.

`dataset_construction/` holds the scripts that built it, stage by stage. The release
contains every input except the DBpedia ontology, which is not redistributed. One command
reruns every offline stage and checks that each of the 1,940 files equals the released one
byte for byte:

```bash
wget -O data/dbo.ttl https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl
python dataset_construction/7_release/assemble_release.py \
    --release data/go-kgc --dbpedia data/dbo.ttl --out build/release
# last line: ok  all 1940 files equal those of data/go-kgc
```

It runs on a CPU in about a minute. The rebuilt files (aligned ontologies, checked
datapoints, anchors, prompts, linked data) are in `build/`; the stages that needed an LLM,
Wikipedia or a person are replayed from the stored outputs in the release. To make your own
version, change a stage's inputs (e.g. the correction lists or review decisions) and run the
same command: the comparison lists the files that changed.

Details: [dataset_construction/README.md](dataset_construction/README.md) (the stages, what
is reproduced and what is replayed), and one document per stage in
[docs/dataset_construction/](docs/dataset_construction/).

## 5. Changing the prompts

The model is trained on exact prompts, and the pipeline sends the same ones. A prompt change
is: edit the templates, check, rebuild the prompt files, train, evaluate.

```bash
# 1. edit SYSTEM_PROMPT / EXTRACTION_TEMPLATE / LINKING_TEMPLATE in go_kgc/prompts.py and the
#    same text in dataset_construction/5_extraction_prompts/compile_extraction_prompts.py and
#    dataset_construction/6_linking/compile_linking_prompts.py; then check they agree:
python tests/test_prompts.py --data build/full/dev_full.jsonl

# 2. rebuild every prompt file (needs build/ from section 4); lists the files that changed
bash scripts/rebuild_prompts.sh build/prompts/v2

# 3. train on them
sbatch --export=ALL,PROMPT_DIR=build/prompts/v2,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-prompts-v2 training/run_sft.sh
```

With unchanged templates, `rebuild_prompts.sh` reproduces the release's prompt files
exactly. The released models expect the original prompts, so keep a changed version on a
branch of its own.

Details, including evaluating with the new prompts: [docs/prompts.md](docs/prompts.md).

## 6. Training

LoRA fine-tuning of Qwen3 on the dataset's prompts, on Slurm (one A100 for 8B). Settings
are passed with `--export=ALL,...`; every run needs its own `RUN_NAME`, which names its
checkpoints and its Hugging Face repos (`HUB_USER` sets the account):

```bash
# the released model's setup: joint extraction and linking, 1 epoch, Qwen3-8B (~2 hours)
sbatch --export=ALL,HUB_USER=<your HF user>,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-v2 training/run_sft.sh

# the ablation: extraction only, linking only
sbatch --export=ALL,HUB_USER=<your HF user>,TASK=extraction,RUN_NAME=Qwen3-8B-GO-KGC-sft-extraction-v2 training/run_sft.sh
sbatch --export=ALL,HUB_USER=<your HF user>,TASK=linking,RUN_NAME=Qwen3-8B-GO-KGC-sft-linking-v2 training/run_sft.sh

# larger models over several GPUs (FSDP): run the smoke test first, then the real run
sbatch --gpus-per-node=2 -t 00:20:00 --export=ALL,SMOKE_TEST=1 training/run_sft_joint_fsdp.sh
sbatch --gpus-per-node=2 -t 06:00:00 --export=ALL,HUB_USER=<your HF user>,BASE_MODEL=Qwen/Qwen3-14B,\
RUN_NAME=Qwen3-14B-GO-KGC-sft-joint,L_VAL=data/go-kgc/prompts/linking/dev_sampled.jsonl training/run_sft_joint_fsdp.sh

# in-domain / out-of-domain: leave out the WebNLG+ 2020 unseen categories (Film, MusicalWork, Scientist)
sbatch --export=ALL,HUB_USER=<your HF user>,HOLD_OUT=webnlg2020,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020 \
    training/run_sft.sh

# quantize a trained model to GGUF (Q8_0, Q6_K, Q4_K_M) and publish it, with an Ollama template
sbatch --export=ALL,HF_MODEL=<your HF user>/Qwen3-8B-GO-KGC-sft-joint-v2-epoch1 quantization/quantize_gguf.sh
```

The merged model of each epoch is pushed to `<HF user>/<RUN_NAME>-epochN`. A job that times
out continues from its last checkpoint when submitted again unchanged. A job stops before
training if the Hub repo it would push to already exists.

Details:
- [docs/training.md](docs/training.md): the data, every setting, several GPUs, restarts,
  hyperparameters, monitoring;
- [docs/domain_split.md](docs/domain_split.md): the in-domain / out-of-domain experiments;
- [docs/quantization.md](docs/quantization.md): the GGUF versions, larger models, the model card.

## 7. Evaluation

Three levels, each with the same prompts and decoding for every model:

| Level | Input | What it measures | Run with |
|---|---|---|---|
| 1 Extraction | the 2,101 test texts, one prompt each | triples, typing, anchors, schema compliance | the client job, then `evaluate.py --predictions` |
| 2 Linking | the 5,547 gold test mentions with their real top-10 candidates | the linker alone | the client job, then `evaluate.py --linking_predictions` |
| 3 End to end | the 237 test documents | the whole pipeline: windows, extraction, merging, retrieval, linking, RDF | the pipeline job (section 3), which scores itself |

Levels 1 and 2 for a model, with one server for the client job:

```bash
mkdir -p eval_inputs
ln -sf ../data/go-kgc/prompts/extraction/test.jsonl eval_inputs/test_extraction.jsonl
ln -sf ../data/go-kgc/prompts/linking/test.jsonl    eval_inputs/test_linking.jsonl

M=Qwen3-8B-GO-KGC-sft-joint-epoch1
S=$(sbatch --parsable -t 02:30:00 serving/vllm/serve_vllm.sh FinaPolat/$M)
sbatch -t 02:00:00 --dependency=after:$S evaluation/component/batch_client_inference.sh \
    eval_inputs predictions/$M server_registry/server_info_$S.json

# once it is done (CPU, a few minutes):
python evaluation/evaluate.py --predictions predictions/$M/test_extraction_predictions.jsonl \
    --source data/go-kgc/data/test.jsonl --hierarchy_xml data/go-kgc/ontology/hierarchy.xml \
    --output_dir results/$M/test_extraction
python evaluation/evaluate.py --linking_predictions predictions/$M/test_linking_predictions.jsonl \
    --linking_gold data/go-kgc/prompts/linking/test.jsonl --output_dir results/$M/test_linking
```

A pipeline run (level 3) can be scored again at any time:

```bash
python evaluation/evaluate.py --run_dir kg_out/test --source data/go-kgc/documents/test/documents_source.jsonl \
    --hierarchy_xml data/go-kgc/ontology/hierarchy.xml --output_dir results/test_pipeline
```

Each `report.txt` has the scores and an error analysis with examples; `scores.json` has every
number, per domain too. `--domains webnlg2020` / `--exclude_domains webnlg2020` score only the
held-out or the in-domain side (section 6).

To collect every score under `results/` into one table and plot them:

```bash
python scripts/plot_results.py --format pdf     # -> figures/summary.csv, summary.md, *.pdf
```

It writes a model comparison on test, the scores by number of training epochs (dev and test),
and in-domain vs out-of-domain per model size; each figure is skipped if its runs are missing.

Details:
- [docs/component_inference.md](docs/component_inference.md): levels 1 and 2, the client,
  OpenAI models;
- [docs/pipeline.md](docs/pipeline.md#evaluation): what each metric measures and the output files;
- [docs/domain_split.md](docs/domain_split.md): scoring the in-domain and held-out sides.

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
scripts/               run_split.py (a split on your own machine), rebuild_prompts.sh,
                       prepare_data.py; slurm/ (pipeline jobs)
tests/                 CPU tests (no GPU, model or network)
examples/              a small document set, ontology and knowledge base
docs/                  the detailed documentation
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