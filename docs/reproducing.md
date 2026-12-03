# Reproducing the experiments

The README covers using GO-KGC on your own computer. This page has everything else that
reproduces the paper's numbers and the released resources, mostly on a Slurm cluster with
GPUs. All commands run from the repository root, with the dataset in `data/go-kgc/` (README,
"The dataset").

| What | Where it runs | Section |
|---|---|---|
| The pipeline on a whole split with the full-precision model (vLLM) or the GGUFs (llama.cpp) | GPU cluster | [1](#1-the-pipeline-on-a-cluster) |
| Levels 1 and 2 of the evaluation, scoring and the figures | GPU for predictions, CPU for scoring | [2](#2-evaluation) |
| Training, the held-out domain models, quantization | GPU cluster | [3](#3-training) |
| Rebuilding the dataset byte for byte | CPU, about a minute | [4](#4-rebuilding-the-dataset) |
| Changing the prompts | CPU, then training | [5](#5-changing-the-prompts) |

## 1. The pipeline on a cluster

For a whole split of the dataset, each of the 57 categories runs with its own ontology, then
the split is scored. On your own machine, use `scripts/run_split.py` with Ollama (README,
"The pipeline"). On a cluster:

**On a cluster, with vLLM** (the full-precision model; Slurm). Start the model server, then
the pipeline job, which starts when the server starts:

```bash
S=$(sbatch --parsable -t 02:30:00 serving/vllm/serve_vllm.sh FinaPolat/Qwen3-8B-GO-KGC)
sbatch -t 02:00:00 --dependency=after:$S scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test \
    server_registry/server_info_$S.json kg_out/test -- --config configs/pipeline/go-kgc.yaml
# when the pipeline job is done:
scancel $S
```

For the larger models, give `FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1` (one 40 GB GPU) or
`FinaPolat/Qwen3-32B-GO-KGC-sft-joint-epoch1` (two: `sbatch --gpus-per-node=2 --mem=96G ...`);
the server splits the model over the GPUs it gets.

**On a cluster, with llama.cpp** (the GGUF versions, the engine Ollama runs on):

```bash
S=$(sbatch --parsable -t 03:30:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M)
sbatch -t 03:00:00 --dependency=after:$S scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test \
    server_registry/server_info_$S.json kg_out/test_Q4_K_M -- --config configs/pipeline/go-kgc_llamacpp.yaml
```

The graphs go to `kg_out/.../<category>/` (`kg.ttl`, `prov.ttl`, `report.json`, the model's
answers), the scores to `results/test_<model>/report.txt`.

Details:
- [pipeline.md](pipeline.md): every step and option, own-machine runs (with a
  table of settings per hardware), OpenAI models, outputs;
- [llamacpp.md](llamacpp.md): the GGUF server, including the number of parallel
  requests for 14B and 32B models;
- [ollama.md](ollama.md): what the Ollama backend keeps the same as vLLM;
- [configs/README.md](../configs/README.md): the config and model server of every experiment
  in our experiments (GO-KGC, base model, ablations, quantized models, GPT baseline, open KB).

## 2. Evaluation

Three levels, each with the same prompts and decoding for every model:

| Level | Input | What it measures | Run with |
|---|---|---|---|
| 1 Extraction | the 2,101 test texts, one prompt each | triples, typing, anchors, schema compliance | the client job, then `evaluate.py --predictions` |
| 2 Linking | the 5,547 gold test mentions with their real top-10 candidates | the linker alone | the client job, then `evaluate.py --linking_predictions` |
| 3 End to end | the 237 test documents | the whole pipeline: windows, extraction, merging, retrieval, linking, RDF | the pipeline job ([section 1](#1-the-pipeline-on-a-cluster)), which scores itself |

Levels 1 and 2 for a model, with one server for the client job:

```bash
mkdir -p eval_inputs
ln -sf ../data/go-kgc/prompts/extraction/test.jsonl eval_inputs/test_extraction.jsonl
ln -sf ../data/go-kgc/prompts/linking/test.jsonl    eval_inputs/test_linking.jsonl

M=Qwen3-8B-GO-KGC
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
held-out or the in-domain side ([section 3](#3-training)).

To collect every score under `results/` into one table and plot them:

```bash
python scripts/plot_results.py --format pdf     # -> figures/summary.csv, summary.md, *.pdf (needs matplotlib: pip install -e ".[eval]")
python scripts/paper_tables.py                  # -> paper_tables/: the paper's tables (LaTeX, Markdown) and the README's
```

It writes a model comparison on test, the scores by number of training epochs (dev and test),
and in-domain vs out-of-domain per model size; each figure is skipped if its runs are missing.

Details:
- [component_inference.md](component_inference.md): levels 1 and 2, the client,
  OpenAI models;
- [pipeline.md](pipeline.md#evaluation): what each metric measures and the output files;
- [domain_split.md](domain_split.md): scoring the in-domain and held-out sides.

## 3. Training

LoRA fine-tuning of Qwen3 on the dataset's prompts, on Slurm (one A100 for 8B). Settings
are passed with `--export=ALL,...`; every run needs its own `RUN_NAME`, which names its
checkpoints and its Hugging Face repos (`HUB_USER` sets the account).

**The released model** ([Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC),
4 epochs) was trained in three runs, each starting from the previous one's model, and chosen
on the development set (README, "Results"); about 2.2 hours per epoch on one A100:

```bash
U=<your HF user>
# run 1: 1 epoch from Qwen/Qwen3-8B                         -> $U/Qwen3-8B-GO-KGC-sft-joint-epoch1
sbatch --export=ALL,HUB_USER=$U,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint training/run_sft.sh
# run 2: 1 more epoch (2 in all)                              -> $U/Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1
sbatch --export=ALL,HUB_USER=$U,BASE_MODEL=$U/Qwen3-8B-GO-KGC-sft-joint-epoch1,\
RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-plus1 training/run_sft.sh
# run 3: 5 more epochs (3 to 7 in all), each one pushed       -> $U/Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch1..5
sbatch -t 14:00:00 --export=ALL,HUB_USER=$U,EPOCHS=5,BASE_MODEL=$U/Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1,\
RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-plus1-cont training/run_sft.sh
# the released model is run 3's epoch 2 (4 epochs in all); score every epoch as it appears:
sbatch scripts/slurm/watch_and_eval.sh $U/Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 \
    $U/Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch{1..5}
```

Other runs:

```bash
# a new run of your own: joint extraction and linking, 1 epoch, Qwen3-8B (~2 hours)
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
- [training.md](training.md): the data, every setting, several GPUs, restarts,
  hyperparameters, monitoring;
- [domain_split.md](domain_split.md): the in-domain / out-of-domain experiments;
- [quantization.md](quantization.md): the GGUF versions, larger models, the model card.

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

Details: [dataset_construction/README.md](../dataset_construction/README.md) (the stages, what
is reproduced and what is replayed), and one document per stage in
[docs/dataset_construction/](dataset_construction/).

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

Details, including evaluating with the new prompts: [prompts.md](prompts.md).