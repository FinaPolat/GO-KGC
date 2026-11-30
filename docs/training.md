# GO-KGC: SFT training

GO-KGC (Grounded Ontology-based Knowledge Graph Construction from Text) extracts a
knowledge graph from text that conforms to a given ontology. Every entity, relation
and literal is grounded in a textual anchor, every subject and object is typed
with the most specific class in the ontology hierarchy, and every entity is linked to
its Wikipedia page.

This trains one LoRA adapter on a Qwen3 model (8B, 14B or 32B) for two tasks:

- **extraction:** the grounded extraction output (anchors + typed triplets) for a sentence;
- **entity linking:** for one mention, the Wikipedia page ID of the right candidate, or
  exactly `None of the candidates`.

Both tasks are trained together in one run, on one shuffled training set. At the end of
every epoch, the adapter is merged into the base model and pushed to the Hugging Face Hub,
so each epoch can be evaluated separately afterwards.

Prompts and gold completions come from `compile_extraction_prompts.py`
(see `docs/dataset_construction/5_extraction_prompts.md`) and `compile_linking_prompts.py`
(see `docs/dataset_construction/6_linking.md`). The linking training set is sampled with
`sample_linking_train.py`.

## Files

| File | Role |
|---|---|
| `train_sft.py` | Training. Loads the data of one or both tasks, trains the LoRA adapter, reports eval loss per task, and saves and pushes each epoch. Runs on one GPU or, with FSDP, on several. |
| `merge_and_push.py` | Merges one saved adapter into the base model on CPU and pushes the result to the Hub. Started automatically by `train_sft.py`; can also be run by hand. |
| `data.py` | Data loaders: `load_sft_dataset` for training and eval loss (both tasks, one or more files), `load_sanity_dataset` for the generation sanity check. `detect_task` tells the tasks apart by their fields. |
| `parsing.py` | `parse_grounded_output`: parses extraction output into anchors, triplets and a format score (share of emitted triplets that are structurally valid; 0.0 if the output is not valid JSON of the expected shape). `parse_linking_output`, `linking_correct`, `linking_metrics`: the same for linking answers. Used by the sanity check; `evaluation/evaluate.py` parses answers identically. |
| `run_sft.sh` | Slurm job script for one A100 (8B). |
| `run_sft_joint_fsdp.sh` | Slurm job script for any size on 1 to 4 A100s: FSDP with 2 or more GPUs, a single process with 1. Includes a smoke test. |
| `fsdp_4gpu.yaml` | accelerate FSDP config used by `run_sft_joint_fsdp.sh`. Works for 2 or 4 GPUs unchanged. |

The job scripts copy the repository to the node and run the training scripts from its
`training/` folder. The prompts come from the dataset release in `data/go-kgc/prompts/`
(extraction: `extraction/<split>.jsonl`; linking: `linking/train_sampled.jsonl` for
training, `linking/dev.jsonl` or `dev_sampled.jsonl` for validation). The extraction
sanity check needs the gold triplets and anchors, so it reads `build/full/dev_full.jsonl`,
rebuilt by `dataset_construction/` (see its README).

```
go-kgc/
├── training/
│   ├── train_sft.py                       training
│   ├── merge_and_push.py                  per-epoch merge + push
│   ├── data.py                            data loaders
│   ├── parsing.py                         parses model output
│   ├── run_sft.sh                         Slurm job, 1 GPU
│   ├── run_sft_joint_fsdp.sh              Slurm job, 1-4 GPUs
│   └── fsdp_4gpu.yaml                     FSDP config
├── data/go-kgc/prompts/                   the training and validation prompts
└── build/full/dev_full.jsonl              the extraction sanity data
```

`data.py` and `parsing.py` must sit next to `train_sft.py`, and `train_sft.py` starts
`merge_and_push.py` from its own folder.

## Environment

The runs used:

- Python 3.12.12
- torch 2.12.1 (CUDA 13.0 build)
- transformers 5.12.1
- trl 1.6.0 (`assistant_only_loss` needs trl ≥ 0.12)
- peft 0.19.1
- accelerate 1.14.0
- datasets 5.0.0
- huggingface-hub 1.20.1
- tensorboard

They ran on NVIDIA A100-SXM4-40GB GPUs on Snellius (`gpu_a100` partition, up to 4 GPUs and
503 GB RAM per node), with modules `2025`, `CUDA/12.8.0` and `cuDNN/9.10.1.4-CUDA-12.8.0`.

`HF_TOKEN` must be set in the environment, with write access to the target Hub
namespace.

## Data

Each data argument takes one or more files. The rows of all files are combined into one
dataset, which the trainer shuffles, and the task of each file is detected from its fields
(linking rows have `candidates` and `mention_id`). So there is no need to merge or shuffle the
files beforehand.

| Argument | Files | Used for |
|---|---|---|
| `--train_data` | `data/go-kgc/prompts/extraction/train.jsonl` + `data/go-kgc/prompts/linking/train_sampled.jsonl` | training |
| `--val_data` | `data/go-kgc/prompts/extraction/dev.jsonl` + `data/go-kgc/prompts/linking/dev_sampled.jsonl` | eval loss, per task |
| `--sanity_data` | `dev_full.jsonl` + `data/go-kgc/prompts/linking/dev.jsonl` | generation sanity check |

- **Extraction** files hold `index`, `category`, `messages` (system + user turn) and
  `completion` (the gold JSON). The full file can be used in place of a messages file, since it
  contains the same fields. The sanity check needs the full file, for the gold triplets and the
  schema.
- **Linking** files hold `index`, `mention_id`, `messages`, `completion` (the page ID or
  `None of the candidates`), `correct_answer`, `label_type`, `candidates` and more. They have no
  `category`; it is derived from the index (`1_Airport_dev_3` → `1_Airport`). The same file
  serves for eval loss and the sanity check.

For training, the completion is appended to `messages` as the assistant turn. Loss is
computed on the assistant tokens only (`assistant_only_loss=True`). Any `span` keys
are stripped from extraction completions; completions from the compile script have none.
Linking completions are not JSON and are used as they are. Non-ASCII text is kept as written.

### The linking training set

The full linking training file has one prompt per mention, many of them easy (the gold
page is Wikipedia's first search result). `sample_linking_train.py` keeps about 7,000 rows, as
many as the extraction training set, so neither task dominates:

1. every row whose answer is `None of the candidates` (NIL entities and gold pages not
   retrieved);
2. every ambiguous row: the gold page is not the first search result, so the name alone points
   to the wrong page;
3. the rest drawn at random, at most 3 rows per gold entity, so frequent entities like
   countries don't dominate.

Dev and test stay complete, with their real distribution: eval loss and evaluation use
`prompts/linking/dev.jsonl` and `test.jsonl`, never a sample.

### Why one model, trained jointly

Both tasks are trained in the same run rather than one after the other, so training on
linking does not make the model forget extraction. A linking answer is only a few tokens, so
per row it adds far less to the loss than an extraction completion; the sampled linking set
compensates with as many rows as extraction.

## Running

### One GPU (8B)

On Snellius, edit the settings at the top of `training/run_sft.sh` (`BASE_MODEL`, `RUN_NAME`,
`HUB_REPO`, `REPO_DIR`, the data folders, `EPOCHS`, `EVAL_STEPS`) and the wall time, then submit:

```bash
sbatch --export=ALL,TASK=joint training/run_sft.sh
```

The script checks that every data file exists before loading the model.

Directly, the equivalent command is:

```bash
accelerate launch --num_processes=1 --num_machines=1 --mixed_precision=bf16 \
    training/train_sft.py \
    --LLM_model         Qwen/Qwen3-8B \
    --train_data        data/go-kgc/prompts/extraction/train.jsonl data/go-kgc/prompts/linking/train_sampled.jsonl \
    --val_data          data/go-kgc/prompts/extraction/dev.jsonl   data/go-kgc/prompts/linking/dev.jsonl \
    --sanity_data       build/full/dev_full.jsonl                          data/go-kgc/prompts/linking/dev.jsonl \
    --output_dir        sft_checkpoints/Qwen3-8B-GO-KGC-sft-joint \
    --logging_dir       training_logs/Qwen3-8B-GO-KGC-sft-joint \
    --ftuned_model_name Qwen3-8B-GO-KGC-sft-joint \
    --push_to_hub_repo  FinaPolat/Qwen3-8B-GO-KGC-sft-joint \
    --num_train_epochs  1 \
    --resume
```

Use a new `RUN_NAME` for a new kind of run (e.g. joint instead of extraction-only). With an
existing name, `--resume` would continue that run's checkpoints, and the epochs would overwrite
its Hub repos.

For an extraction-only run, pass only the extraction file to each data argument.

### Several GPUs (14B, 32B)

`run_sft_joint_fsdp.sh` takes the model and the number of GPUs at submission:

```bash
BASE_MODEL=Qwen/Qwen3-8B  sbatch --gpus-per-node=1 training/run_sft_joint_fsdp.sh
BASE_MODEL=Qwen/Qwen3-14B sbatch --gpus-per-node=2 training/run_sft_joint_fsdp.sh
BASE_MODEL=Qwen/Qwen3-32B sbatch --gpus-per-node=4 training/run_sft_joint_fsdp.sh
```

| Model | GPUs (A100 40 GB) | Merged model on the Hub |
|---|---|---|
| Qwen3-8B | 1 | ~16 GB |
| Qwen3-14B | 2 (does not fit on 1) | ~30 GB |
| Qwen3-32B | 4 (does not fit on 2) | ~65 GB |

What the script does:

- **Run name** from the model, unless `RUN_NAME` is set: `Qwen3-32B-GO-KGC-sft-joint`, pushed to
  `FinaPolat/Qwen3-32B-GO-KGC-sft-joint-epochN`.
- **Same effective batch on any number of GPUs:** 1 row per GPU, and the gradient accumulation
  steps are computed so that each optimizer step sees `TARGET_BATCH` = 16 rows (1 × 4 GPUs × 4,
  1 × 2 × 8, 1 × 1 × 16), as in the 8B runs (2 × 8 on one GPU).
- **Model downloaded once** into a persistent cache (`HF_CACHE_DIR`, default
  `/scratch-shared/$USER/huggingface`), reused by every later job, resubmission and background
  merge + push. It needs room for the model (~65 GB for 32B).
- **Launch:** with 2 or more GPUs, `accelerate launch --config_file training/fsdp_4gpu.yaml
  --num_processes <GPUs>`; with 1 GPU, a single process as in `training/run_sft.sh`.

**Run the smoke test first.** The FSDP path has been tested in parts, not yet end to end on
GPUs. The smoke test trains Qwen3-0.6B for 2 epochs on a few rows of every file, in minutes:

```bash
SMOKE_TEST=1 sbatch --gpus-per-node=2 -t 00:45:00 training/run_sft_joint_fsdp.sh
```

It should log `FSDP enabled on 2 processes`, save `epoch_adapters/epoch-1` and `epoch-2`, and
push both, privately, to `FinaPolat/<run name>-smoke-epochN`. Then submit the real run.

With FSDP (`train_sft.py` detects several processes through accelerate):

- the model is loaded without `device_map`; FSDP splits weights, gradients and optimizer
  state over the GPUs (`FULL_SHARD`), and only process 0 reads the weights into CPU RAM;
- the LoRA layers get their own FSDP units (PEFT's `fsdp_auto_wrap_policy`);
- gradient checkpointing is non-reentrant, as FSDP with LoRA requires;
- step checkpoints are sharded and contain only the adapter and optimizer state;
- each epoch adapter is gathered from all processes and written by process 0, which then
  starts the merge + push;
- the generation sanity check is skipped (generating with a sharded model is very slow); the
  per-task eval losses remain, and the rendered training examples are still printed.

If a model does not fit, set `fsdp_offload_params: true` in `fsdp_4gpu.yaml` (much slower).

## What happens during a run

1. **Startup.** The script prints all arguments, the token-length distribution of every
   data file, and the number of rows per task in train and eval. With `--sanity_check_n` above
   0 (default 2), it also prints the first training examples exactly as tokenized, with a
   warning for any that exceed `--max_length`, and generates on two dev examples of each task
   before training starts.
2. **Training.** Every 50 steps it writes the training loss and a step checkpoint, used
   only to resume after a time-out. The 3 most recent step checkpoints are kept.
3. **End of each epoch** (and every `--eval_steps` steps, if set, for the eval loss and the
   sanity check).
   - The adapter and tokenizer are saved to `<output_dir>/epoch_adapters/epoch-N`,
     with the trainer log up to that point. These folders are never auto-deleted.
   - `merge_and_push.py` starts in the background. It loads the base model on CPU,
     merges the adapter and pushes the merged model to the Hub. The GPU keeps training
     meanwhile, and only one push runs at a time. Output goes to
     `epoch_adapters/epoch-N_push.log`, and a successful push writes
     `epoch_adapters/epoch-N/pushed.json`. `--blocking_push` waits for it instead.
   - Eval loss on `--val_data` is computed and logged for each task separately.
   - The sanity check generates on two dev examples of each task again.
4. **End of training.** The script waits for the last push to finish, then prints the
   list of epoch repos.

The merged models go to `FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1`, `-epoch2`, and so on (the
default `--hub_layout repo`). With `--hub_layout revision` there is a single repo
`FinaPolat/Qwen3-8B-GO-KGC-sft-joint` with branches `epoch-1`, `epoch-2`, and so on.
`--hub_private` creates the repos as private.

## Restarts and failed pushes

- **Time-outs.** If a job hits its time limit, submit it again unchanged. `--resume`
  continues from the latest step checkpoint in `--output_dir` (it starts fresh if
  there is none). Any epoch adapter without a `pushed.json` marker is pushed again
  before training resumes. With FSDP, resubmit with the same number of GPUs: the step
  checkpoints are sharded per GPU.
- **Failed pushes.** A failed push prints a warning, and training continues. Re-run it
  by hand with:

  ```bash
  python training/merge_and_push.py \
      --base_model  Qwen/Qwen3-8B \
      --adapter_dir sft_checkpoints/Qwen3-8B-GO-KGC-sft-joint/epoch_adapters/epoch-3 \
      --repo        FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch3
  ```

  `--base_model` must be the same model the adapter was trained on (`--LLM_model`). Merging
  32B on CPU needs at least 65 GB of RAM (a Snellius GPU node has 503 GB).

## Hyperparameters

| Setting | Value | Argument |
|---|---|---|
| Base model | Qwen/Qwen3-8B, -14B or -32B, bf16, thinking disabled | `--LLM_model` |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | `--lora_r`, `--lora_alpha` |
| LoRA target modules | q, k, v, o, gate, up and down projections | fixed |
| Epochs | set by `EPOCHS` in the job scripts (currently 1) | `--num_train_epochs` |
| Batch size | 16 rows per optimizer step: 2 per device × 8 accumulation on one GPU (`training/run_sft.sh`); 1 per device × GPUs × computed accumulation (`run_sft_joint_fsdp.sh`) | `--per_device_train_batch_size`, `--gradient_accumulation_steps` |
| Eval batch size | same as the train batch size | `--per_device_eval_batch_size` |
| Learning rate | 1e-4, cosine schedule over all epochs, 3% warmup | `--learning_rate` |
| Max sequence length | 8,000 tokens (prompt + completion) | `--max_length` |
| Packing | off | fixed |
| Precision | bf16, gradient checkpointing | fixed |
| Loss | assistant tokens only | fixed |
| Logging / step checkpoints | every 50 steps, keep 3 | `--save_steps` |
| Eval loss and sanity check | once per epoch, or every N steps | `--eval_steps` |

The cosine schedule covers the whole run, so epoch N's checkpoint was trained at a
learning rate that depends on the total number of epochs. To reproduce a given epoch,
use the same `--num_train_epochs`.

## Monitoring

TensorBoard logs are written to `--logging_dir`:

```bash
tensorboard --logdir training_logs/Qwen3-8B-GO-KGC-sft-joint
```

They contain:

| Scalar | Meaning |
|---|---|
| `train/loss`, `train/learning_rate`, `train/mean_token_accuracy` | Training, over the mixed batches of both tasks. |
| `eval/extraction_loss`, `eval/linking_loss` | Eval loss per task on the complete dev sets. |
| `eval/extraction_mean_token_accuracy`, `eval/linking_mean_token_accuracy`, ... | TRL's token accuracy and entropy, per task. |
| `sanity/format_score_exN`, `sanity/n_triplets_exN` | Extraction sanity check. |
| `sanity/linking_format_score_exN`, `sanity/linking_correct_exN` | Linking sanity check: 1.0 for an exact page ID or `None of the candidates`, 0.5 for an answer recovered from other text, 0.0 for none or an ID not among the candidates; and whether the answer is correct. |

The training loss can't be split by task, since every batch mixes both; watch the two eval
losses instead. With a single task, the eval loss stays `eval/loss`. The full sanity-check
generations, next to the gold triplets or the correct answer, are under `sanity/samples`.

## Timing

On one A100 with the previous, extraction-only data (4,357 training rows, prompts ~1,600
tokens on average), one epoch of 8B took about 72 minutes, and one merge + push about 5 minutes.
Scale this by your training-set size.

The joint runs have not been timed yet. Joint training has about twice the rows (~7,000
extraction + ~7,000 sampled linking), but linking prompts are shorter, so expect roughly
1.5 to 2 times the extraction-only time per epoch for the same amount of extraction data. The
wall times in the job scripts (4 hours for 8B on one GPU, 12 hours for the FSDP script) are
estimates; check the first epoch's duration in the log and adjust.

## After training

Generate on the full dev and test sets with each epoch's merged model, then evaluate in the
evaluation folder:

- extraction with `evaluation/evaluate.py`;
- entity linking with `evaluation/evaluate.py`, on `prompts/linking/dev.jsonl` and
  `test.jsonl` (all mentions, not the sample).

Choose the epoch on dev only, then report its test numbers. The chosen checkpoint is the
`--LLM_model` for the GRPO "with SFT warm-start" arm.