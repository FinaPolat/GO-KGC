# GGUF quantization (after training)

Turns a trained GO-KGC model into GGUF files for Ollama and llama.cpp, and publishes them
on Hugging Face (`FinaPolat/Qwen3-8B-GO-KGC-joint-gguf`). The GO-KGC app pulls them from
there. This step is independent of the app: these files need nothing else from the
repository.

```
training/gguf/
├── quantization/quantize_gguf.sh   Slurm job: build, push, card
├── quantization/gguf_tools.py      tokenizer fix, chat-template check, calibration text, repo files, upload
└── README_gguf.md     this file
```

## Run

Edit the settings block at the top of `quantization/quantize_gguf.sh` first, then submit from the repository root.

**A model that is already on Hugging Face** (the default, `HF_MODEL` =
`FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1`). Build first, publish once the files look
right:

```bash
sbatch --export=ALL,STAGES=build quantization/quantize_gguf.sh
sbatch --export=ALL,STAGES=push -t 00:45:00 quantization/quantize_gguf.sh
```

**Another model** (e.g. one you trained): pass it with `--export`; the file names and the
repo follow from its name, so the released GGUFs are never touched:

```bash
sbatch --export=ALL,HF_MODEL=FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1 quantization/quantize_gguf.sh
# -> Qwen3-14B-GO-KGC-joint-{Q8_0,Q6_K,Q4_K_M}.gguf in FinaPolat/Qwen3-14B-GO-KGC-joint-gguf
```

| Model (`HF_MODEL`) | Files (`NAME`) | Repo (`GGUF_REPO`) |
|---|---|---|
| `FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1` (first release; kept under the tag `epoch1`) | `Qwen3-8B-GO-KGC-joint-*.gguf` | `FinaPolat/Qwen3-8B-GO-KGC-joint-gguf` |
| `FinaPolat/Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1` | `Qwen3-8B-GO-KGC-joint-plus1-*.gguf` | `FinaPolat/Qwen3-8B-GO-KGC-joint-plus1-gguf` |
| `FinaPolat/Qwen3-14B-GO-KGC-sft-joint-2ep-epoch2` | `Qwen3-14B-GO-KGC-joint-2ep-epoch2-*.gguf` | `FinaPolat/Qwen3-14B-GO-KGC-joint-2ep-epoch2-gguf` |

(`-sft` and `-epoch1` are dropped; other epochs keep their `-epochN`.) If the repo already
has GGUF files of that name, the job stops before doing any work, unless it resumes its own
upload or `ALLOW_OVERWRITE=1` is set.

The published 8B GGUFs are of the 4-epoch model `FinaPolat/Qwen3-8B-GO-KGC`, built into the
first release's repo and file names, so the apps' Ollama names did not change:

```bash
huggingface-cli tag FinaPolat/Qwen3-8B-GO-KGC-joint-gguf epoch1     # keep the earlier files
sbatch --export=ALL,HF_MODEL=FinaPolat/Qwen3-8B-GO-KGC,NAME=Qwen3-8B-GO-KGC-joint,\
GGUF_REPO=FinaPolat/Qwen3-8B-GO-KGC-joint-gguf,ALLOW_OVERWRITE=1 quantization/quantize_gguf.sh
```

**Larger models.** Give the job more time, and for 32B two GPUs, since the importance
matrix is computed on the bf16 model (~30 GB for 14B, ~65 GB for 32B):

```bash
sbatch -t 03:00:00 --export=ALL,HF_MODEL=FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1 quantization/quantize_gguf.sh
sbatch -t 06:00:00 --gpus-per-node=2 --export=ALL,HF_MODEL=FinaPolat/Qwen3-32B-GO-KGC-sft-joint-epoch1 quantization/quantize_gguf.sh
```

`WORK` then needs about 80 GB (14B) or 200 GB (32B) of scratch space.
Each model gets its own `WORK` folder.

**Right after training**, as an extra step:

```bash
TRAIN=$(sbatch --parsable --export=ALL,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-plus1 training/run_sft.sh)
sbatch --dependency=afterok:$TRAIN --export=ALL,HF_MODEL=FinaPolat/Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1 \
    quantization/quantize_gguf.sh
```

With `afterok`, the job only starts if training succeeded. It downloads the model from
the Hub, so the training job's push must have finished; your training job waits for its
background pushes, so this holds.

**Follow it** with `squeue -u $USER` and `tail -f slurm-<JOB_ID>.out`.

**Time-outs**: resubmit the same command. The download, bf16 GGUF, importance matrix,
finished versions and llama.cpp build are kept in `WORK` and skipped. A file cut off
mid-write is redone, and the upload resumes.

## Stages (`STAGES`, default `build push`)

| Stage | What it does |
|---|---|
| `build` | the steps below; the versions end up in `$WORK/upload` |
| `push` | writes `template` (Ollama chat template), `params` (greedy decoding, `num_ctx` 10240) and the model card next to the GGUFs, then uploads them all (resumable) |
| `card` | only the model card again, e.g. with scores: `sbatch --export=ALL,EVAL_TABLE=<table.md>,STAGES=card ...` |

`build`, in order (the log lines to look for in brackets):

1. **Download** `HF_MODEL` into `$WORK/hf_model`. A LoRA adapter is first merged into its
   base model.
2. **Tokenizer fix** for a model saved with transformers 5 (see
   [Troubleshooting](#troubleshooting)). This happens on the downloaded copy only.
   [`tokenizer_config.json: extra_special_tokens (transformers 5 list of N) -> additional_special_tokens`,
   or `nothing to fix`]
3. **Chat-template check**: the app sends prompts in Qwen3's chat format with thinking
   off, as in training and in the vLLM runs, so the model must use exactly that template.
   [`OK: the model's chat template is Qwen3's with thinking off`]. The job stops otherwise,
   with one of two messages: `the model's chat template is not Qwen3's` (it differs), or
   `could not check the chat template` (the tokenizer didn't load; the error is above it).
4. **llama.cpp**: cloned and built once, for the A100, into
   `/scratch-shared/$USER/gokgc_gguf/llama.cpp`. [`== building llama.cpp (CUDA ON)`]. Its
   commit is recorded in `$WORK/llama_cpp_commit.txt`.
5. **bf16 GGUF**: lossless from the bf16 weights, about 16 GB. [`== converting to GGUF (bf16)`]
6. **Importance matrix** from the training prompts and answers.
   [`<file>: 150 of N rows (150 with their answer)` per file, then `== computing the importance matrix`]
7. **The versions** `Q8_0`, `Q6_K`, `Q4_K_M`. [`== Q8_0` ..., then a listing of the three `.gguf` files]

## Settings

At the top of `quantization/quantize_gguf.sh`; `HF_MODEL`, `NAME`, `GGUF_REPO`, `STAGES`,
`EVAL_TABLE` and `ALLOW_OVERWRITE` can also be set at submission
(`sbatch --export=ALL,HF_MODEL=...,STAGES=... quantization/quantize_gguf.sh`).

| Setting | Default | |
|---|---|---|
| `HF_MODEL` | `FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1` | the model to convert: a Hub repo or a local folder |
| `NAME` | from `HF_MODEL` (`Qwen3-8B-GO-KGC-joint`) | the file names: `<NAME>-<QUANT>.gguf` |
| `GGUF_REPO` | `<HF user>/<NAME>-gguf` (`FinaPolat/Qwen3-8B-GO-KGC-joint-gguf`) | where the versions are published |
| `QUANTS` | `Q8_0 Q6_K Q4_K_M` | the versions; files are named `<NAME>-<QUANT>.gguf` |
| `CALIB_FILES` | `data/go-kgc/prompts/extraction/train.jsonl`, `data/go-kgc/prompts/linking/train.jsonl` | training prompts for the importance matrix |
| `CALIB_PER_FILE`, `CHUNKS` | 150, 400 | rows sampled per file; imatrix chunks of 512 tokens |
| `WORK` | `/scratch-shared/$USER/gokgc_gguf/<model name>` | about 40 GB: download, bf16 GGUF, versions |
| `PRIVATE` | 0 | 1: private repo, so users need access to pull it |

- **The importance matrix** measures which weights GO-KGC's own prompts use, so the
  K-quants (`Q6_K`, `Q4_K_M`) keep those more precisely; `Q8_0` doesn't use it. The
  calibration text is 150 sampled rows per file, each written exactly as the model sees
  it (Qwen3 format, thinking off) with its gold answer. Missing files are skipped with a
  warning; with none, the versions are made without a matrix.
- **Modules**: `2025`, `CUDA/12.8.0` (for `nvcc`) and `CMake/3.31.3-GCCcore-14.2.0`. The
  CMake module is from the same toolchain and brings GCC 14.2, which CUDA 12.8 supports.
- **Python environment**: `~/.gokgc_gguf`, created with uv on the first run and kept
  separate from the training environment. llama.cpp's converter installs its own pinned
  torch and transformers versions there (transformers 4.x), which would otherwise change
  the training environment.
- **Hugging Face token**: the job reads it from `~/.cache/huggingface/token` (from
  `hf auth login`). `push` and `card` need write access to `FinaPolat`.

## Troubleshooting

- **`AttributeError: 'list' object has no attribute 'keys'`** while loading the
  tokenizer: the model was saved with transformers 5, which writes `extra_special_tokens`
  in `tokenizer_config.json` as a list. The transformers 4.x that llama.cpp's converter
  installs expects a dict. A first run can pass this point and a second run fail. That's
  because the environment starts with transformers 5 and is downgraded to 4.x when the
  converter's requirements are installed, later in the same run. `build` now rewrites the
  field in its downloaded copy as `additional_special_tokens` (the same special tokens).
  It keeps the original as `tokenizer_config.json.orig`. For a local folder given as
  `HF_MODEL`, the folder is not changed; copy it first, or run
  `python quantization/gguf_tools.py fix-tokenizer <copy>`.
- **The conversion fails** (`== converting to GGUF (bf16)`): transformers 5 also changed
  some fields in `config.json`, e.g. how the rotary-embedding (RoPE) settings are stored.
  The job uses the latest llama.cpp, so update it: delete
  `/scratch-shared/$USER/gokgc_gguf/llama.cpp` and resubmit. If the error persists, it
  names the field.
- **`== building llama.cpp (CUDA OFF)`**: `nvcc` was not found, so the CUDA module did
  not load. Quantizing still works, but the importance matrix runs on the CPU and takes
  much longer.
- **`0 with their answer`** for a calibration file: its rows keep the answer in a field
  the script doesn't read. It reads a last `assistant` message, or `completion`,
  `target`, `output` or `response`. The matrix then sees only the prompts; adjust
  `ANSWER_FIELDS` in `quantization/gguf_tools.py`.
- **Redo one version**: delete its `.gguf` in `$WORK/upload` and resubmit.

## Scores for the model card

Evaluation runs the app, so it lives with the app (`quantization/eval_quants.sh`) and
needs Ollama on a GPU node. From the repository root:

```bash
GGUF_DIR=/scratch-shared/$USER/gokgc_gguf/Qwen3-8B-GO-KGC-sft-joint-epoch1/upload \
BASELINE=results/dev_Qwen3-8B-GO-KGC-sft-joint-epoch1 \
    bash quantization/eval_quants.sh data/go-kgc/documents/dev
# -> ollama_build/eval_table.md; then:
sbatch --export=ALL,EVAL_TABLE=ollama_build/eval_table.md,STAGES=card -t 00:15:00 quantization/quantize_gguf.sh
```

The table goes into the model card under *Scores*. To publish with scores from the start,
give `EVAL_TABLE=...` to the `push` stage instead.