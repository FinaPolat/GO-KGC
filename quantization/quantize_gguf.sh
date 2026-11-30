#!/bin/bash
#SBATCH -J GO-KGC_GGUF
#Set job requirements
#SBATCH -N 1
#If the job times out, resubmit it unchanged: finished files (download, bf16 GGUF,
# importance matrix, quantizations, llama.cpp build) are kept in WORK and skipped, and the
# upload resumes.
#SBATCH -t 01:30:00
#SBATCH -p gpu_a100
#SBATCH --gpus-per-node=1
##SBATCH --mail-type=BEGIN,END
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

# After training: the fine-tuned GO-KGC model -> GGUF quantizations on Hugging Face, which
# the GO-KGC app pulls into Ollama. Independent of the app; needs only this folder.
#
#   sbatch quantization/quantize_gguf.sh                                 # from the repository root
#   sbatch --dependency=afterok:<training job id> quantization/quantize_gguf.sh
#   HF_MODEL=FinaPolat/<other model> sbatch quantization/quantize_gguf.sh
#
# Settings with --export (plain NAME=value before sbatch is not passed on when SBATCH_EXPORT=NONE):
#   sbatch --export=ALL,HF_MODEL=FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1 quantization/quantize_gguf.sh
#
# STAGES (any of "build push card", in that order):
#   build   download (merge a LoRA adapter), check the chat template, convert to bf16 GGUF,
#           importance matrix from the training prompts, the quantizations -> $WORK/upload
#   push    template, params and model card next to the GGUFs; upload everything
#   card    only the model card again, e.g. with scores: EVAL_TABLE=<table.md> STAGES=card
#           (a short job; any partition)

# ---- run settings (edit these) ----------------------------------------------
HF_MODEL=${HF_MODEL:-"FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1"}   # the trained model (merged)
# NAME and GGUF_REPO follow from the model: <model without "-sft" and "-epoch1"> and
# <HF user>/<NAME>-gguf, e.g. FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1 -> files
# Qwen3-14B-GO-KGC-joint-Q8_0.gguf, ... in FinaPolat/Qwen3-14B-GO-KGC-joint-gguf
# (the released model gives the released names). Set them to override.
_M=${HF_MODEL##*/}; _M=${_M%-epoch1}      # other epochs keep their -epochN
NAME=${NAME:-${_M/-sft/}}              # file names: <NAME>-Q8_0.gguf, ...
GGUF_REPO=${GGUF_REPO:-"${HF_MODEL%%/*}/${NAME}-gguf"}   # where the GGUFs go
QUANTS="Q8_0 Q6_K Q4_K_M"
REPO_DIR=${REPO_DIR:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || echo "$HOME/go-kgc")}   # the go-kgc repository
# training prompts for the importance matrix (missing files are skipped; none -> no imatrix)
CALIB_FILES="$REPO_DIR/data/go-kgc/prompts/extraction/train.jsonl
             $REPO_DIR/data/go-kgc/prompts/linking/train.jsonl"
CALIB_PER_FILE=150                     # rows sampled per file
CHUNKS=400                             # imatrix chunks of 512 tokens
PRIVATE=0                              # 1: private repo (users then need access to pull)
EVAL_TABLE=${EVAL_TABLE:-""}           # markdown table of scores for the model card
STAGES=${STAGES:-"build push"}
# persistent: the downloaded model, bf16 GGUF, quantizations, llama.cpp (~40 GB)
WORK="/scratch-shared/$USER/gokgc_gguf/${HF_MODEL##*/}"
VENV="$HOME/.gokgc_gguf"               # its own env: llama.cpp's converter pins torch/transformers
# -----------------------------------------------------------------------------
set -euo pipefail
TOOLS="$REPO_DIR/quantization/gguf_tools.py"
UPLOAD="$WORK/upload"
mkdir -p "$UPLOAD"

# 1. Clean up old "ghost" files (over 12 hours old)
find /scratch-local/ -maxdepth 1 -name "$USER.*" -type d -mmin +720 -exec rm -rf {} + 2>/dev/null || true

#Loading modules
module purge
module load 2025
module load CUDA/12.8.0
module load CMake/3.31.3-GCCcore-14.2.0   # same 2025 toolchain; brings GCC 14.2, which CUDA 12.8 supports

#manage environment (created once)
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install -q huggingface_hub transformers jinja2

# HF_HOME on the node's local disk (fast); the token moves with it
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null || true)}
export HF_HOME=${TMPDIR:-/tmp}/huggingface
export UV_LINK_MODE=copy
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_READ_TIMEOUT=300

cleanup() {
  if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${TMPDIR:-}" ]; then   # only a job's own node-local folder
    echo "Cleaning up temp files for Job $SLURM_JOB_ID..."
    rm -rf "$TMPDIR"
  fi
}
trap cleanup EXIT
echo "Starting GGUF job ($STAGES) for $HF_MODEL at $(date)"
echo "GGUF files: $NAME-{${QUANTS// /,}}.gguf -> https://huggingface.co/$GGUF_REPO"

# Do not overwrite published GGUFs (e.g. the released ones) by accident: stop if the repo
# already has files of this NAME, unless this job resumes its own upload ($WORK/upload has
# them) or ALLOW_OVERWRITE=1.
if [[ " $STAGES " == *" push "* ]] && [ "${ALLOW_OVERWRITE:-0}" != 1 ] \
   && ! ls "$UPLOAD"/"$NAME"-*.gguf > /dev/null 2>&1; then
  EXISTING=$(python - "$GGUF_REPO" "$NAME" <<'PYEOF'
import sys
from huggingface_hub import HfApi
repo, name = sys.argv[1:]
api = HfApi()
files = api.list_repo_files(repo) if api.repo_exists(repo) else []
print(" ".join(f for f in files if f.startswith(name + "-") and f.endswith(".gguf")))
PYEOF
  ) || { echo "ERROR: cannot check $GGUF_REPO on the Hub"; exit 1; }
  if [ -n "$EXISTING" ]; then
    echo "STOP: $GGUF_REPO already has $EXISTING"
    echo "Give another GGUF_REPO or NAME (--export=ALL,GGUF_REPO=...,...), or ALLOW_OVERWRITE=1 to replace them."
    exit 1
  fi
fi

build() {
  echo "$HF_MODEL" > "$WORK/base_model.txt"

  # the model files (a local folder, or a Hub repo; a download resumes)
  if [ -d "$HF_MODEL" ]; then SRC="$HF_MODEL"; else
    SRC="$WORK/hf_model"
    echo "== downloading $HF_MODEL"
    python -c "from huggingface_hub import snapshot_download as d; d('$HF_MODEL', local_dir='$SRC')"
  fi

  # a LoRA adapter is merged into its base model
  if [ -f "$SRC/adapter_config.json" ]; then
    if [ ! -f "$WORK/merged/config.json" ]; then
      echo "== merging the LoRA adapter into its base model"
      uv pip install -q peft torch
      python - "$SRC" "$WORK/merged" <<'EOF'
import json, sys
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
src, dst = sys.argv[1], sys.argv[2]
AutoPeftModelForCausalLM.from_pretrained(src, torch_dtype="auto").merge_and_unload() \
    .save_pretrained(dst, safe_serialization=True)
try:
    AutoTokenizer.from_pretrained(src).save_pretrained(dst)
except Exception:
    AutoTokenizer.from_pretrained(json.load(open(f"{src}/adapter_config.json"))["base_model_name_or_path"]).save_pretrained(dst)
EOF
    fi
    SRC="$WORK/merged"
  fi

  # a tokenizer saved by transformers 5 -> loadable by the transformers 4.x of llama.cpp's converter
  [ "$SRC" = "$HF_MODEL" ] || python "$TOOLS" fix-tokenizer "$SRC"    # only on our own copy

  # the app sends prompts in Qwen3's format with thinking off: the model must use exactly it
  RC=0; python "$TOOLS" check-template "$SRC" || RC=$?
  if [ "$RC" = 1 ]; then
    echo "STOP: the model's chat template is not Qwen3's; the app's prompts would differ from training."; exit 1
  elif [ "$RC" != 0 ]; then
    echo "STOP: could not check the chat template (error above)."; exit 1
  fi

  # llama.cpp: the converter, llama-quantize, llama-imatrix (built once, for the A100)
  LLAMA="$WORK/../llama.cpp"
  LLAMA_COMMIT=${LLAMA_COMMIT:-7d9b931}   # llama.cpp version of the released GGUF files; "latest" = newest
  [ -d "$LLAMA" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA" || exit 1
  if [ "$LLAMA_COMMIT" != latest ] && [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
    git -C "$LLAMA" checkout -q "$LLAMA_COMMIT" || { echo "ERROR: cannot check out llama.cpp $LLAMA_COMMIT"; exit 1; }
  fi
  uv pip install -q -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
  BIN="$LLAMA/build/bin"
  if [ ! -x "$BIN/llama-quantize" ] || [ ! -x "$BIN/llama-imatrix" ]; then
    CUDA=OFF; command -v nvcc >/dev/null && CUDA=ON
    echo "== building llama.cpp (CUDA $CUDA)"
    cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=$CUDA -DCMAKE_CUDA_ARCHITECTURES=80 \
        -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$LLAMA/build" --target llama-quantize llama-imatrix -j "$(nproc)"
  fi
  git -C "$LLAMA" rev-parse --short HEAD > "$WORK/llama_cpp_commit.txt"

  # bf16 GGUF, lossless from the bf16 weights (files count only once complete: *.part -> mv)
  BF16="$WORK/$NAME-BF16.gguf"
  if [ ! -f "$BF16" ]; then
    echo "== converting to GGUF (bf16)"
    python "$LLAMA/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$BF16.part"
    mv "$BF16.part" "$BF16"
  fi

  # importance matrix from the training prompts and answers
  CALIB=()
  for f in $CALIB_FILES; do
    if [ -f "$f" ]; then CALIB+=("$f"); else echo "WARNING: calibration file not found, skipped: $f"; fi
  done
  IMAT_ARGS=()
  rm -f "$WORK/imatrix_used"
  if [ ${#CALIB[@]} -gt 0 ]; then
    if [ ! -f "$WORK/imatrix.gguf" ]; then
      python "$TOOLS" calibration "${CALIB[@]}" --per_file "$CALIB_PER_FILE" --out "$WORK/calibration.txt"
      echo "== computing the importance matrix"
      "$BIN/llama-imatrix" -m "$BF16" -f "$WORK/calibration.txt" -o "$WORK/imatrix.part.gguf" \
          --chunks "$CHUNKS" -ngl 99
      mv "$WORK/imatrix.part.gguf" "$WORK/imatrix.gguf"
    fi
    IMAT_ARGS=(--imatrix "$WORK/imatrix.gguf")
    touch "$WORK/imatrix_used"
  else
    echo "WARNING: no calibration files: quantizing without an importance matrix"
  fi

  # the quantizations (Q8_0 does not use the importance matrix)
  for Q in $QUANTS; do
    OUT="$UPLOAD/$NAME-$Q.gguf"
    if [ -f "$OUT" ]; then echo "== $Q: exists (delete $OUT to redo)"; continue; fi
    echo "== $Q"
    if [ "$Q" = "Q8_0" ]; then "$BIN/llama-quantize" "$BF16" "$OUT.part" "$Q"
    else "$BIN/llama-quantize" "${IMAT_ARGS[@]}" "$BF16" "$OUT.part" "$Q"; fi
    mv "$OUT.part" "$OUT"
  done
  ls -lh "$UPLOAD"/*.gguf
}

hub_files() {
  EXTRA=()
  [ -f "$WORK/imatrix_used" ] && EXTRA+=(--imatrix)
  [ -n "$EVAL_TABLE" ] && EXTRA+=(--eval_table "$EVAL_TABLE")
  python "$TOOLS" hub-files "$UPLOAD" --repo "$GGUF_REPO" \
      --base_model "$(cat "$WORK/base_model.txt" 2>/dev/null || echo "$HF_MODEL")" "${EXTRA[@]}"
}

PRIV=(); [ "$PRIVATE" = 1 ] && PRIV=(--private)
[[ " $STAGES " == *" build "* ]] && build
if [[ " $STAGES " == *" push "* ]]; then
  ls "$UPLOAD"/*.gguf >/dev/null 2>&1 || { echo "no GGUFs in $UPLOAD: run the build stage first"; exit 1; }
  hub_files
  [ -f "$WORK/imatrix_used" ] && cp "$WORK/imatrix.gguf" "$UPLOAD/$NAME.imatrix"
  echo "== uploading $UPLOAD to $GGUF_REPO"
  python "$TOOLS" upload "$UPLOAD" --repo "$GGUF_REPO" "${PRIV[@]}"
fi
if [[ " $STAGES " == *" card "* ]]; then
  hub_files
  python "$TOOLS" upload "$UPLOAD" --repo "$GGUF_REPO" --only README.md "${PRIV[@]}"
fi

echo "Job finished at $(date)"
echo "GGUFs: $UPLOAD  |  repo: https://huggingface.co/$GGUF_REPO"