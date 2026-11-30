#!/bin/bash
#SBATCH -J GO-KGC_SFT_joint
#Set job requirements
#SBATCH -N 1
#if the job does time out, resubmit it unchanged — --resume continues from the last step
# checkpoint and re-pushes any epoch whose upload did not finish.
#SBATCH -t 12:00:00
#SBATCH -p gpu_a100
#SBATCH --gpus-per-node=4
##SBATCH --mail-type=BEGIN,END
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

# LoRA SFT for extraction + linking in one model, for any Qwen3 size. With 2 or more GPUs it
# uses FSDP (training/fsdp_4gpu.yaml); with 1 GPU it runs as a single process.
# The number of GPUs comes from the job (--gpus-per-node). On 40 GB A100s:
#   BASE_MODEL=Qwen/Qwen3-8B  sbatch --gpus-per-node=1 training/run_sft_joint_fsdp.sh
#   BASE_MODEL=Qwen/Qwen3-14B sbatch --gpus-per-node=2 training/run_sft_joint_fsdp.sh
#   BASE_MODEL=Qwen/Qwen3-32B sbatch --gpus-per-node=4 training/run_sft_joint_fsdp.sh
# (32B does not fit on 2 x 40 GB, 14B not on 1.) RUN_NAME is derived from the model unless set.
#
# First run a short smoke test (small model, few rows, 2 epochs) to check the FSDP setup:
#   SMOKE_TEST=1 sbatch --gpus-per-node=2 -t 00:45:00 training/run_sft_joint_fsdp.sh
# It should log "FSDP enabled on 2 processes", save epoch_adapters/epoch-1 and epoch-2,
# and push both. Then submit the real run:
#   sbatch training/run_sft_joint_fsdp.sh

# ---- run settings (edit these) ----------------------------------------------
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-32B}"   # set on submission, e.g. BASE_MODEL=Qwen/Qwen3-14B sbatch ...
RUN_NAME="${RUN_NAME:-$(basename "$BASE_MODEL")-GO-KGC-sft-joint}"
HUB_REPO="FinaPolat/${RUN_NAME}"      # epochs go to ${HUB_REPO}-epoch1, -epoch2, ...
REPO_DIR=${REPO_DIR:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || echo "$HOME/go-kgc")}   # the go-kgc repository
DATA_DIR="build/full"                 # relative to REPO_DIR: <split>_full.jsonl (dataset_construction/)
EXTRACTION_DIR="data/go-kgc/prompts/extraction"   # the dataset release
LINKING_DIR="data/go-kgc/prompts/linking"
EPOCHS=${EPOCHS:-1}                   # the cosine schedule spans all epochs
EVAL_STEPS=""                         # e.g. 200 for per-task eval loss during the epoch; empty = once per epoch

# Batch: rows per optimizer step = PER_DEVICE_BATCH x number of GPUs x accumulation steps.
# The accumulation steps are computed from the number of GPUs, so the effective batch stays
# TARGET_BATCH whether the job gets 2 or 4 GPUs (16 = the 8B runs: 2 x 8 on one GPU).
PER_DEVICE_BATCH=1
TARGET_BATCH=16

# Persistent Hugging Face cache: the model is downloaded once and reused by every job,
# resubmit and the background merge+push. It needs room for the model (~65 GB for 32B);
# use project space if you have it, otherwise a folder on scratch or in home.
HF_CACHE_DIR="/scratch-shared/$USER/huggingface"

# Linking: trained on the sample (train_sampled: 3,000 of 17,950 mentions, at most 3 per
# entity), as the released models; validated on all 2,502 dev mentions (run_sft.sh uses the
# 500-row dev_sampled to keep its eval quick). Change with --export=ALL,L_TRAIN=...,L_VAL=...
# (e.g. L_TRAIN=data/go-kgc/prompts/linking/train.jsonl: linking becomes 72% of the rows).
L_TRAIN=${L_TRAIN:-"$LINKING_DIR/train_sampled.jsonl"}
L_VAL=${L_VAL:-"$LINKING_DIR/dev.jsonl"}
# In-domain / out-of-domain experiments: leave domains out of training and validation.
#   HOLD_OUT=webnlg2020 | webnlg2017 | Film:MusicalWork:Scientist    (domains separated by ":")
#   TRAIN_DOMAINS=Airport:City:Food                                   (train only on these)
# training/domain_split.py writes the filtered prompts and a re-sampled linking sample to
# build/domain_split/<RUN_NAME>/ (with split.json and the test categories of each side).
HOLD_OUT=${HOLD_OUT:-}; TRAIN_DOMAINS=${TRAIN_DOMAINS:-}
if [ -n "$HOLD_OUT" ] || [ -n "$TRAIN_DOMAINS" ]; then
  SPLIT_DIR="build/domain_split/$RUN_NAME"
  if [ -n "$HOLD_OUT" ]; then SPLIT_ARG=(--hold_out "$HOLD_OUT"); else SPLIT_ARG=(--train_domains "$TRAIN_DOMAINS"); fi
  python3 "$REPO_DIR/training/domain_split.py" "${SPLIT_ARG[@]}" --release "$REPO_DIR/data/go-kgc" \
      --out "$REPO_DIR/$SPLIT_DIR" || { echo "ERROR: domain split failed"; exit 1; }
  EXTRACTION_DIR="$SPLIT_DIR/extraction"
  L_TRAIN="$SPLIT_DIR/linking/$(basename "$L_TRAIN")";    L_VAL="$SPLIT_DIR/linking/$(basename "$L_VAL")"
fi
TRAIN_FILES=( "$EXTRACTION_DIR/train.jsonl" "$L_TRAIN" )
VAL_FILES=(   "$EXTRACTION_DIR/dev.jsonl"   "$L_VAL" )
SANITY_FILES=( "$DATA_DIR/dev_full.jsonl"   "$L_VAL" )
# -----------------------------------------------------------------------------
echo "RUN_NAME=$RUN_NAME EPOCHS=$EPOCHS BASE_MODEL=$BASE_MODEL -> Hub: ${HUB_REPO}-epoch1..$EPOCHS"
echo "Linking train: $L_TRAIN   Linking validation: $L_VAL"
[ -n "${SPLIT_DIR:-}" ] && echo "Domains held out: $(python3 -c "import json;print(' '.join(json.load(open('$REPO_DIR/$SPLIT_DIR/split.json'))['held_out']))")  (split: $SPLIT_DIR)"

NUM_GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}
GRAD_ACCUM=$(( TARGET_BATCH / (PER_DEVICE_BATCH * NUM_GPUS) ))
[ "$GRAD_ACCUM" -lt 1 ] && GRAD_ACCUM=1
if [ $(( PER_DEVICE_BATCH * NUM_GPUS * GRAD_ACCUM )) -ne "$TARGET_BATCH" ]; then
  echo "Note: effective batch is $(( PER_DEVICE_BATCH * NUM_GPUS * GRAD_ACCUM )) rows, not $TARGET_BATCH" \
       "($NUM_GPUS GPUs x $PER_DEVICE_BATCH rows does not divide it evenly)"
fi

if [ "${SMOKE_TEST:-0}" = "1" ]; then
  BASE_MODEL="Qwen/Qwen3-0.6B"
  RUN_NAME="${RUN_NAME}-smoke"
  HUB_REPO="FinaPolat/${RUN_NAME}"
  EPOCHS=2
  GRAD_ACCUM=1
  HUB_PRIVATE="--hub_private"
  echo "SMOKE TEST: $BASE_MODEL, 2 epochs on a few rows, pushing (private) to ${HUB_REPO}-epochN"
fi

# 1. Clean up old "ghost" files (over 12 hours old)
find /scratch-local/ -maxdepth 1 -name "$USER.*" -type d -mmin +720 -exec rm -rf {} + 2>/dev/null

#Loading modules
module purge
module load 2025
module load CUDA/12.8.0
module load cuDNN/9.10.1.4-CUDA-12.8.0

#Setup paths and data
cp -r "$REPO_DIR" "$TMPDIR/repo"
cd "$TMPDIR/repo"

# Fail fast if a data file is missing (before the model is downloaded and loaded)
MISSING=0
for f in "${TRAIN_FILES[@]}" "${VAL_FILES[@]}" "${SANITY_FILES[@]}" training/fsdp_4gpu.yaml; do
  if [ ! -f "$f" ]; then
    echo "ERROR: file not found: $REPO_DIR/$f"
    MISSING=1
  fi
done
if [ $MISSING -ne 0 ]; then
  echo "Fix the paths in the run settings at the top of this script."
  rm -rf "$TMPDIR"
  exit 1
fi

if [ "${SMOKE_TEST:-0}" = "1" ]; then
  # a few rows of every file, so each epoch takes only minutes
  mkdir -p smoke
  # shrink <role> <file> <rows>: one copy per role, since the same file can be used twice
  # (named after the folder too: extraction/dev.jsonl and linking/dev.jsonl must not collide)
  shrink() { local out="smoke/$1_$(basename "$(dirname "$2")")_$(basename "$2")"; head -n "$3" "$2" > "$out"; echo "$out"; }
  for i in "${!TRAIN_FILES[@]}";  do TRAIN_FILES[$i]=$(shrink train "${TRAIN_FILES[$i]}" 32); done
  for i in "${!VAL_FILES[@]}";    do VAL_FILES[$i]=$(shrink val "${VAL_FILES[$i]}" 8); done
  for i in "${!SANITY_FILES[@]}"; do SANITY_FILES[$i]=$(shrink sanity "${SANITY_FILES[$i]}" 2); done
fi

echo "Data files:"
for f in "${TRAIN_FILES[@]}" "${VAL_FILES[@]}" "${SANITY_FILES[@]}"; do
  echo "  $(wc -l < "$f") rows  $f"
done

#manage environment
source $HOME/.oskgc/bin/activate

# Do not overwrite models that are already on the Hub (e.g. the released ones) by accident:
# stop if a repo this run would push to exists, unless this is a resubmission of the same run
# (its checkpoint folder exists) or ALLOW_OVERWRITE=1.
if [ "${ALLOW_OVERWRITE:-0}" != 1 ] && [ ! -d "$REPO_DIR/sft_checkpoints/$RUN_NAME" ]; then
  EXISTING=$(python - "$HUB_REPO" "$EPOCHS" <<'PYEOF'
import sys
from huggingface_hub import HfApi
repo, epochs = sys.argv[1], int(sys.argv[2])
api = HfApi()
print(" ".join(r for r in (f"{repo}-epoch{e}" for e in range(1, epochs + 1)) if api.repo_exists(r)))
PYEOF
  )
  if [ -n "$EXISTING" ]; then
    echo "STOP: this run (RUN_NAME=$RUN_NAME) would push to existing Hub repos: $EXISTING"
    echo "Give a new RUN_NAME, e.g. sbatch --export=ALL,RUN_NAME=${RUN_NAME}-v2,... training/run_sft_joint_fsdp.sh"
    echo "(or ALLOW_OVERWRITE=1 to replace them on purpose)."
    exit 1
  fi
fi
uv pip install tensorboard

uv pip list | grep -iE "torch|transformers|trl|peft|accelerate|datasets|huggingface"
python -c "import torch; print('torch build:', torch.__version__, '| cuda:', torch.version.cuda)"
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g

unset PYTORCH_ALLOC_CONF
unset PYTORCH_CUDA_ALLOC_CONF

mkdir -p "$HF_CACHE_DIR"
export HF_HOME="$HF_CACHE_DIR"
export UV_LINK_MODE=copy
export HF_XET_HIGH_PERFORMANCE=1     # replaces the deprecated HF_HUB_ENABLE_HF_TRANSFER
export HF_HUB_READ_TIMEOUT=300       # Be patient if HF is slow (5 mins)

# Download the base model into the persistent cache if it is not there yet (only the first
# job downloads; later jobs just check that the files are complete).
echo "Making sure $BASE_MODEL is in $HF_HOME ..."
if ! python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$BASE_MODEL"; then
  echo "ERROR: could not download $BASE_MODEL"
  rm -rf "$TMPDIR"
  exit 1
fi

EXTRA_FLAGS=()
[ -n "$EVAL_STEPS" ] && EXTRA_FLAGS+=( --eval_steps "$EVAL_STEPS" )
[ -n "${HUB_PRIVATE:-}" ] && EXTRA_FLAGS+=( "$HUB_PRIVATE" )

echo "Starting training job at $(date) on $NUM_GPUS GPUs" \
     "(effective batch: $PER_DEVICE_BATCH x $NUM_GPUS GPUs x $GRAD_ACCUM accumulation = $(( PER_DEVICE_BATCH * NUM_GPUS * GRAD_ACCUM )) rows)"

if [ "$NUM_GPUS" -gt 1 ]; then
  LAUNCH_ARGS=( --config_file training/fsdp_4gpu.yaml --num_processes "$NUM_GPUS" )
else
  # one GPU: a single process, as in run_sft.sh (FSDP gives nothing with one process)
  LAUNCH_ARGS=( --num_processes=1 --num_machines=1 --mixed_precision="bf16" )
fi

accelerate launch "${LAUNCH_ARGS[@]}" \
                    training/train_sft.py \
                    --LLM_model "$BASE_MODEL" \
                    --train_data  "${TRAIN_FILES[@]}" \
                    --val_data    "${VAL_FILES[@]}" \
                    --sanity_data "${SANITY_FILES[@]}" \
                    --output_dir  "$REPO_DIR/sft_checkpoints/$RUN_NAME" \
                    --logging_dir "$REPO_DIR/training_logs/$RUN_NAME" \
                    --ftuned_model_name "$RUN_NAME" \
                    --push_to_hub_repo  "$HUB_REPO" \
                    --hub_layout repo \
                    --num_train_epochs $EPOCHS \
                    --per_device_train_batch_size $PER_DEVICE_BATCH \
                    --gradient_accumulation_steps $GRAD_ACCUM \
                    "${EXTRA_FLAGS[@]}" \
                    --resume

echo "Job finished at $(date)"
echo "Per-epoch push logs: $REPO_DIR/sft_checkpoints/$RUN_NAME/epoch_adapters/"
echo "TensorBoard: eval/extraction_loss and eval/linking_loss in $REPO_DIR/training_logs/$RUN_NAME"

echo "Cleaning up temp files for Job $SLURM_JOB_ID..."
rm -rf "$TMPDIR"
