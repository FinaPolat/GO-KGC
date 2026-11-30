#!/bin/bash
#SBATCH -J GO-KGC_SFT
#Set job requirements
#SBATCH -N 1
#if the job does time out, resubmit it unchanged — --resume continues from the last step
# checkpoint and re-pushes any epoch whose upload did not finish.
# Joint training has 7,080 extraction + 3,000 sampled linking rows; linking prompts are
# shorter, so a joint epoch takes roughly 1.5-2x an extraction-only one (about 2.2 h on an A100).
#SBATCH -t 01:00:00
#SBATCH -p gpu_a100
#SBATCH --gpus-per-node=1
##SBATCH --mail-type=BEGIN,END
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

# ---- run settings (edit these) ----------------------------------------------
# TASK selects the training data; everything else is identical for the three models of the
# ablation, so they differ only in what they were trained on:
#   joint       extraction + sampled linking (the released GO-KGC model)
#   extraction  extraction prompts only
#   linking     sampled linking prompts only
#   sbatch --export=ALL,TASK=extraction training/run_sft.sh
# Pass settings with --export=ALL,NAME=value,...: plain NAME=value before sbatch is not passed
# on when SBATCH_EXPORT=NONE is set. The first line of the log shows what the job got.
TASK=${TASK:-joint}
BASE_MODEL=${BASE_MODEL:-"Qwen/Qwen3-8B"}   # or a previous merged checkpoint to continue from
# Each task needs its own run name: with the same name, --resume would continue another
# run's checkpoints and its epochs would overwrite that run's Hub repos.
case "$TASK" in
  joint)      DEFAULT_RUN="Qwen3-8B-GO-KGC-sft-joint" ;;
  extraction) DEFAULT_RUN="Qwen3-8B-GO-KGC-sft" ;;
  linking)    DEFAULT_RUN="Qwen3-8B-GO-KGC-sft-linking" ;;
  *) echo "ERROR: TASK must be joint, extraction or linking, not '$TASK'"; exit 1 ;;
esac
RUN_NAME=${RUN_NAME:-$DEFAULT_RUN}
HUB_USER=${HUB_USER:-FinaPolat}
HUB_REPO="${HUB_USER}/${RUN_NAME}"    # epochs go to ${HUB_REPO}-epoch1, -epoch2, ...
REPO_DIR=${REPO_DIR:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || echo "$HOME/go-kgc")}   # the go-kgc repository
DATA_DIR="build/full"                 # relative to REPO_DIR: <split>_full.jsonl (dataset_construction/)
EXTRACTION_DIR="data/go-kgc/prompts/extraction"   # the dataset release
LINKING_DIR="data/go-kgc/prompts/linking"
EPOCHS=${EPOCHS:-1}                   # the cosine schedule spans all epochs: compare models at the same EPOCHS
EVAL_STEPS=""                         # e.g. 200 for per-task eval loss during the epoch; empty = once per epoch

# training: the task's training prompts; eval loss and sanity check: the task's dev prompts
# Linking: the sampled files by default, as for the released models (train_sampled: 3,000 of the
# 17,950 training mentions, at most 3 per entity; dev_sampled: 500 of the 2,502 dev mentions,
# so the eval loss is quick). The full files: --export=ALL,L_TRAIN=$LINKING_DIR/train.jsonl,...
# (data/go-kgc/prompts/linking/train.jsonl, dev.jsonl). A full linking train file makes linking
# 72% of the joint rows instead of 30%, and an epoch 2.5x as many rows (25,030 instead of 10,080).
X_TRAIN="$EXTRACTION_DIR/train.jsonl"; L_TRAIN=${L_TRAIN:-"$LINKING_DIR/train_sampled.jsonl"}
X_VAL="$EXTRACTION_DIR/dev.jsonl";     L_VAL=${L_VAL:-"$LINKING_DIR/dev_sampled.jsonl"}
X_SANITY="$DATA_DIR/dev_full.jsonl";            L_SANITY="$LINKING_DIR/dev_sampled.jsonl"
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
  X_TRAIN="$SPLIT_DIR/extraction/$(basename "$X_TRAIN")"; X_VAL="$SPLIT_DIR/extraction/$(basename "$X_VAL")"
  L_TRAIN="$SPLIT_DIR/linking/$(basename "$L_TRAIN")";    L_VAL="$SPLIT_DIR/linking/$(basename "$L_VAL")"
  L_SANITY="$SPLIT_DIR/linking/$(basename "$L_SANITY")"
fi
case "$TASK" in
  joint)      TRAIN_FILES=( "$X_TRAIN" "$L_TRAIN" ); VAL_FILES=( "$X_VAL" "$L_VAL" ); SANITY_FILES=( "$X_SANITY" "$L_SANITY" ) ;;
  extraction) TRAIN_FILES=( "$X_TRAIN" );            VAL_FILES=( "$X_VAL" );          SANITY_FILES=( "$X_SANITY" ) ;;
  linking)    TRAIN_FILES=( "$L_TRAIN" );            VAL_FILES=( "$L_VAL" );          SANITY_FILES=( "$L_SANITY" ) ;;
esac
echo "TASK=$TASK RUN_NAME=$RUN_NAME EPOCHS=$EPOCHS BASE_MODEL=$BASE_MODEL -> Hub: ${HUB_REPO}-epoch1..$EPOCHS"
echo "Linking train: $L_TRAIN   Linking validation: $L_VAL"
[ -n "${SPLIT_DIR:-}" ] && echo "Domains held out: $(python3 -c "import json;print(' '.join(json.load(open('$REPO_DIR/$SPLIT_DIR/split.json'))['held_out']))")  (split: $SPLIT_DIR)"
# -----------------------------------------------------------------------------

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
for f in "${TRAIN_FILES[@]}" "${VAL_FILES[@]}" "${SANITY_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: data file not found: $REPO_DIR/$f"
    MISSING=1
  fi
done
if [ $MISSING -ne 0 ]; then
  echo "Fix the paths in the run settings at the top of this script."
  rm -rf "$TMPDIR"
  exit 1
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
    echo "Give a new RUN_NAME, e.g. sbatch --export=ALL,RUN_NAME=${RUN_NAME}-v2,... training/run_sft.sh"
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

# TMPDIR is local to the node (fastest). We put the model cache there; the
# background merge+push processes reuse the same cache.
export HF_HOME=$TMPDIR/huggingface
export UV_LINK_MODE=copy
export HF_XET_HIGH_PERFORMANCE=1     # replaces the deprecated HF_HUB_ENABLE_HF_TRANSFER
export HF_HUB_READ_TIMEOUT=300       # Be patient if HF is slow (5 mins)

EVAL_FLAG=()
[ -n "$EVAL_STEPS" ] && EVAL_FLAG=( --eval_steps "$EVAL_STEPS" )

echo "Starting training job at $(date)"

accelerate launch --num_processes=1 \
                    --num_machines=1 \
                    --mixed_precision="bf16" \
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
                    "${EVAL_FLAG[@]}" \
                    --resume

echo "Job finished at $(date)"
echo "Per-epoch push logs: $REPO_DIR/sft_checkpoints/$RUN_NAME/epoch_adapters/"
echo "TensorBoard: eval/extraction_loss and eval/linking_loss in $REPO_DIR/training_logs/$RUN_NAME"

echo "Cleaning up temp files for Job $SLURM_JOB_ID..."
rm -rf "$TMPDIR"
