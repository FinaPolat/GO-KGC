#!/bin/bash
#SBATCH -J gokgc_watch_eval
#SBATCH -N 1
#SBATCH -p rome                  # CPU partition: this job only waits and submits
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -t 20:00:00
set -u
# -------------------------
# Wait for models to appear on the Hugging Face Hub (e.g. the per-epoch pushes of a
# training run) and evaluate each one as soon as it is complete:
#
#   server (vLLM)  ->  component client on dev + test   ->  component scores (eval_components.sh)
#                  ->  pipeline on each split (run_gokgc.sh, scores itself)
#                  ->  stop the server when all clients are done
#
#   sbatch scripts/slurm/watch_and_eval.sh <hf_model> [<hf_model> ...]
#
# A model counts as complete when its repo has the tokenizer files (merge_and_push.py
# pushes them after the weights). Each model is submitted once: a marker in
# watch_state/<name>.submitted records the job ids (delete it to submit again).
# The job ends when every model is submitted; resubmit it unchanged if it times out.
#
# Settings (--export=ALL,NAME=value,...):
#   SPLITS="dev test"   splits for the component client and the pipeline
#   INPUTS=eval_inputs_devtest   folder with <split>_extraction.jsonl / <split>_linking.jsonl
#                       (made here from data/go-kgc/prompts if missing)
#   PIPELINE=1          also run the pipeline (0: components only)
#   PIPELINE_CONFIG=configs/pipeline/go-kgc.yaml
#   POLL=600            seconds between checks of the Hub
#   SERVER_TIME=05:00:00 CLIENT_TIME=04:00:00 PIPELINE_TIME=03:00:00
# Submit from the repository root.
# -------------------------
[ $# -ge 1 ] || { echo "usage: sbatch scripts/slurm/watch_and_eval.sh <hf_model> [<hf_model> ...]"; exit 1; }
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
cd "$ROOT" || exit 1
SPLITS=${SPLITS:-"dev test"}
INPUTS=${INPUTS:-eval_inputs_devtest}
PIPELINE=${PIPELINE:-1}
PIPELINE_CONFIG=${PIPELINE_CONFIG:-configs/pipeline/go-kgc.yaml}
POLL=${POLL:-600}
SERVER_TIME=${SERVER_TIME:-05:00:00}
CLIENT_TIME=${CLIENT_TIME:-04:00:00}
PIPELINE_TIME=${PIPELINE_TIME:-03:00:00}
STATE=watch_state
mkdir -p "$STATE" logs

if command -v module > /dev/null 2>&1; then module purge; module load 2025; fi
GOKGC_ENV=${GOKGC_ENV:-$HOME/.venv}
[ -f "$GOKGC_ENV/bin/activate" ] && source "$GOKGC_ENV/bin/activate"

# component inputs: one link per split and task
mkdir -p "$INPUTS"
for SPLIT in $SPLITS; do
  for T in extraction linking; do
    [ -e "$INPUTS/${SPLIT}_$T.jsonl" ] || ln -sf "$ROOT/data/go-kgc/prompts/$T/$SPLIT.jsonl" "$INPUTS/${SPLIT}_$T.jsonl"
  done
done

ready() {   # 0 when the repo exists and has its tokenizer (pushed last)
  python - "$1" <<'EOF'
import sys
from huggingface_hub import HfApi
try:
    files = set(HfApi().list_repo_files(sys.argv[1]))
except Exception:
    sys.exit(1)
sys.exit(0 if "tokenizer_config.json" in files and any(f.endswith(".safetensors") for f in files) else 1)
EOF
}

submit() {  # the whole chain for one model; prints the job ids
  local HF=$1 M=${1##*/} S C E K P DEPS
  S=$(sbatch --parsable -t "$SERVER_TIME" -o "logs/serve_${M}_%j.out" serving/vllm/serve_vllm.sh "$HF") || return 1
  C=$(sbatch --parsable -t "$CLIENT_TIME" --dependency=after:$S -o "logs/components_${M}_%j.out" \
        evaluation/component/batch_client_inference.sh "$INPUTS" "predictions/$M" "server_registry/server_info_$S.json") || return 1
  E=$(sbatch --parsable --dependency=afterok:$C -o "logs/score_${M}_%j.out" \
        scripts/slurm/eval_components.sh "predictions/$M" "results/$M" "$SPLITS") || return 1
  DEPS=$C
  if [ "$PIPELINE" = 1 ]; then
    for SPLIT in $SPLITS; do
      P=$(sbatch --parsable -t "$PIPELINE_TIME" --dependency=after:$S -o "logs/pipeline_${SPLIT}_${M}_%j.out" \
            scripts/slurm/run_gokgc.sh --split "data/go-kgc/documents/$SPLIT" \
            "server_registry/server_info_$S.json" "kg_out/${SPLIT}_$M" -- --config "$PIPELINE_CONFIG") || return 1
      DEPS="$DEPS:$P"
    done
  fi
  # free the GPU as soon as every client has finished (whatever the outcome)
  K=$(sbatch --parsable -p rome -n 1 -c 1 --mem=1G -t 00:05:00 --dependency=afterany:$DEPS \
        -o "logs/stop_server_${M}_%j.out" --wrap "scancel $S") || return 1
  echo "server=$S components=$C scores=$E pipeline_and_clients=$DEPS stop=$K"
}

echo "Watching $# model(s) from $(date), every ${POLL}s: $*"
while :; do
  LEFT=0
  for HF in "$@"; do
    M=${HF##*/}
    [ -f "$STATE/$M.submitted" ] && continue
    if ready "$HF"; then
      if IDS=$(submit "$HF"); then
        echo "$(date '+%F %T') $HF -> $IDS" | tee "$STATE/$M.submitted"
      else
        echo "$(date '+%F %T') $HF: submitting failed; will retry"; LEFT=$((LEFT + 1))
      fi
    else
      LEFT=$((LEFT + 1))
    fi
  done
  [ $LEFT -eq 0 ] && { echo "All models submitted at $(date)."; break; }
  echo "$(date '+%F %T') waiting for $LEFT model(s)"
  sleep "$POLL"
done
