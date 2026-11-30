#!/bin/bash
#SBATCH -J vllm_batch_client
#Set job requirements
#SBATCH -N 1
#SBATCH -t 00:50:00
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

set -u

# -------------------------
# Usage:
#   sbatch batch_client_inference.sh <input_dir> <output_dir> <server_info.json>
#
#   <input_dir>        folder with the .jsonl files to run, e.g. links to data/go-kgc/prompts/extraction/test.jsonl
#                      and data/go-kgc/prompts/linking/test.jsonl (every .jsonl/.json in it is run)
#   <output_dir>       where predictions go; use one folder per model/epoch,
#                      e.g. predictions/GO-KGC-sft-epoch1
#   <server_info.json> written by serve_vllm.sh; gives the server's node, port
#                      and model name, which the client reads as well
#
# Submit from the repository root. The client is evaluation/component/async_client_inference.py
# there (or next to this script when submitted from evaluation/component/); set CLIENT to
# use another one. Without -t the job may run 50 minutes; the test set needs more:
#   sbatch -t 02:00:00 evaluation/component/batch_client_inference.sh ...
# -------------------------

INPUT_DIR=${1:-}
OUTPUT_DIR=${2:-}
SERVER_INFO=${3:-}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
if [ -z "${CLIENT:-}" ]; then
  for c in "$HERE/evaluation/component/async_client_inference.py" "$HERE/async_client_inference.py"; do
    [ -f "$c" ] && { CLIENT=$c; break; }
  done
  CLIENT=${CLIENT:-$HERE/evaluation/component/async_client_inference.py}
fi

if [ -z "$INPUT_DIR" ] || [ -z "$OUTPUT_DIR" ] || [ -z "$SERVER_INFO" ]; then
  echo "Usage: sbatch evaluation/component/batch_client_inference.sh <input_dir> <output_dir> <server_info.json>"
  exit 1
fi

# 1. Clean up old "ghost" files (over 12 hours old)
find /scratch-local/ -maxdepth 1 -name "$USER.*" -type d -mmin +720 -exec rm -rf {} + 2>/dev/null

# Loading modules
module purge
module load 2025
module load CUDA/12.8.0
module load cuDNN/9.10.1.4-CUDA-12.8.0

# Manage environment
source $HOME/.venv/bin/activate

export HF_HOME=$TMPDIR/huggingface
export UV_LINK_MODE=copy
export HF_HUB_READ_TIMEOUT=300

echo "Starting batch inference job at $(date)"

if [ ! -d "$INPUT_DIR" ]; then
  echo "ERROR: input dir does not exist: $INPUT_DIR"
  exit 1
fi
if [ ! -f "$CLIENT" ]; then
  echo "ERROR: client script not found: $CLIENT (set CLIENT=/path/to/async_client_inference.py)"
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

# -------------------------
# Wait for server_info.json to appear (serve job may not have started yet)
# -------------------------
echo "Waiting for server info file: $SERVER_INFO"
WAIT_SECS=0
MAX_WAIT=12800
while [ ! -f "$SERVER_INFO" ]; do
  if [ $WAIT_SECS -ge $MAX_WAIT ]; then
    echo "ERROR: timed out waiting for $SERVER_INFO after ${MAX_WAIT}s"
    exit 1
  fi
  sleep 10
  WAIT_SECS=$((WAIT_SECS + 10))
done
echo "Found server info after ${WAIT_SECS}s"

info() { python -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" "$SERVER_INFO" "$1"; }
NODE=$(info node)
PORT=$(info port)
LLM_NAME=$(info served_model_name)
[ -z "$LLM_NAME" ] && LLM_NAME=$(info model)
if [ -z "$LLM_NAME" ]; then
  echo "ERROR: no model name recorded in $SERVER_INFO"
  exit 1
fi

export CONCURRENCY=${CONCURRENCY:-24}
export MAX_TOKENS=${MAX_TOKENS:-4096}
HEALTH_URL="http://${NODE}:${PORT}/health"
MODELS_URL="http://${NODE}:${PORT}/v1/models"

echo "Using LLM:    $LLM_NAME"
echo "Using server: http://${NODE}:${PORT}"
echo "Client:       $CLIENT"

# -------------------------
# Wait for server to be ready (model loaded)
# -------------------------
echo "Waiting for vLLM server to become healthy..."
WAIT_SECS=0
MAX_WAIT=1800   # 30 minutes for model download + load
until curl -sf --max-time 5 "$HEALTH_URL" > /dev/null 2>&1; do
  if [ $WAIT_SECS -ge $MAX_WAIT ]; then
    echo "ERROR: vLLM server did not become healthy after ${MAX_WAIT}s"
    exit 1
  fi
  sleep 10
  WAIT_SECS=$((WAIT_SECS + 10))
  echo "  ...still waiting (${WAIT_SECS}s)"
done
echo "Server is healthy after ${WAIT_SECS}s"

# Check the server actually serves the model we are about to request
SERVED=$(curl -sf --max-time 10 "$MODELS_URL" | python -c "import json,sys; print('\n'.join(m['id'] for m in json.load(sys.stdin)['data']))")
echo "Server serves: $SERVED"
if ! printf '%s\n' "$SERVED" | grep -qxF "$LLM_NAME"; then
  echo "ERROR: server does not serve '$LLM_NAME'"
  exit 1
fi

# -------------------------
# Loop over input files
# -------------------------
shopt -s nullglob
INPUT_FILES=( "$INPUT_DIR"/*.jsonl "$INPUT_DIR"/*.json )

if [ ${#INPUT_FILES[@]} -eq 0 ]; then
  echo "ERROR: no .jsonl or .json files found in $INPUT_DIR"
  exit 1
fi
echo "Found ${#INPUT_FILES[@]} input file(s) in $INPUT_DIR"

DONE_DIR="$OUTPUT_DIR/.done"
mkdir -p "$DONE_DIR"
FAILED=0

for INPUT_FILE in "${INPUT_FILES[@]}"; do
  BASENAME=$(basename "$INPUT_FILE")
  STEM="${BASENAME%.*}"
  OUTPUT_FILE="$OUTPUT_DIR/${STEM}_predictions.jsonl"
  DONE_MARKER="$DONE_DIR/${BASENAME}.done"

  echo ""
  echo "========================================"
  echo "File:   $INPUT_FILE"
  echo "Output: $OUTPUT_FILE"
  echo "========================================"

  if [ -f "$DONE_MARKER" ]; then
    echo "[Skip] Already completed (marker exists): $DONE_MARKER"
    continue
  fi

  START_TS=$(date +%s)
  python "$CLIENT" \
    --input_file "$INPUT_FILE" \
    --output_file "$OUTPUT_FILE" \
    --server_info "$SERVER_INFO"
  RC=$?
  END_TS=$(date +%s)
  ELAPSED=$((END_TS - START_TS))

  if [ $RC -eq 0 ]; then
    touch "$DONE_MARKER"
    echo "[Done] $BASENAME in ${ELAPSED}s"
  else
    FAILED=$((FAILED + 1))
    echo "[Fail] $BASENAME exited with code $RC after ${ELAPSED}s; re-submit to retry the failed rows"
  fi
done

echo ""
echo "Finished batch at $(date) ($FAILED file(s) with failed requests)"
[ $FAILED -eq 0 ] || exit 1