#!/bin/bash
#SBATCH -J openai_inference
#SBATCH -N 1
#SBATCH -p rome                  # CPU partition: API calls need no GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 00:05:00
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

set -u

# -------------------------
# Usage:
#   sbatch evaluation/component/run_openai_inference.sh <input_dir> <output_dir> <model> [id_field] [json]
#
#   <input_dir>   folder with the .jsonl prompt files to run (every .jsonl in it is run),
#                 e.g. links to the release's prompts/extraction/test.jsonl
#   <output_dir>  one folder per model, e.g. predictions/gpt-5.1
#   <model>       OpenAI model name, e.g. gpt-5.1
#   [id_field]    field with each row's unique ID; default index. Use mention_id for the
#                 entity-linking files (one row per mention)
#   [json]        1 = JSON mode (default, for the extraction prompts), 0 = plain text
#                 (for prompts whose answer isn't JSON, e.g. entity linking)
#
# Examples:
#   sbatch evaluation/component/run_openai_inference.sh eval_inputs predictions/gpt-5.1 gpt-5.1
#   sbatch evaluation/component/run_openai_inference.sh test_only predictions/gpt-6-luna-linking gpt-6-luna mention_id 0
#
# For each input file <stem>.jsonl it writes:
#   <stem>_<model>_responses.jsonl        responses, with "prediction", "target" and
#                                         "finish_reason" as in the vLLM client: score it
#                                         directly with evaluate_all.py --source <full file>
#   <stem>_<model>_responses.errors.jsonl failed requests, retried on the next run
#
# The API key is read from ~/.openai_api_key (one line, chmod 600), unless
# OPENAI_API_KEY is already set in the environment you submit from.
#
# Optional settings, set on the command line:
#   CONCURRENCY=16 MAX_OUTPUT_TOKENS=4000 TEMPERATURE=0 sbatch evaluation/component/run_openai_inference.sh ...
#   API_URL=https://llmproxy.uva.nl/v1   another OpenAI-compatible API (e.g. a LiteLLM proxy
#                                        serving Claude); uses chat completions, and the key in
#                                        OPENAI_API_KEY or ~/.openai_api_key is that API's key
#   REASONING_EFFORT=low|medium|high     for reasoning models; raise MAX_OUTPUT_TOKENS (16000)
#
#   API_URL=https://llmproxy.uva.nl/v1 REASONING_EFFORT=low MAX_OUTPUT_TOKENS=16000 CONCURRENCY=8 \
#       sbatch evaluation/component/run_openai_inference.sh eval_inputs predictions/<model> <model>
# -------------------------

INPUT_DIR=${1:-}
OUTPUT_DIR=${2:-}
MODEL_NAME=${3:-}
ID_FIELD=${4:-index}
JSON_MODE=${5:-1}
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
if [ -z "${SCRIPT_DIR:-}" ]; then          # the repository root, or evaluation/component/ itself
  SCRIPT_DIR=$HERE/evaluation/component
  [ -f "$SCRIPT_DIR/run_openai_inference.py" ] || SCRIPT_DIR=$HERE
fi

if [ -z "$INPUT_DIR" ] || [ -z "$OUTPUT_DIR" ] || [ -z "$MODEL_NAME" ]; then
  echo "Usage: sbatch evaluation/component/run_openai_inference.sh <input_dir> <output_dir> <model> [id_field] [json 1/0]"
  exit 1
fi
if [ ! -f "$SCRIPT_DIR/run_openai_inference.py" ]; then
  echo "ERROR: $SCRIPT_DIR/run_openai_inference.py not found (submit from the repository root, or set SCRIPT_DIR)"
  exit 1
fi
if [ ! -d "$INPUT_DIR" ]; then
  echo "ERROR: input dir does not exist: $INPUT_DIR"
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

# API key: never written into this script or the job log
if [ -z "${OPENAI_API_KEY:-}" ]; then
  if [ -f "$HOME/.openai_api_key" ]; then
    export OPENAI_API_KEY=$(tr -d '[:space:]' < "$HOME/.openai_api_key")
  else
    echo "ERROR: set OPENAI_API_KEY or put the key in ~/.openai_api_key (chmod 600)"
    exit 1
  fi
fi

module purge
module load 2025

source $HOME/.venv/bin/activate     # needs the openai package

export MODEL="$MODEL_NAME"
export CONCURRENCY=${CONCURRENCY:-16}
export MAX_OUTPUT_TOKENS=${MAX_OUTPUT_TOKENS:-4000}
export MAX_RETRIES=${MAX_RETRIES:-5}
export REASONING_EFFORT=${REASONING_EFFORT:-}
if [ -n "${API_URL:-}" ]; then
  API_URL=${API_URL%/}
  export OPENAI_BASE_URL="$API_URL"
  export ENDPOINT=chat
else
  API_URL=https://api.openai.com/v1
  export ENDPOINT=${ENDPOINT:-responses}
fi
TEMPERATURE=${TEMPERATURE:-0}
if [ "$JSON_MODE" != "0" ] && [ "$JSON_MODE" != "1" ]; then
  echo "ERROR: the 5th argument (json) must be 1 or 0, got '$JSON_MODE'"
  exit 1
fi
JSON_FLAG=""
[ "$JSON_MODE" = "1" ] && JSON_FLAG="--json"

echo "Starting OpenAI inference at $(date)"
echo "model=$MODEL api=$API_URL endpoint=$ENDPOINT reasoning_effort=${REASONING_EFFORT:-none} concurrency=$CONCURRENCY max_output_tokens=$MAX_OUTPUT_TOKENS temperature=$TEMPERATURE json=$JSON_MODE id_field=$ID_FIELD"

# Fail fast if this node cannot reach the API (some clusters block outbound traffic
# from compute nodes)
if ! python -c "import urllib.request; urllib.request.urlopen('$API_URL/models', timeout=15)" 2>/tmp/net_err_$$; then
  if ! grep -q "HTTP Error 40[13]" /tmp/net_err_$$; then   # 401/403 = reachable, just no key sent
    echo "ERROR: cannot reach $API_URL from $(hostname):"
    cat /tmp/net_err_$$
    exit 1
  fi
fi
rm -f /tmp/net_err_$$

shopt -s nullglob
INPUT_FILES=( "$INPUT_DIR"/*.jsonl )
if [ ${#INPUT_FILES[@]} -eq 0 ]; then
  echo "ERROR: no .jsonl files in $INPUT_DIR"
  exit 1
fi
echo "Found ${#INPUT_FILES[@]} input file(s) in $INPUT_DIR"

FAILED=0
SAFE_MODEL=$(echo "$MODEL" | sed 's/[^A-Za-z0-9._-]/-/g')   # as in run_openai_inference.py

for INPUT_FILE in "${INPUT_FILES[@]}"; do
  STEM=$(basename "$INPUT_FILE" .jsonl)
  RESPONSES="$OUTPUT_DIR/${STEM}_${SAFE_MODEL}_responses.jsonl"
  ERRORS="$OUTPUT_DIR/${STEM}_${SAFE_MODEL}_responses.errors.jsonl"

  echo ""
  echo "========================================"
  echo "File:   $INPUT_FILE"
  echo "Output: $RESPONSES"
  echo "========================================"

  START_TS=$(date +%s)
  python "$SCRIPT_DIR/run_openai_inference.py" \
    --input_file "$INPUT_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --temperature "$TEMPERATURE" \
    --index_field "$ID_FIELD" \
    $JSON_FLAG
  RC=$?
  echo "[Time] $(( $(date +%s) - START_TS ))s"

  N_IN=$(grep -c . "$INPUT_FILE")
  N_OUT=0
  [ -f "$RESPONSES" ] && N_OUT=$(grep -c . "$RESPONSES")
  N_ERR=0
  [ -f "$ERRORS" ] && N_ERR=$(grep -c . "$ERRORS")
  echo "[Check] $N_OUT of $N_IN rows answered, $N_ERR failed"
  if [ $RC -ne 0 ] || [ "$N_OUT" -lt "$N_IN" ]; then
    echo "[Incomplete] exit code $RC; resubmit the same command to retry the missing rows"
    FAILED=$((FAILED + 1))
  fi
done

echo ""
echo "Finished at $(date) ($FAILED file(s) incomplete)"
[ $FAILED -eq 0 ] || exit 1