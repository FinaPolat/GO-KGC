#!/bin/bash
#SBATCH -J gokgc_openai
#SBATCH -N 1
#SBATCH -p rome                  # CPU partition: API calls need no GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 02:15:00
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

set -u

# -------------------------
# GO-KGC pipeline with an OpenAI model, for every category of a split, then evaluate.py.
#
# Usage (from the repository root):
#   sbatch scripts/slurm/run_gokgc_openai.sh <split_dir> <out_root> <model> [-- pipeline options]
#
#   <split_dir>   a folder built by prepare_data.py, e.g. data/test: its categories.txt
#                 gives the categories, docs/<category> and ontologies/<category> the input
#   <out_root>    one output folder per category, e.g. kg_out_openai/test/gpt-4.1
#   <model>       OpenAI model name, e.g. gpt-4.1
#   -- options    passed to every `pipeline.py run` (not --ontology, --out_dir, --api,
#                 --model); default: --kb dictionary with the linking data's dictionary
#
# Examples:
#   sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1
#   sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1 -- \
#       --kb wikipedia --user_agent "GO-KGC/1.0 (you@example.org)"
#   CATEGORIES="1_Airport 2_Airport" sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test kg_out_openai/test/gpt-4.1 gpt-4.1
#   CONCURRENCY=4 MAX_TOKENS=16000 REASONING_EFFORT=low sbatch scripts/slurm/run_gokgc_openai.sh data/go-kgc/documents/test \
#       kg_out_openai/test/o4-mini o4-mini          # a reasoning model
#   API_URL=https://llmproxy.uva.nl/v1 MAX_TOKENS=16000 REASONING_EFFORT=low sbatch scripts/slurm/run_gokgc_openai.sh \
#       data/go-kgc/documents/test kg_out_api/test/<model> <model>   # another OpenAI-compatible API,
#                                                   # e.g. a LiteLLM proxy (Claude, Gemini, ...)
#
# Writes <out_root>/<category>/ (kg.ttl, prov.ttl, report.json, ...) per category, then
# scores them all with evaluate.py into results/<split>_<model>/ (set RESULTS to change,
# EVALUATE=0 to skip). A rerun of the same command sends only the requests that are not
# in each category's llm_cache.jsonl yet, so resubmit after a failure or a time-out.
#
# The API key is read from ~/.openai_api_key (one line, chmod 600), unless
# OPENAI_API_KEY is already set in the environment you submit from. It is never
# written into this script, the job log or report.json.
#
# Optional settings, set on the command line:
#   CATEGORIES="..."  CONCURRENCY=8  MAX_TOKENS=4096  REASONING_EFFORT=low
#   API_URL=https://.../v1  (an OpenAI-compatible API instead of api.openai.com; the key in
#                            OPENAI_API_KEY or ~/.openai_api_key is then that API's key)
#   RESULTS=results/...  EVALUATE=0  HIERARCHY=data/go-kgc/ontology/hierarchy.xml
# -------------------------

SPLIT=${1:-}
OUT_ROOT=${2:-}
MODEL_NAME=${3:-}
shift $(( $# < 3 ? $# : 3 ))
if [ "${1:-}" = "--" ]; then shift; fi
EXTRA=( "$@" )

HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
ROOT=${ROOT:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || echo "$HERE")}   # the go-kgc repository
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
EVALUATOR=${EVALUATOR:-$ROOT/evaluation/evaluate.py}

if [ -z "$SPLIT" ] || [ -z "$OUT_ROOT" ] || [ -z "$MODEL_NAME" ]; then
  echo "Usage: sbatch scripts/slurm/run_gokgc_openai.sh <split_dir> <out_root> <model> [-- pipeline options]"
  exit 1
fi
if [ ! -f "$SPLIT/categories.txt" ]; then
  echo "ERROR: $SPLIT/categories.txt not found: is $SPLIT a folder built by prepare_data.py?"
  exit 1
fi
for opt in "${EXTRA[@]}"; do
  case "$opt" in
    --ontology|--out_dir|--api|--model|--server_info|--url)
      echo "ERROR: do not pass $opt; this script sets it (per category, or from <model>)"
      exit 1;;
  esac
done
# default linking: offline BM25 over the linking data's candidate dictionary
if [[ " ${EXTRA[*]:-} " != *" --kb "* ]]; then
  EXTRA+=( --kb dictionary --dictionary data/go-kgc/kb/entities.json )
fi
mkdir -p "$OUT_ROOT"

# API key: never written into this script or the job log
if [ -n "${OPENAI_API_KEY:-}" ]; then
  KEY_SOURCE="the OPENAI_API_KEY variable of the shell you submitted from"
elif [ -f "$HOME/.openai_api_key" ]; then
  export OPENAI_API_KEY=$(tr -d '[:space:]' < "$HOME/.openai_api_key")
  KEY_SOURCE="~/.openai_api_key"
else
  echo "ERROR: set OPENAI_API_KEY or put the key in ~/.openai_api_key (chmod 600)"
  exit 1
fi

if command -v module > /dev/null 2>&1; then
  module purge
  module load 2025
fi
GOKGC_ENV=${GOKGC_ENV:-$HOME/.venv}       # the Python environment with go-kgc installed (pip install -e .)
[ -f "$GOKGC_ENV/bin/activate" ] && source "$GOKGC_ENV/bin/activate"
ERR=$(python -c "import go_kgc.pipeline" 2>&1) || {
  echo "ERROR: cannot import go_kgc with $(command -v python) (ROOT=$ROOT, GOKGC_ENV=$GOKGC_ENV):"
  echo "$ERR" | tail -3
  echo "Submit from the repository root (or set ROOT=/path/to/GO-KGC), and set GOKGC_ENV to the"
  echo "environment where you ran 'pip install -e .' if it is not ~/.venv."
  exit 1
}

CONCURRENCY=${CONCURRENCY:-8}
MAX_TOKENS=${MAX_TOKENS:-4096}
API_URL=${API_URL:-https://api.openai.com/v1}
API_URL=${API_URL%/}
API_URL=${API_URL%/chat/completions}
MODEL_OPTS=( --api openai --model "$MODEL_NAME" --concurrency "$CONCURRENCY" --max_tokens "$MAX_TOKENS"
             --url "$API_URL/chat/completions" )
[ -n "${REASONING_EFFORT:-}" ] && MODEL_OPTS+=( --reasoning_effort "$REASONING_EFFORT" )

if [ -n "${CATEGORIES:-}" ]; then
  read -r -a CATS <<< "$CATEGORIES"
else
  mapfile -t CATS < <(grep -v '^[[:space:]]*$' "$SPLIT/categories.txt")
fi

echo "Starting GO-KGC with OpenAI at $(date) on $(hostname)"
echo "model=$MODEL_NAME api=$API_URL concurrency=$CONCURRENCY max_tokens=$MAX_TOKENS reasoning_effort=${REASONING_EFFORT:-none}"
echo "split=$SPLIT (${#CATS[@]} categories) -> $OUT_ROOT"
echo "pipeline options: ${EXTRA[*]}"

# Fail fast if this node cannot reach the API (some clusters block outbound traffic
# from compute nodes). pipeline.py then also checks the key and the model name.
if ! python -c "import urllib.request; urllib.request.urlopen('$API_URL/models', timeout=15)" 2>/tmp/net_err_$$; then
  if ! grep -q "HTTP Error 40[13]" /tmp/net_err_$$; then   # 401/403 = reachable, just no key sent
    echo "ERROR: cannot reach $API_URL from $(hostname):"
    cat /tmp/net_err_$$
    rm -f /tmp/net_err_$$
    exit 1
  fi
fi
rm -f /tmp/net_err_$$

# Check the key and the model once (free: GET /v1/models/<model>), so a wrong key or model
# name stops the job here instead of failing in every category
echo "API key from: $KEY_SOURCE"
CHECK=$(python - "$MODEL_NAME" "$API_URL" <<'PYEOF'
import json, os, sys, urllib.request, urllib.error
model, base = sys.argv[1], sys.argv[2]
headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20)
try:
    get(f"{base}/models/{model}")
    print("ok")
except urllib.error.HTTPError as e:
    if e.code in (403, 404, 405):   # a proxy that does not allow that route (e.g. LiteLLM): look in the list
        try:
            names = [m.get("id") for m in json.load(get(f"{base}/models")).get("data", [])]
            print("ok" if model in names else "404 " + ", ".join(sorted(n for n in names if n)[:40]))
        except Exception as e2:
            print(f"error {e2}")
    else:
        print(e.code)
except Exception as e:
    print(f"error {e}")
PYEOF
)
case "$CHECK" in
  ok) echo "API key and model $MODEL_NAME: ok";;
  401) echo "ERROR: the API key was refused (401). It came from $KEY_SOURCE."
       echo "  If that is the shell variable, run 'unset OPENAI_API_KEY' and resubmit to use ~/.openai_api_key;"
       echo "  otherwise put a valid key in ~/.openai_api_key."
       exit 1;;
  404*) echo "ERROR: model '$MODEL_NAME' is not available for this key at $API_URL. Check the name."
       [ "${CHECK#404 }" != "$CHECK" ] && echo "  Available: ${CHECK#404 }"
       exit 1;;
  *)   echo "ERROR: API check failed: $CHECK"
       exit 1;;
esac

FAILED=()
for CAT in "${CATS[@]}"; do
  echo ""
  echo "========================================"
  echo "Category: $CAT"
  echo "========================================"
  if [ ! -d "$SPLIT/docs/$CAT" ] || [ ! -d "$SPLIT/ontologies/$CAT" ]; then
    echo "ERROR: $SPLIT/docs/$CAT or $SPLIT/ontologies/$CAT missing"
    FAILED+=( "$CAT" )
    continue
  fi
  START_TS=$(date +%s)
  python -m go_kgc.pipeline run "$SPLIT/docs/$CAT" \
      --ontology "$SPLIT/ontologies/$CAT" \
      --out_dir "$OUT_ROOT/$CAT" \
      "${MODEL_OPTS[@]}" "${EXTRA[@]}"
  RC=$?
  echo "[Time] $(( $(date +%s) - START_TS ))s, exit code $RC"
  [ $RC -ne 0 ] && FAILED+=( "$CAT" )
done

echo ""
echo "Pipeline finished at $(date): $(( ${#CATS[@]} - ${#FAILED[@]} )) of ${#CATS[@]} categories complete"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "[Incomplete] ${FAILED[*]}"
  echo "Resubmit the same command (answers already received are cached), or only these with"
  echo "  CATEGORIES=\"${FAILED[*]}\" sbatch scripts/slurm/run_gokgc_openai.sh $SPLIT $OUT_ROOT $MODEL_NAME ..."
fi

# Evaluate everything in <out_root> (also with failed categories: what is there is scored,
# missing answers count as misses; rerun after completing them for final numbers)
if [ "${EVALUATE:-1}" = "1" ] && [ -f "$EVALUATOR" ] && [ -f "$SPLIT/documents_source.jsonl" ]; then
  SAFE_MODEL=$(echo "$MODEL_NAME" | sed 's/[^A-Za-z0-9._-]/-/g')
  RESULTS=${RESULTS:-results/$(basename "$SPLIT")_${SAFE_MODEL}}
  HIERARCHY=${HIERARCHY:-$ROOT/data/go-kgc/ontology/hierarchy.xml}
  HOPT=()
  [ -f "$HIERARCHY" ] && HOPT=( --hierarchy_xml "$HIERARCHY" )
  echo ""
  echo "Evaluating -> $RESULTS"
  python "$EVALUATOR" --run_dir "$OUT_ROOT" --source "$SPLIT/documents_source.jsonl" \
      --output_dir "$RESULTS" "${HOPT[@]}" > /dev/null \
    && echo "Scores: $RESULTS/report.txt" \
    || echo "WARNING: evaluate.py failed; run it by hand"
fi

[ ${#FAILED[@]} -eq 0 ] || exit 1