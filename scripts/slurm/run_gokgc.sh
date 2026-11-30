#!/bin/bash
#SBATCH -J gokgc_run
#SBATCH -N 1
#SBATCH -t 03:00:00
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

set -u

# -------------------------
# Runs the GO-KGC pipeline against a vLLM server started by serve_vllm.sh (the joint
# model does extraction and linking). Submit from the repository root.
#
# A whole split, every category with its own ontology and output folder:
#   sbatch scripts/slurm/run_gokgc.sh --split <split_dir> <server_info.json> <out_root> -- [pipeline options]
#
#   <split_dir>         built by prepare_data.py, e.g. data/go-kgc/documents/dev: docs/<category>/,
#                       ontologies/<category>/, categories.txt
#   <out_root>          one folder per category: <out_root>/<category>/kg.ttl, ...
#   pipeline options    everything after --, except --ontology (taken per category), e.g.
#                       --kb dictionary --dictionary data/go-kgc/kb/entities.json
#   CATEGORIES="1_Airport 2_Airport" sbatch ...   runs only these categories
#
#   After the last category, evaluate.py scores everything in <out_root> against
#   <split_dir>/documents_source.jsonl into results/<split>_<model>/ (report.txt,
#   scores.json, ...), with data/go-kgc/ontology/hierarchy.xml for SS if it exists.
#   Settings: RESULTS=<folder> (where the scores go), EVALUATE=0 (no scoring),
#   HIERARCHY=<file> (another hierarchy.xml).
#
#   sbatch scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/dev server_registry/server_info_<JOB>.json kg_out/dev -- \
#       --kb dictionary --dictionary data/go-kgc/kb/entities.json
#
# One input:
#   sbatch scripts/slurm/run_gokgc.sh <server_info.json> <out_dir> <input> [<input> ...] -- [pipeline options]
#
#   <out_dir>           kg.ttl, prov.ttl, extraction_predictions.jsonl, triplets.jsonl,
#                       linking_predictions.jsonl, report.json
#   <input>             .txt/.md files or folders
#   pipeline options    everything after --, at least --ontology and --kb
#
#   sbatch scripts/slurm/run_gokgc.sh server_registry/server_info_<JOB>.json kg_out/dev/1_Airport \
#       data/go-kgc/documents/dev/docs/1_Airport -- \
#       --ontology data/go-kgc/documents/dev/ontologies/1_Airport \
#       --kb dictionary --dictionary data/go-kgc/kb/entities.json
#
# Online linking: --kb wikipedia --user_agent "GO-KGC/1.0 (you@uni.nl)" instead of the
# dictionary options, on a node that reaches Wikipedia.
#
# The job waits for the server (info file, health, served model), so submit it right after
# serve_vllm.sh; the server's time limit must cover this job. Rerunning the same command
# sends only the requests that are not yet in <out_dir>/llm_cache.jsonl.
# -------------------------

usage() {
  echo "Usage: sbatch scripts/slurm/run_gokgc.sh --split <split_dir> <server_info.json> <out_root> -- [pipeline options]"
  echo "   or: sbatch scripts/slurm/run_gokgc.sh <server_info.json> <out_dir> <input> [<input> ...] -- [pipeline options]"
  exit 1
}

SPLIT_DIR=""
if [ "${1:-}" = "--split" ]; then
  SPLIT_DIR=${2:-}
  SERVER_INFO=${3:-}
  OUT_DIR=${4:-}
  shift 4 2>/dev/null || usage
  [ -z "$SPLIT_DIR" ] || [ -z "$SERVER_INFO" ] || [ -z "$OUT_DIR" ] && usage
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] && [ "$1" != "--" ] && [[ "$1" != -* ]] && { echo "ERROR: unexpected argument '$1' (put pipeline options after --)"; usage; }
  for a in "$@"; do
    [ "$a" = "--ontology" ] && { echo "ERROR: with --split, the ontology is taken per category from $SPLIT_DIR/ontologies/<category>; leave out --ontology"; exit 1; }
  done
  [ -d "$SPLIT_DIR/docs" ] && [ -d "$SPLIT_DIR/ontologies" ] || { echo "ERROR: $SPLIT_DIR has no docs/ and ontologies/ (build it with prepare_data.py)"; exit 1; }
else
  SERVER_INFO=${1:-}
  OUT_DIR=${2:-}
  shift 2 2>/dev/null || true
  INPUTS=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do INPUTS+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  [ -z "$SERVER_INFO" ] || [ -z "$OUT_DIR" ] || [ ${#INPUTS[@]} -eq 0 ] && usage
fi

HERE=${SLURM_SUBMIT_DIR:-$(pwd)}
ROOT=${ROOT:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || echo "$HERE")}   # the go-kgc repository
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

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

echo "Starting GO-KGC run at $(date)"
echo "Waiting for server info file: $SERVER_INFO"
WAIT_SECS=0
until [ -f "$SERVER_INFO" ]; do
  [ $WAIT_SECS -ge 12800 ] && { echo "ERROR: no $SERVER_INFO after ${WAIT_SECS}s"; exit 1; }
  sleep 10; WAIT_SECS=$((WAIT_SECS + 10))
done

info() { python -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ''))" "$SERVER_INFO" "$1"; }
NODE=$(info node); PORT=$(info port)
LLM_NAME=$(info served_model_name); [ -z "$LLM_NAME" ] && LLM_NAME=$(info model)

echo "Waiting for the vLLM server on ${NODE}:${PORT} ..."
WAIT_SECS=0
until curl -sf --max-time 5 "http://${NODE}:${PORT}/health" > /dev/null 2>&1; do
  [ $WAIT_SECS -ge 1800 ] && { echo "ERROR: server not healthy after ${WAIT_SECS}s"; exit 1; }
  sleep 10; WAIT_SECS=$((WAIT_SECS + 10))
done
SERVED=$(curl -sf --max-time 10 "http://${NODE}:${PORT}/v1/models" | python -c "import json,sys; print('\n'.join(m['id'] for m in json.load(sys.stdin)['data']))")
if ! printf '%s\n' "$SERVED" | grep -qxF "$LLM_NAME"; then
  echo "ERROR: server serves '$SERVED', not '$LLM_NAME'"; exit 1
fi
echo "Server is up and serves $LLM_NAME"

if [ -z "$SPLIT_DIR" ]; then
  python -m go_kgc.pipeline run "${INPUTS[@]}" --server_info "$SERVER_INFO" --out_dir "$OUT_DIR" "$@"
  RC=$?
  echo "Finished at $(date) with exit code $RC"
  exit $RC
fi

# --split: every category of the split
if [ -n "${CATEGORIES:-}" ]; then
  read -r -a CATS <<< "$CATEGORIES"
elif [ -f "$SPLIT_DIR/categories.txt" ]; then
  mapfile -t CATS < <(grep -v '^\s*$' "$SPLIT_DIR/categories.txt")
else
  mapfile -t CATS < <(cd "$SPLIT_DIR/docs" && ls -d */ | sed 's#/$##')
fi
echo "Split $SPLIT_DIR: ${#CATS[@]} categories -> $OUT_DIR/<category>/"

FAILED=()
N=0
for CAT in "${CATS[@]}"; do
  N=$((N + 1))
  echo ""
  echo "======== [$N/${#CATS[@]}] $CAT ========"
  if [ ! -d "$SPLIT_DIR/docs/$CAT" ] || [ ! -d "$SPLIT_DIR/ontologies/$CAT" ]; then
    echo "[Fail] $CAT: $SPLIT_DIR/docs/$CAT or $SPLIT_DIR/ontologies/$CAT not found"
    FAILED+=("$CAT"); continue
  fi
  python -m go_kgc.pipeline run "$SPLIT_DIR/docs/$CAT" --ontology "$SPLIT_DIR/ontologies/$CAT" \
      --server_info "$SERVER_INFO" --out_dir "$OUT_DIR/$CAT" "$@"
  RC=$?
  [ $RC -eq 0 ] || { echo "[Fail] $CAT exited with code $RC"; FAILED+=("$CAT"); }
done

echo ""
echo "Finished at $(date): $((${#CATS[@]} - ${#FAILED[@]})) of ${#CATS[@]} categories done"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Failed: ${FAILED[*]}"
  echo "Rerun the same command to retry (requests already answered are not sent again),"
  echo "or only these: CATEGORIES=\"${FAILED[*]}\" sbatch scripts/slurm/run_gokgc.sh --split ..."
fi

# Evaluate everything in <out_root>. Also after failed categories: what is there is scored
# and missing answers count as misses, so rerun once the failed ones are complete.
EVALUATOR=${EVALUATOR:-$ROOT/evaluation/evaluate.py}
if [ "${EVALUATE:-1}" = "1" ]; then
  if [ ! -f "$EVALUATOR" ]; then
    echo "Not evaluated: $EVALUATOR not found"
  elif [ ! -f "$SPLIT_DIR/documents_source.jsonl" ]; then
    echo "Not evaluated: $SPLIT_DIR/documents_source.jsonl not found (built by prepare_data.py)"
  else
    SAFE_MODEL=$(basename "$LLM_NAME" | sed 's/[^A-Za-z0-9._-]/-/g')   # FinaPolat/X -> X
    RESULTS=${RESULTS:-results/$(basename "$SPLIT_DIR")_${SAFE_MODEL}}
    HIERARCHY=${HIERARCHY:-$ROOT/data/go-kgc/ontology/hierarchy.xml}
    HOPT=()
    [ -f "$HIERARCHY" ] && HOPT=(--hierarchy_xml "$HIERARCHY")
    echo ""
    echo "Evaluating $OUT_DIR -> $RESULTS"
    if python "$EVALUATOR" --run_dir "$OUT_DIR" --source "$SPLIT_DIR/documents_source.jsonl" \
        --output_dir "$RESULTS" "${HOPT[@]}" > /dev/null; then
      echo "Scores: $RESULTS/report.txt"
    else
      echo "WARNING: evaluate.py failed; run it by hand:"
      echo "  python $EVALUATOR --run_dir $OUT_DIR --source $SPLIT_DIR/documents_source.jsonl --output_dir $RESULTS"
    fi
  fi
fi

[ ${#FAILED[@]} -eq 0 ] || exit 1