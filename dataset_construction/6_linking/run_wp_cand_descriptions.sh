#!/bin/bash
#SBATCH -J wp_cand_descriptions
#SBATCH -N 1
#SBATCH -p rome                  # CPU partition: API calls need no GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 04:05:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=f.yilmazpolat@uva.nl

set -u

# -------------------------
# Usage:
#   sbatch run_wp_cand_descriptions.sh <cand_dir> <output_file>
#
#   <cand_dir>     folder with the candidate files from generate_wikipedia_candidates.py;
#                  every candidates_*.jsonl in it is used, e.g. candidates/
#   <output_file>  description dictionary to write, e.g. candidates/cand_descriptions_wp.json
#
# Fetches title, intro text, short description, Wikidata ID and disambiguation flag for every
# distinct candidate page (20 pages per request).
#
# Resuming: pages already in <output_file> are not fetched again, and the file is saved every
# 50 batches. If the job hits its time limit or some requests fail, resubmit the same command
# and it continues where it stopped.
#
# Optional settings, set on the command line:
#   LANG_CODE=en sbatch run_wp_cand_descriptions.sh ...
#   VENV=/other/venv sbatch ...   (default: $HOME/.venv, as in batch_client_inference.sh)
# -------------------------

CAND_DIR=${1:-}
OUTPUT_FILE=${2:-}
SCRIPT_DIR=${SCRIPT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}
LANG_CODE=${LANG_CODE:-en}
VENV=${VENV:-$HOME/.venv}

if [ -z "$CAND_DIR" ] || [ -z "$OUTPUT_FILE" ]; then
  echo "Usage: sbatch run_wp_cand_descriptions.sh <cand_dir> <output_file>"
  exit 1
fi
if [ ! -f "$SCRIPT_DIR/generate_wp_cand_descriptions.py" ]; then
  echo "ERROR: $SCRIPT_DIR/generate_wp_cand_descriptions.py not found (submit from its folder, or set SCRIPT_DIR)"
  exit 1
fi
if [ ! -d "$CAND_DIR" ]; then
  echo "ERROR: candidate dir does not exist: $CAND_DIR"
  exit 1
fi
mkdir -p "$(dirname "$OUTPUT_FILE")"

shopt -s nullglob
CAND_FILES=( "$CAND_DIR"/candidates_*.jsonl )
if [ ${#CAND_FILES[@]} -eq 0 ]; then
  echo "ERROR: no candidates_*.jsonl files in $CAND_DIR"
  exit 1
fi

# Loading modules (as in batch_client_inference.sh, without CUDA: this job needs no GPU)
module purge
module load 2025

# Manage environment (same as batch_client_inference.sh; needs requests and tqdm)
source "$VENV/bin/activate"

# one progress line per minute instead of a flood of updates in the job log
export TQDM_MININTERVAL=60
export PYTHONUNBUFFERED=1

echo "Starting Wikipedia description fetch at $(date) on $(hostname)"
echo "Candidate files (${#CAND_FILES[@]}):"
printf '  %s\n' "${CAND_FILES[@]}"
echo "Output: $OUTPUT_FILE"
if [ -f "$OUTPUT_FILE" ]; then
  echo "Output exists: resuming (pages already in it are skipped)"
fi

# Fail fast if this node cannot reach Wikipedia (some clusters block outbound traffic
# from compute nodes)
if ! python - "$LANG_CODE" <<'EOF' 2>/tmp/net_err_$$
import sys, urllib.request
req = urllib.request.Request(
    f"https://{sys.argv[1]}.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json",
    headers={"User-Agent": "WikipediaCandidateFetcher/2.0 (connectivity check)"})
urllib.request.urlopen(req, timeout=15)
EOF
then
  echo "ERROR: cannot reach $LANG_CODE.wikipedia.org from $(hostname):"
  cat /tmp/net_err_$$
  rm -f /tmp/net_err_$$
  exit 1
fi
rm -f /tmp/net_err_$$

START_TS=$(date +%s)
python "$SCRIPT_DIR/generate_wp_cand_descriptions.py" \
  --cand_files "${CAND_FILES[@]}" \
  --output_file "$OUTPUT_FILE" \
  --lang "$LANG_CODE"
RC=$?
echo "[Time] $(( $(date +%s) - START_TS ))s"

# Completeness check: every distinct candidate page must be in the output
python - "$OUTPUT_FILE" "${CAND_FILES[@]}" <<'EOF'
import sys, json
out, files = sys.argv[1], sys.argv[2:]
pages = set()
for path in files:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pages.update(str(c) for c in json.loads(line).get("candidates", []))
try:
    with open(out, encoding="utf-8") as f:
        desc = json.load(f)
except FileNotFoundError:
    desc = {}
missing = pages - set(desc)
print(f"[Check] {len(pages) - len(missing)} of {len(pages)} candidate pages fetched, {len(missing)} missing")
sys.exit(1 if missing else 0)
EOF
CHECK=$?

echo ""
if [ $RC -ne 0 ] || [ $CHECK -ne 0 ]; then
  echo "[Incomplete] exit code $RC; resubmit the same command to fetch the missing pages"
  echo "Finished at $(date)"
  exit 1
fi
echo "Finished at $(date): all candidate pages fetched"
