#!/bin/bash
#SBATCH -J gokgc_eval_components
#SBATCH -N 1
#SBATCH -p rome                  # CPU partition: scoring needs no GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
set -u
# -------------------------
# Score the component predictions of one model (extraction + linking on the gold prompts)
# for each split, with evaluation/evaluate.py:
#
#   sbatch scripts/slurm/eval_components.sh <prediction_dir> <results_dir> [splits]
#
#   <prediction_dir>  where batch_client_inference.sh wrote <split>_extraction_predictions.jsonl
#                     and <split>_linking_predictions.jsonl
#   <results_dir>     scores go to <results_dir>/components_<split>/
#   [splits]          default "dev test"
#
# Extra evaluate.py options can be given in EVAL_ARGS, e.g.
#   --export=ALL,EVAL_ARGS="--domains webnlg2020"
# Submit from the repository root.
# -------------------------
PRED=${1:?usage: eval_components.sh <prediction_dir> <results_dir> [splits]}
OUT=${2:?usage: eval_components.sh <prediction_dir> <results_dir> [splits]}
SPLITS=${3:-"dev test"}
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
DATA=${DATA:-$ROOT/data/go-kgc}
cd "$ROOT" || exit 1

if command -v module > /dev/null 2>&1; then module purge; module load 2025; fi
GOKGC_ENV=${GOKGC_ENV:-$HOME/.venv}
[ -f "$GOKGC_ENV/bin/activate" ] && source "$GOKGC_ENV/bin/activate"

STATUS=0
for SPLIT in $SPLITS; do
  EXT="$PRED/${SPLIT}_extraction_predictions.jsonl"
  LNK="$PRED/${SPLIT}_linking_predictions.jsonl"
  if [ ! -f "$EXT" ]; then echo "SKIP $SPLIT: no $EXT"; STATUS=1; continue; fi
  LINK_OPTS=()
  [ -f "$LNK" ] && LINK_OPTS=(--linking_predictions "$LNK" --linking_gold "$DATA/prompts/linking/$SPLIT.jsonl")
  echo "== $SPLIT: $PRED -> $OUT/components_$SPLIT"
  # shellcheck disable=SC2086
  python evaluation/evaluate.py --predictions "$EXT" --source "$DATA/data/$SPLIT.jsonl" "${LINK_OPTS[@]}" \
      --hierarchy_xml "$DATA/ontology/hierarchy.xml" --output_dir "$OUT/components_$SPLIT" ${EVAL_ARGS:-} \
      || STATUS=1
done
exit $STATUS
