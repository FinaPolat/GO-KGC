#!/usr/bin/env bash
# Maintainer script: run the app with each GGUF quantization on a split of data/ and score
# it with evaluate.py, for the model card's table. Not part of the app.
#
#   MODEL_BASE=gokgc-local bash ollama/eval_quants.sh data/dev     # local models from `build`
#   bash ollama/eval_quants.sh data/dev                             # the published ones (hf.co)
#   BASELINE=results/dev_Qwen3-8B-GO-KGC-sft-joint-epoch1 bash ollama/eval_quants.sh data/dev
#
# Run from the repository root, on a machine with Ollama running (a GPU node: Ollama installs without
# root, see docs/ollama.md). For each quantization Q, every category goes through
# kg_app.py into $OUT_ROOT/<split>/<Q>/<category>, evaluate.py scores the split into
# $RESULTS/<split>_ollama_<Q>, and the table goes to $WORK/eval_table.md, which
# `python quantization/gguf_tools.py hub-files ... --eval_table` puts into the model card.
#
# Settings (environment):
#   MODEL_BASE  Ollama name without the tag (default: hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf)
#   QUANTS      default "Q8_0 Q6_K Q4_K_M";  CATEGORIES: only these (default: categories.txt)
#   DICT        candidate dictionary (default: the dataset's data/go-kgc/kb/entities.json)
#   BASELINE    evaluate.py results of the original model (vLLM run of the same split), as
#               the table's first row
#   OUT_ROOT (kg_out_ollama), RESULTS (results), HIERARCHY (data/go-kgc/ontology/hierarchy.xml),
#   WORK (ollama_build), CONCURRENCY (default 4; raise with OLLAMA_NUM_PARALLEL)
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}   # the go-kgc repository

SPLIT_DIR=${1:?usage: eval_quants.sh <split_dir, e.g. data/dev>}
SPLIT=$(basename "$SPLIT_DIR")
MODEL_BASE=${MODEL_BASE:-hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf}
QUANTS=${QUANTS:-"Q8_0 Q6_K Q4_K_M"}
DICT=${DICT:-data/go-kgc/kb/entities.json}
OUT_ROOT=${OUT_ROOT:-kg_out_ollama}
RESULTS=${RESULTS:-results}
HIERARCHY=${HIERARCHY:-$ROOT/data/go-kgc/ontology/hierarchy.xml}
WORK=${WORK:-ollama_build}
CONCURRENCY=${CONCURRENCY:-4}
CATEGORIES=${CATEGORIES:-$(cat "$SPLIT_DIR/categories.txt")}

[ -f "$DICT" ] || { echo "dictionary not found: $DICT (set DICT)"; exit 1; }
mkdir -p "$RESULTS"
HIER_ARGS=(); [ -f "$HIERARCHY" ] && HIER_ARGS=(--hierarchy_xml "$HIERARCHY")

ROWS=()
[ -n "${BASELINE:-}" ] && ROWS+=("bf16 (vLLM)=$BASELINE")
FAILED=()
for Q in $QUANTS; do
  MODEL="$MODEL_BASE:$Q"
  echo "======== $MODEL"
  for CAT in $CATEGORIES; do
    echo "== $Q $CAT"
    python "$ROOT/apps/kg_app.py" "$SPLIT_DIR/docs/$CAT" --schema "$SPLIT_DIR/ontologies/$CAT" --dictionary "$DICT" \
        --model "$MODEL" --out "$OUT_ROOT/$SPLIT/$Q/$CAT" -- --concurrency "$CONCURRENCY" \
      || FAILED+=("$Q/$CAT")
  done
  python "$ROOT/evaluation/evaluate.py" --run_dir "$OUT_ROOT/$SPLIT/$Q" --source "$SPLIT_DIR/documents_source.jsonl" \
      "${HIER_ARGS[@]}" --output_dir "$RESULTS/${SPLIT}_ollama_$Q" > "$RESULTS/${SPLIT}_ollama_$Q.log" 2>&1 \
    || { echo "evaluate.py failed for $Q: see $RESULTS/${SPLIT}_ollama_$Q.log"; exit 1; }
  echo "scores: $RESULTS/${SPLIT}_ollama_$Q/report.txt"
  ROWS+=("$Q=$RESULTS/${SPLIT}_ollama_$Q")
done

python "$ROOT/quantization/summarize_eval.py" "${ROWS[@]}" --out "$WORK/eval_table.md"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "WARNING: requests failed in ${FAILED[*]}; run the same command again (answers are cached)"
  exit 1
fi
