#!/usr/bin/env bash
# Score one system's TekGen outputs with Text2KGBench's own evaluation script, unchanged.
#
#   bash benchmarks/text2kgbench/run_tekgen_eval.sh tekgen/Qwen3-8B-GO-KGC ../Text2KGBench
#
# <system dir> is the --out folder of tekgen_to_t2k.py (it holds eval_config.json);
# <Text2KGBench> is the cloned repository. Scores go to <system dir>/eval_metrics/; the
# script's per-sentence printout goes to <system dir>/run_eval.log. Needs nltk with punkt_tab.
set -euo pipefail
SYS=$(cd "${1:?usage: run_tekgen_eval.sh <system dir> <Text2KGBench repo>}" && pwd)
T2K=$(cd "${2:?usage: run_tekgen_eval.sh <system dir> <Text2KGBench repo>}" && pwd)
[ -f "$SYS/eval_config.json" ] || { echo "no $SYS/eval_config.json; run tekgen_to_t2k.py first"; exit 1; }
[ -f "$T2K/src/evaluation/run_eval.py" ] || { echo "no run_eval.py in $T2K/src/evaluation"; exit 1; }
python -c "import nltk; nltk.data.find('tokenizers/punkt_tab')" 2>/dev/null \
  || python -m nltk.downloader -q punkt_tab punkt
rm -f "$SYS"/eval_metrics/*.jsonl          # run_eval.py appends to its average file
mkdir -p "$SYS/eval_metrics"
( cd "$T2K/src/evaluation" && python run_eval.py --eval_config_path "$SYS/eval_config.json" ) > "$SYS/run_eval.log"
echo "scores: $SYS/eval_metrics/ont_llm_avg_stats.jsonl"
tail -1 "$SYS/eval_metrics/ont_llm_avg_stats.jsonl" | python -c "
import json, sys; r = json.loads(sys.stdin.read())
print('global, all test sentences:', ', '.join(f'{k[4:]} {float(v):.2f}' for k, v in r.items() if k.startswith('avg_')))"
