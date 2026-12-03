#!/usr/bin/env bash
# GO-KGC quick start: one command to try the system on your own computer (macOS or Linux).
#
#   bash scripts/quickstart.sh              # check the setup, install, build a KG from examples/
#   bash scripts/quickstart.sh --category   # also: download the dataset (97 MB), run and score
#                                           #       one development category (1_Airport, 4 documents)
#   bash scripts/quickstart.sh --check      # only check Python, Ollama and memory; change nothing
#
# Settings (environment variables):
#   SIZE=8B|14B|32B          model size (default 8B, the recommended model)
#   QUANT=Q4_K_M|Q6_K|Q8_0   quantization (default Q4_K_M, the smallest)
#   CONCURRENCY=N            requests sent at the same time (default: 4, or 1 with < 16 GB RAM)
#   CATEGORY=1_Airport       the category for --category (any folder of data/go-kgc/documents/dev/docs)
#   PYTHON=python3.12        the Python to create .venv with (default: the newest 3.10+ found)
#   OLLAMA_HOST=host:port    another Ollama server (default: localhost:11434)
#
# Each step prints how long it took; the last lines are a summary.
# Works with the bash of macOS (3.2). Safe to rerun: finished steps are skipped or fast.
set -u
cd "$(dirname "$0")/.." || exit 1

SIZE=${SIZE:-8B}; QUANT=${QUANT:-Q4_K_M}; CATEGORY=${CATEGORY:-1_Airport}
MODE=example
case "${1:-}" in
  --category) MODE=category ;;
  --check) MODE=check ;;
  ""|--example) ;;
  -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
  *) echo "unknown option $1 (use --category, --check or --help)"; exit 2 ;;
esac
case "$SIZE" in 8B|14B|32B) ;; *) echo "SIZE must be 8B, 14B or 32B"; exit 2 ;; esac
case "$QUANT" in Q4_K_M|Q6_K|Q8_0) ;; *) echo "QUANT must be Q4_K_M, Q6_K or Q8_0"; exit 2 ;; esac
MODEL="hf.co/FinaPolat/Qwen3-${SIZE}-GO-KGC-joint-gguf:${QUANT}"

ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mnote\033[0m  %s\n' "$*"; }
die()  { printf '  \033[31mERROR\033[0m %s\n' "$*"; exit 1; }
step() { STEP_T0=$(date +%s); printf '\n\033[1m== %s\033[0m\n' "$*"; }
took() { printf '  (%s s)\n' $(( $(date +%s) - STEP_T0 )); }
SUMMARY=""
add()  { SUMMARY="${SUMMARY}  $*
"; }

# ---------------------------------------------------------------- 1. the computer
step "1. This computer"
OS=$(uname -s); ARCH=$(uname -m)
if [ "$OS" = Darwin ]; then
  RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  if [ "$ARCH" = arm64 ]; then
    HW="Apple Silicon Mac, ${RAM_GB} GB"
    ok "$HW: Ollama runs the model on the GPU (Metal) automatically"
  else
    HW="Intel Mac, ${RAM_GB} GB"
    warn "$HW: Ollama runs on the CPU only, so expect it to be slow"
  fi
else
  RAM_GB=$(( ($(awk '/MemTotal/ {print $2}' /proc/meminfo) + 524288) / 1048576 ))
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    HW="$OS with an NVIDIA GPU, ${RAM_GB} GB RAM"
  else
    HW="$OS without an NVIDIA GPU, ${RAM_GB} GB RAM"
  fi
  ok "$HW"
fi
# memory to have (the README's table): the model file, plus its context (1.5-2.7 GB per parallel
# request), plus room for macOS; on a Mac the GPU may use about 2/3-3/4 of the memory
case "$SIZE:$QUANT" in
  8B:Q4_K_M) NEED=8 ;;   8B:Q6_K) NEED=16 ;;  8B:Q8_0) NEED=16 ;;
  14B:Q4_K_M) NEED=16 ;; 14B:Q6_K) NEED=24 ;; 14B:Q8_0) NEED=32 ;;
  32B:Q4_K_M) NEED=36 ;; 32B:Q6_K) NEED=48 ;; 32B:Q8_0) NEED=64 ;;
esac
if [ -z "${CONCURRENCY:-}" ]; then
  if [ "$RAM_GB" -lt 16 ]; then CONCURRENCY=1; else CONCURRENCY=4; fi
fi
if [ "$RAM_GB" -lt "$NEED" ]; then
  warn "$SIZE $QUANT wants about $NEED GB of memory; this computer has $RAM_GB GB, so it may be slow"
  warn "or fail to load. The smallest is SIZE=8B QUANT=Q4_K_M (8 GB)."
else
  ok "memory: $SIZE $QUANT wants about $NEED GB; this computer has $RAM_GB GB"
fi
ok "requests at the same time: $CONCURRENCY (set CONCURRENCY to change)"
add "computer: $HW"
add "model:    $MODEL, concurrency $CONCURRENCY"
took

# ---------------------------------------------------------------- 2. Python
step "2. Python 3.10 or later"
pyver() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2]); sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
if [ -n "${VIRTUAL_ENV:-}" ] && V=$(pyver python); then
  PY=python; ok "using the active environment $VIRTUAL_ENV (Python $V)"
elif [ -x .venv/bin/python ] && V=$(pyver .venv/bin/python); then
  PY=.venv/bin/python; ok "using .venv (Python $V)"
else
  BASE=""
  for p in ${PYTHON:-} python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && V=$(pyver "$p"); then BASE=$p; break; fi
  done
  if [ -z "$BASE" ]; then
    FOUND=$(python3 --version 2>&1 || echo "no python3")
    if [ "$OS" = Darwin ]; then
      die "no Python 3.10+ found ($FOUND; macOS's own python3 is 3.9). Install one:
         brew install python@3.12        (Homebrew: https://brew.sh)
       or the installer from https://www.python.org/downloads/macos/, then run this script again."
    else
      die "no Python 3.10+ found ($FOUND). Install python3.12 with your package manager, or give PYTHON=/path/to/python3.x"
    fi
  fi
  if [ "$MODE" = check ]; then
    ok "found $BASE (Python $V); .venv would be created with it"; PY=$BASE
  else
    "$BASE" -m venv .venv || die "could not create .venv with $BASE"
    PY=.venv/bin/python; ok "created .venv with $BASE (Python $V)"
  fi
fi
took

if [ "$MODE" != check ]; then
  step "3. Install GO-KGC (pipeline, apps, evaluation)"
  "$PY" -m pip install --quiet --upgrade pip >/dev/null 2>&1
  if ! "$PY" -m pip install -e ".[app,eval]" >pip_install.log 2>&1; then
    tail -20 pip_install.log; die "pip install failed; the whole log is in pip_install.log"
  fi
  ok "go-kgc installed in $( "$PY" -c 'import sys; print(sys.prefix)')"
  if "$PY" -c "import nltk; nltk.data.find('tokenizers/punkt_tab')" >/dev/null 2>&1; then
    ok "NLTK sentence model (punkt_tab) already there"
  else
    "$PY" -m nltk.downloader -q punkt_tab >/dev/null 2>&1
    "$PY" -c "import nltk; nltk.data.find('tokenizers/punkt_tab')" >/dev/null 2>&1 \
      || die "could not download NLTK's sentence model punkt_tab (no internet, or a proxy blocks it).
       Try by hand: $PY -m nltk.downloader punkt_tab"
    ok "NLTK sentence model (punkt_tab) downloaded"
  fi
  took
fi

# ---------------------------------------------------------------- 4. Ollama
step "4. Ollama"
URL=${OLLAMA_HOST:-localhost:11434}
case "$URL" in http://*|https://*) ;; *) URL="http://$URL" ;; esac
URL=${URL/0.0.0.0/localhost}
up() { curl -s --max-time 3 "$URL/api/version" >/dev/null 2>&1; }
if ! up; then
  if [ "$MODE" = check ]; then
    if command -v ollama >/dev/null 2>&1 || [ -d /Applications/Ollama.app ]; then
      die "Ollama is installed but not running: open the Ollama app, or run 'ollama serve' in another terminal"
    fi
    die "Ollama is not installed: https://ollama.com/download (macOS: the app, or 'brew install ollama')"
  fi
  if [ "$OS" = Darwin ] && [ -d /Applications/Ollama.app ]; then
    warn "starting the Ollama app"; open -a Ollama
  elif command -v ollama >/dev/null 2>&1; then
    warn "starting 'ollama serve' in the background (log: ollama_serve.log; stop it with: pkill -f 'ollama serve')"
    OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-$CONCURRENCY} nohup ollama serve >ollama_serve.log 2>&1 &
  else
    die "Ollama is not installed. macOS: download the app from https://ollama.com/download
       (or: brew install ollama). Linux: curl -fsSL https://ollama.com/install.sh | sh"
  fi
  for _ in $(seq 1 30); do up && break; sleep 1; done
  up || die "Ollama did not start at $URL; start it by hand (the app, or 'ollama serve')"
fi
OV=$(curl -s "$URL/api/version" | sed 's/.*"version":"\([^"]*\)".*/\1/')
ok "Ollama $OV at $URL"
if [ "$CONCURRENCY" -gt 1 ]; then
  warn "Ollama answers OLLAMA_NUM_PARALLEL requests at a time; the rest wait. To answer $CONCURRENCY at once,"
  warn "start it with OLLAMA_NUM_PARALLEL=$CONCURRENCY (README: 'Making it faster')"
fi
add "Ollama:   $OV"
took

if [ "$MODE" = check ]; then
  printf '\nThe setup looks fine. Run without --check to install and build the example graph.\n'
  exit 0
fi

# ---------------------------------------------------------------- 5. model
step "5. The model ($MODEL)"
if curl -s "$URL/api/tags" | grep -q "\"$MODEL\""; then
  ok "already downloaded"
elif command -v ollama >/dev/null 2>&1 && [ -z "${OLLAMA_HOST:-}" ]; then
  warn "downloading once (8B Q4_K_M: 5 GB); this is the slowest step of a first run"
  ollama pull "$MODEL" || die "ollama pull failed (internet? disk space?)"
else
  warn "downloading once through the API (the progress is printed by the pipeline)"
fi
took

# ---------------------------------------------------------------- 6. example
step "6. Build a knowledge graph from examples/ (2 documents about airports, local KB)"
OUT=kg_out/quickstart_${SIZE}_${QUANT}
T0=$(date +%s)
"$PY" apps/kg_app.py examples/docs/ --schema examples/ontology/ --dictionary examples/entities.json \
      --out "$OUT" --size "$SIZE" --quant "$QUANT" -- --concurrency "$CONCURRENCY"
CODE=$?
SECS=$(( $(date +%s) - T0 ))
[ -f "$OUT/report.json" ] || die "no $OUT/report.json; see the messages above (README: Troubleshooting)"
"$PY" - "$OUT" <<'EOF' || CODE=1
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rep = json.loads((out / "report.json").read_text())
ex, ln = rep.get("extraction", {}), rep.get("linking", {})
print(f"  windows: {ex.get('windows')}, triples extracted: {ex.get('triplets')}, "
      f"failed requests: {ex.get('failed_requests')}, unparseable answers: {ex.get('unparseable')}")
print("  entity links: " + ", ".join(f"{k} {v}" for k, v in sorted(ln.items())))
rows = [json.loads(l) for l in (out / "triplets.jsonl").read_text().splitlines() if l.strip()]
shown = 0
for row in rows:
    for t in row.get("triplets", []):
        if shown < 3:
            s, r, o = (t.get(k) for k in ("subject", "relation", "object"))
            name = lambda x: x.get("text", x.get("name", x)) if isinstance(x, dict) else x
            print(f"  e.g. ({name(s)}, {name(r)}, {name(o)})")
            shown += 1
if not ex.get("triplets") or ex.get("failed_requests"):
    sys.exit(1)
EOF
if [ "$CODE" = 0 ]; then
  ok "graph: $OUT/kg.ttl, provenance: $OUT/prov.ttl, details: $OUT/report.json"
  add "example:  2 documents in ${SECS} s (step 6; includes loading the model into memory)"
else
  warn "finished with problems; see $OUT/report.json and the README's Troubleshooting"
  add "example:  finished with problems after ${SECS} s"
fi
took

# ---------------------------------------------------------------- 7. one category (optional)
if [ "$MODE" = category ]; then
  step "7. The dataset and one development category ($CATEGORY)"
  if [ ! -f data/go-kgc/SHA256SUMS ]; then
    warn "downloading the dataset from Zenodo (97 MB) into data/go-kgc"
    mkdir -p data
    curl -L --fail -o data/GO-KGC-dataset-v1.0.zip \
      "https://zenodo.org/records/24691470/files/GO-KGC-dataset-v1.0.zip?download=1" || die "download failed"
    # merged into data/go-kgc/, which already holds the test documents from the repository
    (cd data && unzip -q GO-KGC-dataset-v1.0.zip && mkdir -p go-kgc && cp -R GO-KGC-dataset-v1.0/. go-kgc/ \
      && rm -r GO-KGC-dataset-v1.0 GO-KGC-dataset-v1.0.zip) || die "could not unpack the dataset"
  fi
  if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"; else SHA="shasum -a 256"; fi
  (cd data/go-kgc && $SHA -c SHA256SUMS --quiet) && ok "dataset complete (checksums)" \
    || die "data/go-kgc does not match its SHA256SUMS; delete it and run again"
  T0=$(date +%s)
  "$PY" scripts/run_split.py data/go-kgc/documents/dev --config configs/pipeline/go-kgc_ollama.yaml \
        --categories "$CATEGORY" --out "kg_out/quickstart_dev_${CATEGORY}" \
        --results "results/quickstart_dev_${CATEGORY}" -- --model "$MODEL" --concurrency "$CONCURRENCY"
  CODE=$?
  SECS=$(( $(date +%s) - T0 ))
  NDOCS=$(ls "data/go-kgc/documents/dev/docs/$CATEGORY" | wc -l | tr -d ' ')
  if [ -f "results/quickstart_dev_${CATEGORY}/report.txt" ]; then
    sed -n '1,30p' "results/quickstart_dev_${CATEGORY}/report.txt"
    ok "scores: results/quickstart_dev_${CATEGORY}/report.txt"
  fi
  add "category: $CATEGORY, $NDOCS documents, run and scored in ${SECS} s (exit code $CODE)"
  took
fi

printf '\n\033[1m== Summary\033[0m\n%s' "$SUMMARY"
cat <<EOF

Next:
  source .venv/bin/activate
  python apps/kg_demo.py        # build a graph in the browser, chat about it, see each triple's provenance
  python apps/kg_app_ui.py      # the same app as a browser page, for your own documents and ontology
EOF