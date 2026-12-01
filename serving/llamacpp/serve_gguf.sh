#!/bin/bash
#SBATCH -J serve_gguf
#Set job requirements
#SBATCH -N 1
# Like serve_vllm.sh, but for the GGUF versions: llama.cpp's llama-server, the engine Ollama
# runs on, so the scores are those of the models users run. The server keeps running until
# this limit, so cancel it (scancel) once the batch job has finished.
#SBATCH -t 01:30:00
#SBATCH -p gpu_a100
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
##SBATCH --mail-type=BEGIN,END
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

# -------------------------
# Usage: sbatch serve_gguf.sh <gguf> [port] [served_name]
#
#   <gguf>         a published version, <repo>:<QUANT>, e.g. FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0,
#                  or a local .gguf file
#   [port]         default 8000; use different ports to serve several versions at once
#   [served_name]  name clients must send in the "model" field; default <gguf> (for a file:
#                  its name without .gguf)
#
# Example (two versions at once, then the usual client job per server):
#   sbatch serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0 8001
#   sbatch serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M 8002
#   sbatch batch_client_inference.sh <input_dir> predictions/GO-KGC-joint-gguf-Q8_0 server_registry/server_info_<JOB_ID>.json
#
# Writes $REGISTRY_DIR/server_info_<JOB_ID>.json (node, port, model name) as serve_vllm.sh
# does, so batch_client_inference.sh, async_client_inference.py and the pipeline's
# --server_info work unchanged. Unlike serve_vllm.sh, the file is written only once the
# server is up and its chat template has been checked (the clients wait for it).
#
# What the clients send works as with vLLM: greedy decoding (top_k -1 = off),
# chat_template_kwargs {"enable_thinking": false} (llama-server --jinja renders the model's
# own Qwen3 template with it), max_tokens; the answer comes back raw in message.content
# (--reasoning-format none), with finish_reason stop or length. One difference: llama-server
# echoes the template's empty think block, so answers start with "<think>\n\n</think>\n\n";
# evaluate.py and the pipeline read them exactly as without it (tested).
# -------------------------

GGUF=${1:-}
PORT=${2:-8000}

# A node can run several jobs; take the first free port from the requested one upward.
# The clients read the port from the server_info file, so any port works.
PORT=$(python3 - "$PORT" <<'PYEOF'
import socket, sys
p = int(sys.argv[1])
for port in range(p, p + 200):
    with socket.socket() as s:
        try:
            s.bind(("0.0.0.0", port)); print(port); break
        except OSError:
            continue
else:
    print(p)
PYEOF
)
if [ -z "$GGUF" ]; then
  echo "Usage: sbatch serve_gguf.sh <repo>:<QUANT> | <file.gguf> [port] [served_name]"
  exit 1
fi
if [ -f "$GGUF" ]; then DEFAULT_NAME=$(basename "$GGUF" .gguf); else DEFAULT_NAME=$GGUF; fi
SERVED_NAME=${3:-$DEFAULT_NAME}

# ---- settings (environment) ----
PARALLEL=${PARALLEL:-16}               # requests decoded at the same time (slots); match CONCURRENCY
CTX_PER_SLOT=${CTX_PER_SLOT:-10240}    # as vLLM's --max-model-len
LLAMA_DIR=${LLAMA_DIR:-/scratch-shared/$USER/gokgc_gguf/llama.cpp}   # built by quantize_gguf.sh
LLAMA_COMMIT=${LLAMA_COMMIT:-7d9b931}   # llama.cpp version of the reported GGUF results; "latest" = newest
GGUF_CACHE=${GGUF_CACHE:-/scratch-shared/$USER/gguf_cache}           # downloads, kept between jobs
VENV=${VENV:-$HOME/.gokgc_gguf}
# ---------------------------------
set -uo pipefail

# 1. Clean up old "ghost" files (over 12 hours old)
find /scratch-local/ -maxdepth 1 -name "$USER.*" -type d -mmin +720 -exec rm -rf {} + 2>/dev/null

#Loading modules
module purge
module load 2025
module load CUDA/12.8.0
module load CMake/3.31.3-GCCcore-14.2.0

#manage environment
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install -q huggingface_hub
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g

export HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null || true)}
export HF_HOME=$TMPDIR/huggingface
export UV_LINK_MODE=copy
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_READ_TIMEOUT=300

NODE=$(hostname)
JOB_ID=$SLURM_JOB_ID
REGISTRY_DIR=${REGISTRY_DIR:-$SLURM_SUBMIT_DIR/server_registry}
REGISTER_FILE="$REGISTRY_DIR/server_info_${JOB_ID}.json"
SERVER_LOG="$REGISTRY_DIR/llama_server_${JOB_ID}.log"
mkdir -p "$REGISTRY_DIR" "$GGUF_CACHE"

echo "Starting GGUF inference server at $(date)"
echo "GGUF:        $GGUF"
echo "Served name: $SERVED_NAME"
echo "Node:        $NODE"
echo "Job ID:      $JOB_ID"
echo "Port:        $PORT"
echo "Slots:       $PARALLEL x $CTX_PER_SLOT tokens"

# ----------------------------
# The GGUF file
# ----------------------------
if [ -f "$GGUF" ]; then
  MODEL_FILE=$(readlink -f "$GGUF")
else
  REPO=${GGUF%%:*}; QUANT=${GGUF##*:}
  if [ "$REPO" = "$GGUF" ] || [ -z "$QUANT" ]; then
    echo "ERROR: give <repo>:<QUANT> (e.g. FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0) or a .gguf file"; exit 1
  fi
  echo "== downloading $REPO ($QUANT)"
  MODEL_FILE=$(python - "$REPO" "$QUANT" "$GGUF_CACHE" <<'EOF'
import sys, glob, os
from huggingface_hub import snapshot_download
repo, quant, cache = sys.argv[1:]
d = snapshot_download(repo, allow_patterns=[f"*-{quant}.gguf", f"*-{quant.lower()}.gguf"],
                      local_dir=os.path.join(cache, repo.replace("/", "__")))
files = sorted(glob.glob(os.path.join(d, f"*-{quant}.gguf")) + glob.glob(os.path.join(d, f"*-{quant.lower()}.gguf")))
if not files:
    sys.exit(f"no *-{quant}.gguf in {repo}")
print(files[0])
EOF
  ) || { echo "ERROR: could not download $GGUF"; exit 1; }
fi
echo "Model file:  $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1))"

# ----------------------------
# llama-server (built once, for the A100, next to quantize_gguf.sh's tools)
# ----------------------------
BIN="$LLAMA_DIR/build/bin/llama-server"
if [ ! -x "$BIN" ]; then
  mkdir -p "$(dirname "$LLAMA_DIR")"
  exec 9>"$(dirname "$LLAMA_DIR")/.llama_build.lock"
  flock 9                                            # another job may be building it
  if [ ! -x "$BIN" ]; then
    [ -d "$LLAMA_DIR" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR" || exit 1
    if [ "$LLAMA_COMMIT" != latest ]; then
      git -C "$LLAMA_DIR" checkout -q "$LLAMA_COMMIT" || { echo "ERROR: cannot check out llama.cpp $LLAMA_COMMIT"; exit 1; }
    fi
    echo "== building llama-server (CUDA, A100)"
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
        -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null || exit 1
    cmake --build "$LLAMA_DIR/build" --target llama-server -j "$(nproc)" || exit 1
  fi
  flock -u 9
fi
BUILT=$(git -C "$LLAMA_DIR" rev-parse --short HEAD 2>/dev/null)
echo "llama.cpp:   $BUILT"
if [ "$LLAMA_COMMIT" != latest ] && [ "${BUILT:0:7}" != "${LLAMA_COMMIT:0:7}" ]; then
  echo "WARNING: llama-server in $LLAMA_DIR is $BUILT, not LLAMA_COMMIT=$LLAMA_COMMIT; results may differ from the paper"
fi

# ----------------------------
# Start the server
# ----------------------------
#   -ngl 999          every layer on the GPU
#   -c / -np          PARALLEL slots of CTX_PER_SLOT tokens each
#   --jinja           the model's own chat template, with chat_template_kwargs from the request
#   --reasoning-format none   the answer stays raw in message.content, as with vLLM
"$BIN" -m "$MODEL_FILE" --alias "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
  -ngl 999 -c $((PARALLEL * CTX_PER_SLOT)) -np "$PARALLEL" \
  --jinja --reasoning-format none --seed 42 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT
echo "Server log:  $SERVER_LOG"

echo "Waiting for llama-server to load the model..."
WAIT_SECS=0
until curl -sf --max-time 5 "http://localhost:${PORT}/health" > /dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: llama-server stopped; last lines of its log:"; tail -20 "$SERVER_LOG"; exit 1
  fi
  if [ $WAIT_SECS -ge 1800 ]; then echo "ERROR: not healthy after ${WAIT_SECS}s"; exit 1; fi
  sleep 5; WAIT_SECS=$((WAIT_SECS + 5))
done
echo "Server is healthy after ${WAIT_SECS}s"
grep -hE "offloaded .* layers to GPU|n_ctx_seq|n_slots" "$SERVER_LOG" | head -5

# ----------------------------
# Check: the served name, and the prompt the template makes, before any client is told
# ----------------------------
python - "http://localhost:${PORT}" "$SERVED_NAME" <<'EOF' || { echo "STOP: server check failed (above)"; exit 1; }
import json, sys, urllib.request
url, name = sys.argv[1:]
def call(path, body=None):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())
served = [m["id"] for m in call("/v1/models")["data"]]
if name not in served:
    sys.exit(f"the server serves {served}, not {name!r}")
msgs = [{"role": "system", "content": "You are a knowledge graph construction assistant."},
        {"role": "user", "content": "Extract a knowledge graph.\n\nInput text:\n\"Brussels is the capital of Belgium.\"\n\nOutput:"}]
got = call("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
want = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + \
       "<|im_start|>assistant\n<think>\n\n</think>\n\n"
if got != want:
    sys.exit(f"the template gives a different prompt than training (Qwen3, thinking off):\n"
             f"--- server ---\n{got!r}\n--- expected ---\n{want!r}")
print("OK: serves", name, "| prompt = Qwen3 format with thinking off, as in training")
EOF

# ----------------------------
# Write server metadata (the clients wait for this file)
# ----------------------------
echo "{\"job_id\":\"$JOB_ID\",\"node\":\"$NODE\",\"port\":$PORT,\"model\":\"$GGUF\",\"served_model_name\":\"$SERVED_NAME\",\"engine\":\"llama-server\",\"model_file\":\"$MODEL_FILE\"}" > "$REGISTER_FILE"
echo "Server info written to $REGISTER_FILE"
echo "Clients: CONCURRENCY=$PARALLEL sbatch batch_client_inference.sh <input_dir> <output_dir> $REGISTER_FILE"

wait "$SERVER_PID"
echo ""
echo "Finished: $(date)"