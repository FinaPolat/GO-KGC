#!/bin/bash
#SBATCH -J serve_vllm
#Set job requirements
#SBATCH -N 1
# dev (990) + test for one model takes roughly 15-25 min at the previous throughput
# (~2 rows/s); the margin covers model download/loading. The server keeps running
# until this limit, so cancel it (scancel) once the batch job has finished.
#SBATCH -t 00:50:00
#SBATCH -p gpu_a100
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
##SBATCH --mail-type=BEGIN,END
##SBATCH --mail-user=you@example.org     # remove one # to get job e-mails

# -------------------------
# Usage (from the repository root): sbatch serving/vllm/serve_vllm.sh <hf_model> [port] [served_name]
#
#   <hf_model>     e.g. FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1 (the paper's GO-KGC model)
#   [port]         default 8000; use different ports to serve several models at once
#   [served_name]  name clients must send in the "model" field; default <hf_model>
#
# Example (two models at once, e.g. the extraction-only and linking-only ablation models):
#   sbatch serving/vllm/serve_vllm.sh <extraction model> 8001
#   sbatch serving/vllm/serve_vllm.sh <linking model> 8002
#
# Writes $REGISTRY_DIR/server_info_<JOB_ID>.json with node, port and model name;
# scripts/slurm/run_gokgc.sh and evaluation/component/batch_client_inference.sh read it.
# Submit both jobs from the same folder, or set REGISTRY_DIR for both.
#
# The Python environment with vLLM (serving/vllm/requirements.txt):
#   VLLM_ENV=/path/to/venv sbatch ...   (default: $HOME/.oskgc_vllm_new)
# -------------------------

MODEL=${1:-}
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
SERVED_NAME=${3:-$MODEL}

if [ -z "$MODEL" ]; then
  echo "Usage: sbatch serving/vllm/serve_vllm.sh <hf_model> [port] [served_name]"
  exit 1
fi

# 1. Clean up old "ghost" files (over 12 hours old)
find /scratch-local/ -maxdepth 1 -name "$USER.*" -type d -mmin +720 -exec rm -rf {} + 2>/dev/null

#Loading modules
module purge
module load 2025
module load CUDA/12.8.0
module load cuDNN/9.10.1.4-CUDA-12.8.0

#manage environment
VLLM_ENV=${VLLM_ENV:-$HOME/.oskgc_vllm_new}
source "$VLLM_ENV/bin/activate"

uv pip list | grep -iE "torch|transformers|trl|peft|accelerate|datasets|huggingface"
python -c "import torch; print('torch build:', torch.__version__, '| cuda:', torch.version.cuda)"
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g

# TMPDIR is local to the node (fastest). We put the model cache there.
export HF_HOME=$TMPDIR/huggingface
export UV_LINK_MODE=copy
export HF_XET_HIGH_PERFORMANCE=1     # replaces the deprecated HF_HUB_ENABLE_HF_TRANSFER
export HF_HUB_READ_TIMEOUT=300       # Be patient if HF is slow (5 mins)

NODE=$(hostname)
JOB_ID=$SLURM_JOB_ID
REGISTRY_DIR=${REGISTRY_DIR:-$SLURM_SUBMIT_DIR/server_registry}
REGISTER_FILE="$REGISTRY_DIR/server_info_${JOB_ID}.json"

echo "Starting inference server at $(date)"
echo "Model:       $MODEL"
echo "Served name: $SERVED_NAME"
echo "Node:        $NODE"
echo "Job ID:      $JOB_ID"
echo "Port:        $PORT"

# ----------------------------
# Write server metadata early
# ----------------------------
mkdir -p "$REGISTRY_DIR"
echo "{\"job_id\":\"$JOB_ID\",\"node\":\"$NODE\",\"port\":$PORT,\"model\":\"$MODEL\",\"served_model_name\":\"$SERVED_NAME\"}" > "$REGISTER_FILE"
echo "Server info written to $REGISTER_FILE"

# --max-model-len 10240: prompts are at most ~2.5k tokens and outputs are capped at
# 4,096 by the client; the same context as the Ollama and llama.cpp runs (num_ctx 10240).
# --tensor-parallel-size: the job's GPUs, so larger models are spread over them
#   (Qwen3-14B fits on one A100 40 GB; Qwen3-32B needs 2: sbatch --gpus-per-node=2 ...).
#   TP can be set by hand; otherwise it is the number of GPUs this job can see.
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")
TP=${TP:-${NGPU:-${SLURM_GPUS_ON_NODE:-1}}}
[ "$TP" -ge 1 ] 2>/dev/null || TP=1
echo "GPUs: $TP (tensor parallel)"
case "$MODEL" in
  *32B*) [ "$TP" -lt 2 ] && echo "WARNING: a 32B model in bf16 (~64 GB) does not fit on one 40 GB A100; submit with --gpus-per-node=2" ;;
esac
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  --max-model-len 10240 \
  --gpu-memory-utilization 0.9 \
  --seed 42 \
  --host 0.0.0.0 \
  --port $PORT

echo ""
echo "Finished: $(date)"