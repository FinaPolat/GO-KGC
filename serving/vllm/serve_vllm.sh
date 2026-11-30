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
# Usage: sbatch serve_vllm.slurm <hf_model> [port] [served_name]
#
#   <hf_model>     e.g. FinaPolat/Qwen3-8B-GO-KGC-sft-epoch1
#   [port]         default 8000; use different ports to serve several models at once
#   [served_name]  name clients must send in the "model" field; default <hf_model>
#
# Example (both epochs at once):
#   sbatch serve_vllm.slurm FinaPolat/Qwen3-8B-GO-KGC-sft-epoch1 8001
#   sbatch serve_vllm.slurm FinaPolat/Qwen3-8B-GO-KGC-sft-epoch2 8002
#
# Writes $REGISTRY_DIR/server_info_<JOB_ID>.json with node, port and model name;
# batch_client_inference.slurm reads it. Submit both jobs from the same folder,
# or set REGISTRY_DIR for both.
# -------------------------

MODEL=${1:-}
PORT=${2:-8000}
SERVED_NAME=${3:-$MODEL}

if [ -z "$MODEL" ]; then
  echo "Usage: sbatch serve_vllm.slurm <hf_model> [port] [served_name]"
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
source $HOME/.oskgc_vllm_new/bin/activate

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

# --max-model-len 8192: prompts are at most ~2.5k tokens and outputs are capped at
# 4,096 by the client, so 8k is enough and leaves more GPU memory for KV cache
# (= more requests in parallel) than the previous 20,000.
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --max-model-len 10240 \
  --gpu-memory-utilization 0.9 \
  --seed 42 \
  --host 0.0.0.0 \
  --port $PORT

echo ""
echo "Finished: $(date)"
