#!/bin/bash
# Phase 2: shared vLLM server (Qwen2.5-VL-7B) on one RTX 4090 node.
# Submit with:  sbatch scripts/serve_vllm.sh
#SBATCH --job-name=mas_qw7
#SBATCH --partition=GPU_nvrtx4090
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/sude.onder/mas
#SBATCH --output=/home/sude.onder/mas/logs/vllm_%j.out
#SBATCH --error=/home/sude.onder/mas/logs/vllm_%j.out

set -euo pipefail

REPO_ROOT="/home/sude.onder/mas"
SCRIPT_DIR="${REPO_ROOT}/scripts"

# ---------------- config (override via env when submitting) ----------------
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
SERVED_NAME="${SERVED_NAME:-qwen2.5-vl}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.90}"
IMG_PER_PROMPT="${IMG_PER_PROMPT:-4}"
CONDA_ROOT="/home/sude.onder/miniconda3"
ENV_NAME="mas"

echo "=================================================="
echo "vLLM server job  | $(date)"
echo "Node            : $(hostname)"
echo "Node IP         : $(hostname -I | awk '{print $1}')"
echo "GPUs visible    : ${CUDA_VISIBLE_DEVICES:-all}"
echo "Model           : ${MODEL}  (served as '${SERVED_NAME}')"
echo "Port            : ${PORT}"
echo "Max model len   : ${MAX_LEN}   GPU util: ${GPU_UTIL}"
echo "=================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || true

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# These GPU nodes are NOT isolated by SLURM (Gres=null), so other users' jobs may
# already occupy a GPU. Poll until enough VRAM is free, reserve it immediately,
# then hand off to vLLM.
MIN_FREE_MiB="${MIN_FREE_MiB:-22000}"
# shellcheck source=scripts/vllm_gpu_precheck.sh
source "${SCRIPT_DIR}/vllm_gpu_precheck.sh"
_vllm_wait_for_gpu
_vllm_release_guard

# vLLM 0.22 expects --limit-mm-per-prompt as a JSON object.
MM_LIMIT="{\"image\": ${IMG_PER_PROMPT}}"

# Single GPU (tensor-parallel=1); the node's 2nd 4090 stays free.
# --enable-prefix-caching: reuse KV-cache for the shared paper-context prefix.
exec vllm serve "${MODEL}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --served-model-name "${SERVED_NAME}" \
    --enable-prefix-caching \
    --max-model-len "${MAX_LEN}" \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --limit-mm-per-prompt "${MM_LIMIT}"
