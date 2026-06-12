#!/bin/bash
# Same as serve_vllm.sh but WITHOUT prefix caching (for A1 ablation).
# Submit: sbatch scripts/serve_vllm_no_prefix.sh
#SBATCH --job-name=vllm-mas-noprefix
#SBATCH --partition=GPU_nvrtx4090
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/sude.onder/mas
#SBATCH --output=/home/sude.onder/mas/logs/vllm_%j.out
#SBATCH --error=/home/sude.onder/mas/logs/vllm_%j.out

set -euo pipefail

REPO_ROOT="/home/sude.onder/mas"
SCRIPT_DIR="${REPO_ROOT}/scripts"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
SERVED_NAME="${SERVED_NAME:-qwen2.5-vl}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.90}"
IMG_PER_PROMPT="${IMG_PER_PROMPT:-4}"
CONDA_ROOT="/home/sude.onder/miniconda3"
ENV_NAME="mas"
MIN_FREE_MiB="${MIN_FREE_MiB:-22000}"

echo "vLLM server (NO prefix caching) | $(date) | $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || true

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# shellcheck source=scripts/vllm_gpu_precheck.sh
source "${SCRIPT_DIR}/vllm_gpu_precheck.sh"
_vllm_wait_for_gpu
_vllm_release_guard

MM_LIMIT="{\"image\": ${IMG_PER_PROMPT}}"

exec vllm serve "${MODEL}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --served-model-name "${SERVED_NAME}" \
    --max-model-len "${MAX_LEN}" \
    --gpu-memory-utilization "${GPU_UTIL}" \
    --limit-mm-per-prompt "${MM_LIMIT}"
