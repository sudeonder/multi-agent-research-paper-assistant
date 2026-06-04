#!/bin/bash
# Full pipeline: ingest + multi-agent analysis (Phase 4).
# Prerequisite: vLLM server running (sbatch scripts/serve_vllm.sh).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDF="${1:-$REPO/papers/attention-is-all-you-need-Paper.pdf}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python -m mas.run "$PDF" -o "${REPO}/outputs"
