#!/bin/bash
# Full pipeline: ingest + multi-agent analysis.
# Prerequisite: vLLM server running (sbatch scripts/serve_vllm.sh).
#
# Usage:
#   bash scripts/run_pipeline.sh [--wandb] [path/to/paper.pdf]
#   bash scripts/run_pipeline.sh papers/foo.pdf --no-wandb
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_PDF="${REPO}/papers/attention-is-all-you-need-Paper.pdf"

EXTRA_ARGS=()
PDF=""

for arg in "$@"; do
  if [[ "$arg" == --* ]]; then
    EXTRA_ARGS+=("$arg")
  elif [[ -z "$PDF" ]]; then
    PDF="$arg"
  else
    EXTRA_ARGS+=("$arg")
  fi
done

PDF="${PDF:-$DEFAULT_PDF}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python -m mas.run "$PDF" -o "${REPO}/outputs" "${EXTRA_ARGS[@]}"
