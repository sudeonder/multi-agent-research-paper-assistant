#!/bin/bash
# Run PDF ingestion (Phase 3). Usage: bash scripts/ingest_pdf.sh [path/to/paper.pdf]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDF="${1:-$REPO/papers/attention-is-all-you-need-Paper.pdf}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python -m mas "$PDF" -o "${REPO}/outputs"
