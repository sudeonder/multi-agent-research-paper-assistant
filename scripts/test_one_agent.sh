#!/bin/bash
# Checkpoint 2: test ONE agent (Summarizer) before running the full graph.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDF="${1:-$REPO/papers/attention-is-all-you-need-Paper.pdf}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python - "$PDF" <<'PY'
import sys
from pathlib import Path

from mas.agents import summarizer_node
from mas.agents import metadata_node
from mas.ingest import ingest_pdf

pdf = Path(sys.argv[1])
paper = ingest_pdf(pdf, "outputs", max_figures=0)
print("Running Metadata only...")
out = metadata_node({"paper": paper})
print("--- metadata ---")
print(out["metadata"])
PY
