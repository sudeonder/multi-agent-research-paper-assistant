#!/bin/bash
# Phase 5: test Figure agent only (one VLM request with all extracted figures).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDF="${1:-$REPO/papers/attention-is-all-you-need-Paper.pdf}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${REPO}/src:${PYTHONPATH:-}"

python - "$PDF" <<'PY'
import sys
from pathlib import Path

from mas.agents import figure_node
from mas.ingest import ingest_pdf

pdf = Path(sys.argv[1])
paper = ingest_pdf(pdf, "outputs")
print(f"Figures extracted: {len(paper.figures)}")
for f in paper.figures:
    print(f"  - {f.path}")
print("\nRunning Figure agent (single multimodal request)...")
out = figure_node({"paper": paper})
text = out["figure_analysis"]
print("\n--- figure_analysis (first 1200 chars) ---")
print(text[:1200])
if len(text) > 1200:
    print(f"\n... [{len(text)} chars total]")
PY
