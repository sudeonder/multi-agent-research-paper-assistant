#!/usr/bin/env bash
# Run all efficiency benchmarks (requires vLLM server + ingested paper.json).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate mas
export PYTHONPATH="${ROOT}/src"

if [ -f "${ROOT}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi

PAPER_JSON="${PAPER_JSON:-${ROOT}/outputs/attention-is-all-you-need-Paper/paper.json}"
TAG="${TAG:-run}"
SUITE="${SUITE:-all}"
MAX_TOKENS="${MAX_TOKENS:-128}"

echo "Health check (${VLLM_BASE_URL:-VLLM_BASE_URL not set})..."
bash "${ROOT}/scripts/healthcheck.sh"

python -m mas.benchmarks run \
  --suite "${SUITE}" \
  --paper-json "${PAPER_JSON}" \
  --tag "${TAG}" \
  --max-tokens "${MAX_TOKENS}" \
  "$@"
