#!/bin/bash
# Phase 1: create the `mas` conda env and install all dependencies.
# Safe to re-run; creates a fresh env named "mas".
set -euo pipefail

ENV_NAME="mas"
PY_VER="3.12"
REPO_DIR="/home/sude.onder/mas"
CONDA_ROOT="/home/sude.onder/miniconda3"

echo "[setup] sourcing conda"
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

echo "[setup] creating env ${ENV_NAME} (python ${PY_VER})"
conda create -n "${ENV_NAME}" "python=${PY_VER}" -y

PIP="${CONDA_ROOT}/envs/${ENV_NAME}/bin/pip"

echo "[setup] upgrading pip"
"${PIP}" install --upgrade pip

echo "[setup] installing requirements"
"${PIP}" install -r "${REPO_DIR}/requirements.txt"

echo "[setup] freezing exact versions -> pip-freeze.txt"
"${PIP}" freeze > "${REPO_DIR}/pip-freeze.txt"

echo "[setup] DONE"
