#!/bin/bash
# Wait for enough GPU VRAM on shared nodes, grabbing aggressively before competitors.
# Sourced by serve_vllm*.sh
#
# Env:
#   MIN_FREE_MiB          VRAM needed to start vLLM (default: 22000)
#   BLOCK_TRIGGER_MiB     start grabbing when this much is free (default: 11000)
#   CUDA_VISIBLE_DEVICES  if set, watch this GPU only
#   GUARD_POLL_SEC        guard loop interval in seconds (default: 0.1)
#   GUARD_TIMEOUT_SEC     max wait for enough VRAM (default: 43200 = 12h)

: "${SCRIPT_DIR:=/home/sude.onder/mas/scripts}"
VLLM_VRAM_GUARD_PID=""

_vllm_query_gpu_free() {
    local gpu="$1"
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F',' -v g="${gpu}" '{gsub(/ /,"",$1); if ($1==g) {gsub(/ /,"",$2); print $2; exit}}'
}

_vllm_best_gpu() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -nr | head -n1
}

_vllm_pick_gpu() {
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        echo "${CUDA_VISIBLE_DEVICES}"
        return 0
    fi
    local best_line gpu
    best_line=$(_vllm_best_gpu)
    gpu=$(echo "${best_line}" | cut -d',' -f1 | tr -d ' ')
    echo "${gpu}"
}

_vllm_release_guard() {
    if [ -n "${VLLM_VRAM_GUARD_PID}" ]; then
        kill -TERM "${VLLM_VRAM_GUARD_PID}" 2>/dev/null || true
        wait "${VLLM_VRAM_GUARD_PID}" 2>/dev/null || true
        VLLM_VRAM_GUARD_PID=""
        echo "VRAM guard released"
    fi
}

_vllm_wait_for_gpu() {
    local need_mib="${MIN_FREE_MiB:-22000}"
    local trigger_mib="${BLOCK_TRIGGER_MiB:-11000}"
    local poll_sec="${GUARD_POLL_SEC:-0.1}"
    local timeout_sec="${GUARD_TIMEOUT_SEC:-43200}"
    local gpu guard="${SCRIPT_DIR}/vllm_vram_guard.py"
    local log_file start_ts now_ts

    gpu=$(_vllm_pick_gpu)
    if [ -z "${gpu}" ]; then
        echo "No GPU found on $(hostname)" >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="${gpu}"

    echo "VRAM guard on cuda:${gpu}: grab when >= ${trigger_mib} MiB free, need ${need_mib} MiB total"
    log_file=$(mktemp)
    python "${guard}" \
        --gpu "${gpu}" \
        --trigger-mib "${trigger_mib}" \
        --need-mib "${need_mib}" \
        --poll-sec "${poll_sec}" >"${log_file}" 2>&1 &
    VLLM_VRAM_GUARD_PID=$!

    start_ts=$(date +%s)
    while true; do
        if grep -q '^vllm-ready$' "${log_file}" 2>/dev/null; then
            echo "Enough VRAM secured on cuda:${gpu}:"
            grep '^\[vram-guard\]' "${log_file}" | tail -5
            rm -f "${log_file}"
            echo "Selected GPU: cuda:${CUDA_VISIBLE_DEVICES}"
            return 0
        fi
        if ! kill -0 "${VLLM_VRAM_GUARD_PID}" 2>/dev/null; then
            echo "VRAM guard exited unexpectedly:" >&2
            cat "${log_file}" >&2 || true
            rm -f "${log_file}"
            VLLM_VRAM_GUARD_PID=""
            exit 1
        fi
        now_ts=$(date +%s)
        if [ $((now_ts - start_ts)) -ge "${timeout_sec}" ]; then
            echo "VRAM guard timed out after ${timeout_sec}s" >&2
            tail -20 "${log_file}" >&2 || true
            _vllm_release_guard
            rm -f "${log_file}"
            exit 1
        fi
        sleep 0.5
    done
}
