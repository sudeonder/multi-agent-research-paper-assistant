#!/bin/bash
# Phase 2: verify the shared vLLM server is up and answering.
#
# Usage:
#   bash scripts/healthcheck.sh                    # uses VLLM_BASE_URL from .env / env
#   bash scripts/healthcheck.sh gpu3 8000          # explicit host and port
#   source .env && bash scripts/healthcheck.sh
set -uo pipefail

NAME="${SERVED_NAME:-qwen2.5-vl}"

_resolve_from_env() {
  local url="${VLLM_BASE_URL:-}"
  if [ -z "${url}" ]; then
    return 1
  fi
  # http://gpu3:8000/v1 -> gpu3, 8000
  url="${url#http://}"
  url="${url#https://}"
  local hostport="${url%%/*}"
  NODE="${hostport%%:*}"
  PORT="${hostport#*:}"
  if [ "${PORT}" = "${hostport}" ] || [ -z "${PORT}" ]; then
    PORT="8000"
  fi
  return 0
}

if [ -n "${1:-}" ]; then
  NODE="$1"
  PORT="${2:-8000}"
elif _resolve_from_env; then
  :
else
  echo "usage: healthcheck.sh <node-hostname-or-ip> [port]" >&2
  echo "   or: set VLLM_BASE_URL in .env (e.g. http://gpu3:8000/v1)" >&2
  exit 1
fi

BASE="http://${NODE}:${PORT}"

echo "== GET ${BASE}/health =="
curl -sS -m 10 "${BASE}/health" -o /dev/null -w "HTTP %{http_code}\n" || echo "unreachable"

echo
echo "== GET ${BASE}/v1/models =="
curl -sS -m 10 "${BASE}/v1/models" | python3 -m json.tool || true

echo
echo "== POST ${BASE}/v1/chat/completions (text smoke test) =="
curl -sS -m 60 "${BASE}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: MAS server OK\"}],\"max_tokens\":16,\"temperature\":0}" \
  | python3 -m json.tool || true
