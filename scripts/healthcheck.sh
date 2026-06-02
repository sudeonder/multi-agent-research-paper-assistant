#!/bin/bash
# Phase 2: verify the shared vLLM server is up and answering.
# Usage:  bash scripts/healthcheck.sh <node-hostname-or-ip> [port]
#   e.g.  bash scripts/healthcheck.sh gpu3 8000
set -uo pipefail

NODE="${1:?usage: healthcheck.sh <node-hostname-or-ip> [port]}"
PORT="${2:-8000}"
NAME="${SERVED_NAME:-qwen2.5-vl}"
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
