#!/usr/bin/env python3
"""Checkpoint 1: verify login node can reach the shared vLLM server."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mas.config import get_settings
from mas.llm import chat_complete


def main() -> int:
    cfg = get_settings()
    print(f"Server : {cfg.vllm_base_url}")
    print(f"Model  : {cfg.model_name}")
    reply = chat_complete(
        system="You are a test assistant.",
        user="Reply with exactly: Phase 4 LLM layer OK",
        max_tokens=32,
        temperature=0,
    )
    print(f"Reply  : {reply}")
    return 0 if "Phase 4 LLM layer OK" in reply else 1


if __name__ == "__main__":
    raise SystemExit(main())
