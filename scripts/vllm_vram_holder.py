#!/usr/bin/env python3
"""Reserve GPU VRAM in chunks until vLLM starts. Exit on SIGTERM."""
from __future__ import annotations

import argparse
import signal
import sys

import torch

_BLOCKS: list[torch.Tensor] = []


def _on_term(_signum: int, _frame: object) -> None:
    sys.exit(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hold GPU VRAM so other jobs cannot claim it.")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--mib", type=int, required=True, help="MiB to allocate")
    ap.add_argument("--chunk-mib", type=int, default=1024, help="MiB per allocation chunk")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    if args.mib <= 0:
        print("[vram-holder] nothing to reserve", flush=True)
        print("ready", flush=True)
        signal.pause()
        return 0

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    chunk_mib = max(256, args.chunk_mib)
    chunk_elems = (chunk_mib * 1024 * 1024) // 4
    target_mib = args.mib
    held_mib = 0

    try:
        while held_mib < target_mib:
            this_mib = min(chunk_mib, target_mib - held_mib)
            this_elems = (this_mib * 1024 * 1024) // 4
            block = torch.empty(this_elems, dtype=torch.float32, device=device)
            block[0] = 0.0
            _BLOCKS.append(block)
            held_mib += this_mib
            print(f"[vram-holder] holding {held_mib}/{target_mib} MiB on cuda:{args.gpu}", flush=True)
        torch.cuda.synchronize(device)
        print(f"[vram-holder] reserved {held_mib} MiB on cuda:{args.gpu}", flush=True)
        print("ready", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"[vram-holder] OOM after {held_mib} MiB on cuda:{args.gpu}", file=sys.stderr, flush=True)
        if held_mib > 0:
            print("ready", flush=True)
            signal.pause()
            return 0
        return 1

    signal.pause()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
