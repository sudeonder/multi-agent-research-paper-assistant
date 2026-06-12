#!/usr/bin/env python3
"""Progressively grab GPU VRAM on a shared node before competitors can."""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time

import torch

_BLOCKS: list[torch.Tensor] = []
_HELD_MIB = 0


def _on_term(_signum: int, _frame: object) -> None:
    sys.exit(0)


def _query_free_mib(gpu: int) -> int:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu),
        ],
        text=True,
    )
    return int(out.strip().split(",")[1].strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="Progressively hold GPU VRAM until vLLM can start.")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--trigger-mib", type=int, default=11000, help="grab when this much is free")
    ap.add_argument("--need-mib", type=int, default=22000, help="total VRAM required to start vLLM")
    ap.add_argument("--chunk-mib", type=int, default=2048, help="MiB per grab")
    ap.add_argument("--slack-mib", type=int, default=256, help="MiB left untouched per grab")
    ap.add_argument("--poll-sec", type=float, default=0.1, help="loop interval")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    # Warm CUDA context so the first real allocation is fast.
    warm = torch.zeros(1, dtype=torch.float32, device=device)
    warm[0] = 0.0
    torch.cuda.synchronize(device)
    del warm
    print(f"[vram-guard] cuda:{args.gpu} warm", flush=True)

    global _HELD_MIB
    last_logged = -1

    while True:
        try:
            free = _query_free_mib(args.gpu)
        except (subprocess.CalledProcessError, ValueError, IndexError) as exc:
            print(f"[vram-guard] nvidia-smi failed: {exc}", file=sys.stderr, flush=True)
            time.sleep(1.0)
            continue

        total = _HELD_MIB + free
        if total != last_logged:
            print(
                f"[vram-guard] held {_HELD_MIB} MiB, free {free} MiB, total {total} MiB "
                f"(need {args.need_mib})",
                flush=True,
            )
            last_logged = total

        if total >= args.need_mib:
            print(f"[vram-guard] enough VRAM on cuda:{args.gpu}", flush=True)
            print("vllm-ready", flush=True)
            signal.pause()
            return 0

        if free >= args.trigger_mib:
            while _HELD_MIB < args.need_mib:
                free = _query_free_mib(args.gpu)
                room = max(0, free - args.slack_mib)
                need_now = args.need_mib - _HELD_MIB
                if room < 256 or need_now < 256:
                    break
                # When lots is free, grab in one shot; otherwise take fast 2 GiB chunks.
                grab = room if room >= 8000 else min(args.chunk_mib, room)
                grab = min(grab, need_now)
                try:
                    elems = (grab * 1024 * 1024) // 4
                    block = torch.empty(elems, dtype=torch.float32, device=device)
                    block[0] = 0.0
                    _BLOCKS.append(block)
                    _HELD_MIB += grab
                    torch.cuda.synchronize(device)
                    print(f"[vram-guard] grabbed {grab} MiB (held {_HELD_MIB} MiB)", flush=True)
                    if room < 8000:
                        break
                except torch.cuda.OutOfMemoryError:
                    print("[vram-guard] OOM during grab; retrying", file=sys.stderr, flush=True)
                    break
            continue

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    raise SystemExit(main())
