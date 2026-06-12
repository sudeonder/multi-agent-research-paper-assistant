"""D1: concurrent vs sequential HTTP completions (same small prompt)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from mas.benchmarks.common import BenchRow, SuiteResult, timed_text_call
from mas.ingest import PaperDoc
from mas.llm import format_paper_block
from mas.prompts import SUMMARIZER_SYSTEM


def run_client_burst_suite(
    paper: PaperDoc,
    *,
    max_tokens: int,
    n_requests: int = 4,
) -> SuiteResult:
    block = format_paper_block(paper)
    rows: list[BenchRow] = []

    def _prompt(i: int) -> tuple[str, str]:
        return (
            SUMMARIZER_SYSTEM,
            f"{block}\n\nBurst request {i + 1}/{n_requests}. "
            "Reply with exactly 2 short bullets.",
        )

    t0 = time.perf_counter()
    seq_lats: list[float] = []
    for i in range(n_requests):
        system, user = _prompt(i)
        _t, wall, usage = timed_text_call(system, user, max_tokens=max_tokens)
        seq_lats.append(wall)
        rows.append(
            BenchRow(
                suite="client_burst",
                experiment="identical_prefix_burst",
                variant=f"sequential_{i + 1}",
                latency_sec=wall,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            )
        )
    seq_wall = time.perf_counter() - t0

    t0 = time.perf_counter()
    par_lats: list[float] = []

    def _one(i: int) -> tuple[int, float, dict]:
        system, user = _prompt(i)
        _t, wall, usage = timed_text_call(system, user, max_tokens=max_tokens)
        return i, wall, usage

    with ThreadPoolExecutor(max_workers=n_requests) as pool:
        futures = [pool.submit(_one, i) for i in range(n_requests)]
        for fut in as_completed(futures):
            i, wall, usage = fut.result()
            par_lats.append(wall)
            rows.append(
                BenchRow(
                    suite="client_burst",
                    experiment="identical_prefix_burst",
                    variant=f"parallel_{i + 1}",
                    latency_sec=wall,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
            )
    par_wall = time.perf_counter() - t0

    summary = {
        "n_requests": n_requests,
        "sequential_wall_sec": round(seq_wall, 3),
        "sequential_latency_sum_sec": round(sum(seq_lats), 3),
        "parallel_wall_sec": round(par_wall, 3),
        "parallel_max_request_sec": round(max(par_lats), 3) if par_lats else 0.0,
        "throughput_speedup": round(seq_wall / par_wall, 3) if par_wall else 0.0,
    }
    return SuiteResult(name="client_burst", rows=rows, summary=summary)
