"""A1: measure shared-prefix benefit (cold vs warm on same server)."""

from __future__ import annotations

import statistics

from mas.benchmarks.common import BenchRow, SuiteResult, timed_text_call
from mas.ingest import PaperDoc
from mas.llm import format_paper_block
from mas.prompts import CRITIC_SYSTEM, METHODOLOGY_SYSTEM, SUMMARIZER_SYSTEM


def run_prefix_cache_suite(
    paper: PaperDoc,
    *,
    max_tokens: int,
    repeats: int,
) -> SuiteResult:
    """Fire N text agents sequentially with the same paper block prefix.

    On a server with ``--enable-prefix-caching``, request 1 is typically slower
    (cold prefix); later requests reuse KV for the shared paper prefix.
    Re-run the same suite against a server started *without* prefix caching
    (``scripts/serve_vllm_no_prefix.sh``) and compare warm speedups.
    """
    block = format_paper_block(paper)
    agents = [
        ("summarizer", SUMMARIZER_SYSTEM, "List 3 key contributions."),
        ("methodology", METHODOLOGY_SYSTEM, "List 3 methodological points."),
        ("critic", CRITIC_SYSTEM, "List 3 limitations."),
    ]
    # Pad to ``repeats`` by cycling agents.
    while len(agents) < repeats:
        agents.append(agents[len(agents) % 3])

    latencies: list[float] = []
    rows: list[BenchRow] = []
    for i, (name, system, task) in enumerate(agents[:repeats]):
        user = f"{block}\n\nBenchmark request {i + 1}.\nTask: {task}"
        _text, wall, usage = timed_text_call(system, user, max_tokens=max_tokens)
        latencies.append(wall)
        rows.append(
            BenchRow(
                suite="prefix_cache",
                experiment="sequential_shared_prefix",
                variant=f"request_{i + 1}_{name}",
                latency_sec=wall,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                extra={"agent": name, "index": i + 1},
            )
        )

    cold = latencies[0]
    warm = latencies[1:] if len(latencies) > 1 else []
    warm_mean = statistics.mean(warm) if warm else cold
    summary = {
        "repeats": repeats,
        "cold_latency_sec": round(cold, 3),
        "warm_mean_latency_sec": round(warm_mean, 3),
        "warm_median_latency_sec": round(statistics.median(warm), 3) if warm else None,
        "cold_over_warm_mean": round(cold / warm_mean, 3) if warm_mean else 1.0,
        "note": (
            "Compare cold_over_warm_mean between prefix-caching ON vs OFF servers."
        ),
    }
    return SuiteResult(name="prefix_cache", rows=rows, summary=summary)
