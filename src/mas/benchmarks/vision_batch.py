"""B1: one batched VLM request vs per-image requests."""

from __future__ import annotations

import time

from mas.benchmarks.common import BenchRow, SuiteResult
from mas.config import get_settings
from mas.ingest import PaperDoc
from mas.llm import chat_complete_vision
from mas.prompts import FIGURE_SYSTEM
from mas.telemetry import LLMMetrics


def run_vision_batch_suite(
    paper: PaperDoc,
    *,
    max_tokens: int,
) -> SuiteResult:
    if not paper.figures:
        return SuiteResult(
            name="vision_batch",
            summary={"skipped": True, "reason": "no figures in paper"},
        )

    cfg = get_settings()
    figures = paper.figures[: cfg.max_figures_per_request]
    paths = [f.path for f in figures]
    user = (
        f"Paper: {paper.title}\n"
        f"Benchmark: describe each of {len(paths)} images in 1 bullet.\n"
    )

    rows: list[BenchRow] = []

    m_batch = LLMMetrics()
    t0 = time.perf_counter()
    chat_complete_vision(
        FIGURE_SYSTEM,
        user,
        paths,
        max_tokens=max_tokens,
        temperature=0.2,
        llm_metrics=m_batch,
    )
    batch_wall = time.perf_counter() - t0
    rows.append(
        BenchRow(
            suite="vision_batch",
            experiment="figure_vlm",
            variant="single_request_all_images",
            latency_sec=batch_wall,
            prompt_tokens=m_batch.prompt_tokens,
            completion_tokens=m_batch.completion_tokens,
            total_tokens=m_batch.total_tokens,
            extra={"n_images": len(paths)},
        )
    )

    per_latencies: list[float] = []
    per_prompt_total = 0
    per_completion_total = 0
    for i, p in enumerate(paths, start=1):
        m = LLMMetrics()
        t0 = time.perf_counter()
        chat_complete_vision(
            FIGURE_SYSTEM,
            f"{user}\nImage {i} only.",
            [p],
            max_tokens=max_tokens,
            temperature=0.2,
            llm_metrics=m,
        )
        wall = time.perf_counter() - t0
        per_latencies.append(wall)
        if m.prompt_tokens:
            per_prompt_total += m.prompt_tokens
        if m.completion_tokens:
            per_completion_total += m.completion_tokens
        rows.append(
            BenchRow(
                suite="vision_batch",
                experiment="figure_vlm",
                variant=f"per_image_{i}",
                latency_sec=wall,
                prompt_tokens=m.prompt_tokens,
                completion_tokens=m.completion_tokens,
                total_tokens=m.total_tokens,
                extra={"path": p},
            )
        )

    per_sum = sum(per_latencies)
    summary = {
        "n_images": len(paths),
        "batched_latency_sec": round(batch_wall, 3),
        "per_image_latency_sum_sec": round(per_sum, 3),
        "batched_vs_per_image_sum_speedup": round(per_sum / batch_wall, 3)
        if batch_wall
        else 0.0,
        "per_image_prompt_tokens_sum": per_prompt_total,
        "batched_prompt_tokens": m_batch.prompt_tokens,
    }
    return SuiteResult(name="vision_batch", rows=rows, summary=summary)
