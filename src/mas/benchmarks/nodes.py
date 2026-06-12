"""Lightweight graph nodes for benchmarking (short completions)."""

from __future__ import annotations

from mas.benchmarks.common import timed_text_call
from mas.ingest import PaperDoc
from mas.llm import chat_complete_vision, format_paper_block
from mas.prompts import (
    CRITIC_SYSTEM,
    FIGURE_SYSTEM,
    METHODOLOGY_SYSTEM,
    PLANNER_SYSTEM,
    SUMMARIZER_SYSTEM,
)
from mas.state import AgentState

_BENCH_TASK = (
    "Benchmark mode: reply in at most 3 short bullet points. "
    "Do not write a full report."
)


def _paper(state: AgentState) -> PaperDoc:
    paper = state.get("paper")
    if paper is None:
        raise ValueError("benchmark state missing paper")
    return paper


def bench_planner_node(state: AgentState, *, max_tokens: int) -> dict:
    paper = _paper(state)
    user = f"{format_paper_block(paper)}\n\n{_BENCH_TASK}"
    text, wall, usage = timed_text_call(
        PLANNER_SYSTEM, user, max_tokens=max_tokens
    )
    return {"plan": text, "_bench_planner_sec": wall, "_bench_usage_planner": usage}


def bench_summarizer_node(state: AgentState, *, max_tokens: int) -> dict:
    paper = _paper(state)
    plan = state.get("plan", "")
    user = (
        f"{format_paper_block(paper)}\n\nPlanner notes:\n{plan}\n\n{_BENCH_TASK}"
    )
    text, wall, usage = timed_text_call(
        SUMMARIZER_SYSTEM, user, max_tokens=max_tokens
    )
    return {"summary": text, "_bench_summarizer_sec": wall}


def bench_methodology_node(state: AgentState, *, max_tokens: int) -> dict:
    paper = _paper(state)
    plan = state.get("plan", "")
    user = (
        f"{format_paper_block(paper)}\n\nPlanner notes:\n{plan}\n\n{_BENCH_TASK}"
    )
    text, wall, usage = timed_text_call(
        METHODOLOGY_SYSTEM, user, max_tokens=max_tokens
    )
    return {"methodology": text, "_bench_methodology_sec": wall}


def bench_critic_node(state: AgentState, *, max_tokens: int) -> dict:
    paper = _paper(state)
    plan = state.get("plan", "")
    user = (
        f"{format_paper_block(paper)}\n\nPlanner notes:\n{plan}\n\n{_BENCH_TASK}"
    )
    text, wall, usage = timed_text_call(
        CRITIC_SYSTEM, user, max_tokens=max_tokens
    )
    return {"critique": text, "_bench_critic_sec": wall}


def bench_figure_node(state: AgentState, *, max_tokens: int) -> dict:
    from mas.config import get_settings

    paper = _paper(state)
    if not paper.figures:
        return {"figure_analysis": "_no figures_", "_bench_figure_sec": 0.0}
    cfg = get_settings()
    figures = paper.figures[: cfg.max_figures_per_request]
    paths = [f.path for f in figures]
    user = (
        f"Paper: {paper.title}\nImages: {len(paths)}\n\n"
        f"{_BENCH_TASK} One bullet per image."
    )
    import time

    t0 = time.perf_counter()
    text = chat_complete_vision(
        FIGURE_SYSTEM,
        user,
        paths,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    return {"figure_analysis": text, "_bench_figure_sec": time.perf_counter() - t0}
