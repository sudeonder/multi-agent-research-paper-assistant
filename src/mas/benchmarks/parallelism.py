"""A2: parallel vs sequential agent execution (client + LangGraph)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from mas.benchmarks.common import BenchRow, SuiteResult, timed_text_call
from mas.benchmarks.graphs import build_parallel_bench_graph, build_sequential_bench_graph
from mas.ingest import PaperDoc
from mas.llm import format_paper_block
from mas.prompts import CRITIC_SYSTEM, METHODOLOGY_SYSTEM, SUMMARIZER_SYSTEM


def _text_agent_calls(paper: PaperDoc, max_tokens: int) -> list[tuple[str, str, str]]:
    block = format_paper_block(paper)
    return [
        ("summarizer", SUMMARIZER_SYSTEM, f"{block}\n\nTask: 3-bullet summary."),
        (
            "methodology",
            METHODOLOGY_SYSTEM,
            f"{block}\n\nTask: 3-bullet methodology.",
        ),
        ("critic", CRITIC_SYSTEM, f"{block}\n\nTask: 3-bullet critique."),
    ]


def run_client_parallelism_suite(
    paper: PaperDoc,
    *,
    max_tokens: int,
) -> SuiteResult:
    calls = _text_agent_calls(paper, max_tokens)
    rows: list[BenchRow] = []

    t0 = time.perf_counter()
    seq_latencies: list[float] = []
    for name, system, user in calls:
        _t, wall, usage = timed_text_call(system, user, max_tokens=max_tokens)
        seq_latencies.append(wall)
        rows.append(
            BenchRow(
                suite="parallelism",
                experiment="client_text_agents",
                variant=f"sequential_{name}",
                latency_sec=wall,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            )
        )
    seq_wall = time.perf_counter() - t0

    t0 = time.perf_counter()
    par_latencies: list[float] = []

    def _one(item: tuple[str, str, str]) -> tuple[str, float, dict]:
        name, system, user = item
        _t, wall, usage = timed_text_call(system, user, max_tokens=max_tokens)
        return name, wall, usage

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_one, c) for c in calls]
        for fut in as_completed(futures):
            name, wall, usage = fut.result()
            par_latencies.append(wall)
            rows.append(
                BenchRow(
                    suite="parallelism",
                    experiment="client_text_agents",
                    variant=f"parallel_{name}",
                    latency_sec=wall,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
            )
    par_wall = time.perf_counter() - t0

    seq_sum = sum(seq_latencies)
    par_max = max(par_latencies) if par_latencies else par_wall
    summary = {
        "sequential_wall_sec": round(seq_wall, 3),
        "sequential_latency_sum_sec": round(seq_sum, 3),
        "parallel_wall_sec": round(par_wall, 3),
        "parallel_max_agent_sec": round(par_max, 3),
        "speedup_wall_vs_sequential_sum": round(seq_sum / par_wall, 3)
        if par_wall
        else 0.0,
        "speedup_sequential_sum_vs_parallel_max": round(seq_sum / par_max, 3)
        if par_max
        else 0.0,
    }
    return SuiteResult(name="parallelism_client", rows=rows, summary=summary)


def run_graph_parallelism_suite(
    paper: PaperDoc,
    *,
    max_tokens: int,
) -> SuiteResult:
    state = {"paper": paper}
    rows: list[BenchRow] = []

    g_seq = build_sequential_bench_graph(max_tokens)
    t0 = time.perf_counter()
    g_seq.invoke(state)
    seq_wall = time.perf_counter() - t0
    rows.append(
        BenchRow(
            suite="parallelism",
            experiment="langgraph_analysis",
            variant="sequential_chain",
            latency_sec=seq_wall,
            extra={"nodes": "planner->s->m->c->figure"},
        )
    )

    g_par = build_parallel_bench_graph(max_tokens)
    t0 = time.perf_counter()
    g_par.invoke(state)
    par_wall = time.perf_counter() - t0
    rows.append(
        BenchRow(
            suite="parallelism",
            experiment="langgraph_analysis",
            variant="parallel_send_join",
            latency_sec=par_wall,
            extra={"nodes": "planner->Send(s,m,c,figure)->join"},
        )
    )

    summary = {
        "sequential_wall_sec": round(seq_wall, 3),
        "parallel_wall_sec": round(par_wall, 3),
        "speedup_sequential_over_parallel": round(seq_wall / par_wall, 3)
        if par_wall
        else 0.0,
        "time_saved_sec": round(seq_wall - par_wall, 3),
    }
    return SuiteResult(name="parallelism_graph", rows=rows, summary=summary)
