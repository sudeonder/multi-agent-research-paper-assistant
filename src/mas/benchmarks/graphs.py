"""Parallel vs sequential LangGraph variants for benchmarking."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from mas.benchmarks.nodes import (
    bench_critic_node,
    bench_figure_node,
    bench_methodology_node,
    bench_planner_node,
    bench_summarizer_node,
)
from mas.state import AgentState


def _join(_state: AgentState) -> dict:
    return {}


def _fan_out(state: AgentState) -> list[Send]:
    return [
        Send("summarizer", state),
        Send("methodology", state),
        Send("critic", state),
        Send("figure", state),
    ]


def build_parallel_bench_graph(max_tokens: int):
    b = StateGraph(AgentState)
    b.add_node("planner", partial(bench_planner_node, max_tokens=max_tokens))
    b.add_node("summarizer", partial(bench_summarizer_node, max_tokens=max_tokens))
    b.add_node("methodology", partial(bench_methodology_node, max_tokens=max_tokens))
    b.add_node("critic", partial(bench_critic_node, max_tokens=max_tokens))
    b.add_node("figure", partial(bench_figure_node, max_tokens=max_tokens))
    b.add_node("join", _join)
    b.add_edge(START, "planner")
    b.add_conditional_edges("planner", _fan_out)
    for n in ("summarizer", "methodology", "critic", "figure"):
        b.add_edge(n, "join")
    b.add_edge("join", END)
    return b.compile()


def build_sequential_bench_graph(max_tokens: int):
    b = StateGraph(AgentState)
    b.add_node("planner", partial(bench_planner_node, max_tokens=max_tokens))
    b.add_node("summarizer", partial(bench_summarizer_node, max_tokens=max_tokens))
    b.add_node("methodology", partial(bench_methodology_node, max_tokens=max_tokens))
    b.add_node("critic", partial(bench_critic_node, max_tokens=max_tokens))
    b.add_node("figure", partial(bench_figure_node, max_tokens=max_tokens))
    b.add_edge(START, "planner")
    b.add_edge("planner", "summarizer")
    b.add_edge("summarizer", "methodology")
    b.add_edge("methodology", "critic")
    b.add_edge("critic", "figure")
    b.add_edge("figure", END)
    return b.compile()
