"""LangGraph workflow: Planner -> parallel analysis -> Final Reviewer."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from mas.agents import (
    critic_node,
    final_reviewer_node,
    methodology_node,
    planner_node,
    summarizer_node,
)
from mas.state import AgentState


def build_graph():
    """Compile the multi-agent analysis graph."""
    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("methodology", methodology_node)
    builder.add_node("critic", critic_node)
    builder.add_node("final_reviewer", final_reviewer_node)

    builder.add_edge(START, "planner")
    # Fan-out: three analysis agents in parallel (same shared paper prefix).
    builder.add_edge("planner", "summarizer")
    builder.add_edge("planner", "methodology")
    builder.add_edge("planner", "critic")
    # Fan-in: final reviewer after all three complete.
    builder.add_edge("summarizer", "final_reviewer")
    builder.add_edge("methodology", "final_reviewer")
    builder.add_edge("critic", "final_reviewer")
    builder.add_edge("final_reviewer", END)

    return builder.compile()


# Singleton compiled graph for reuse.
GRAPH = build_graph()


def run_analysis(state: AgentState) -> AgentState:
    """Run the full pipeline and return final state."""
    return GRAPH.invoke(state)
