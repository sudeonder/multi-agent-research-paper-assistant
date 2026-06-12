"""LangGraph workflow: Planner -> parallel analysis (incl. Figure) -> Final Reviewer."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from mas.agents import (
    critic_node,
    figure_node,
    final_reviewer_node,
    methodology_node,
    planner_node,
    summarizer_node,
)
from mas.state import AgentState


def _join_analyses(state: AgentState) -> dict:
    """Barrier: wait for summarizer, methodology, critic, and figure."""
    return {}


def _fan_out_after_planner(state: AgentState) -> list[Send]:
    """Schedule all four analysis agents in parallel (explicit Send)."""
    return [
        Send("summarizer", state),
        Send("methodology", state),
        Send("critic", state),
        Send("figure", state),
    ]


def build_graph():
    """Compile the multi-agent analysis graph.

    Flow:
      planner
        --Send--> summarizer, methodology, critic, figure  (parallel)
        --> join_analyses  (waits for all four)
        --> final_reviewer
        --> END

    Uses Send() for fan-out so all four branches are scheduled reliably.
    join_analyses ensures final_reviewer never runs before figure finishes.
    """
    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("methodology", methodology_node)
    builder.add_node("critic", critic_node)
    builder.add_node("figure", figure_node)
    builder.add_node("join_analyses", _join_analyses)
    builder.add_node("final_reviewer", final_reviewer_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", _fan_out_after_planner)
    builder.add_edge("summarizer", "join_analyses")
    builder.add_edge("methodology", "join_analyses")
    builder.add_edge("critic", "join_analyses")
    builder.add_edge("figure", "join_analyses")
    builder.add_edge("join_analyses", "final_reviewer")
    builder.add_edge("final_reviewer", END)

    return builder.compile()


GRAPH = build_graph()


def run_analysis(state: AgentState) -> AgentState:
    """Run the full pipeline and return final state."""
    return GRAPH.invoke(state)
