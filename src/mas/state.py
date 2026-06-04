"""LangGraph shared state schema."""

from __future__ import annotations

from typing import TypedDict

from mas.ingest import PaperDoc


class AgentState(TypedDict, total=False):
    """Blackboard passed between all agent nodes."""

    paper: PaperDoc
    plan: str
    summary: str
    methodology: str
    critique: str
    figure_analysis: str  # Phase 5
    final_report: str
