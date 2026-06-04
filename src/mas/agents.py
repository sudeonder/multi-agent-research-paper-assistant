"""LangGraph node functions — one per agent role."""

from __future__ import annotations

from mas.ingest import PaperDoc
from mas.llm import chat_complete, format_paper_block
from mas.prompts import (
    CRITIC_SYSTEM,
    FINAL_REVIEWER_SYSTEM,
    METHODOLOGY_SYSTEM,
    PLANNER_SYSTEM,
    SUMMARIZER_SYSTEM,
    METADATA_SYSTEM,
)
from mas.state import AgentState


def _require_paper(state: AgentState) -> PaperDoc:
    paper = state.get("paper")
    if paper is None:
        raise ValueError("AgentState missing 'paper'; run ingestion first.")
    return paper


def planner_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    user = (
        f"{format_paper_block(paper)}\n\n"
        "Task: Write a short analysis plan (bullets only)."
    )
    plan = chat_complete(PLANNER_SYSTEM, user, max_tokens=512, temperature=0.2)
    return {"plan": plan}


def summarizer_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    plan = state.get("plan", "")
    user = (
        f"{format_paper_block(paper)}\n\n"
        f"Planner notes:\n{plan}\n\n"
        "Task: Write the paper summary."
    )
    summary = chat_complete(SUMMARIZER_SYSTEM, user, max_tokens=2048)
    return {"summary": summary}


def methodology_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    # Prefer detected Model/Methods sections when available.
    extra = ""
    for key in ("Model", "Methods", "Methodology", "Approach", "Experiments"):
        if key in paper.sections:
            extra += f"\n\n## Section: {key}\n{paper.sections[key][:12000]}"
    user = (
        f"{format_paper_block(paper)}{extra}\n\n"
        "Task: Extract methodology and experimental details."
    )
    methodology = chat_complete(METHODOLOGY_SYSTEM, user, max_tokens=2048)
    return {"methodology": methodology}


def critic_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    user = (
        f"{format_paper_block(paper)}\n\n"
        "Task: Write critical analysis (limitations, gaps, improvements)."
    )
    critique = chat_complete(CRITIC_SYSTEM, user, max_tokens=2048)
    return {"critique": critique}


def final_reviewer_node(state: AgentState) -> dict:
    summary = state.get("summary", "").strip()
    methodology = state.get("methodology", "").strip()
    critique = state.get("critique", "").strip()
    if not summary or not methodology or not critique:
        raise ValueError(
            "Final reviewer needs summary, methodology, and critique in state."
        )
    paper = state.get("paper")
    title = paper.title if paper else "Unknown"
    user = (
        f"Paper title: {title}\n\n"
        "## Summarizer output\n"
        f"{summary}\n\n"
        "## Methodology output\n"
        f"{methodology}\n\n"
        "## Critic output\n"
        f"{critique}\n\n"
        "Task: Produce the final consolidated Markdown report."
    )
    final_report = chat_complete(FINAL_REVIEWER_SYSTEM, user, max_tokens=3072)
    return {"final_report": final_report}


# EXTRA Agents

def metadata_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    user = (
        f"{format_paper_block(paper)}\n\n"
        "Task: Extract the metadata of the paper from the paper title, author, and abstract."
    )
    metadata = chat_complete(METADATA_SYSTEM, user, max_tokens=2048)
    return {"metadata": metadata}