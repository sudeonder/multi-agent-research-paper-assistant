"""LangGraph node functions — one per agent role."""

from __future__ import annotations

import time
from pathlib import Path

from mas.config import get_settings
from mas.ingest import PaperDoc
from mas.llm import chat_complete, chat_complete_vision, format_paper_block
from mas.telemetry import LLMMetrics, get_telemetry
from mas.prompts import (
    CRITIC_SYSTEM,
    FIGURE_SYSTEM,
    FINAL_REVIEWER_SYSTEM,
    METHODOLOGY_SYSTEM,
    PLANNER_SYSTEM,
    SUMMARIZER_SYSTEM,
)
from mas.state import AgentState


def _require_paper(state: AgentState) -> PaperDoc:
    paper = state.get("paper")
    if paper is None:
        raise ValueError("AgentState missing 'paper'; run ingestion first.")
    return paper


def _call_text(agent: str, system: str, user: str, **kwargs) -> str:
    tel = get_telemetry()
    print(f"[agent] {agent} started", flush=True)
    llm = LLMMetrics()
    t0 = time.perf_counter()
    out = chat_complete(system, user, llm_metrics=llm, **kwargs)
    elapsed = time.perf_counter() - t0
    tel.record_agent(agent, elapsed, out, llm)
    print(f"[agent] {agent} done ({elapsed:.1f}s)", flush=True)
    return out


def _call_vision(agent: str, system: str, user_text: str, paths: list[str], **kwargs) -> str:
    tel = get_telemetry()
    print(f"[agent] {agent} started ({len(paths)} image(s))", flush=True)
    llm = LLMMetrics()
    t0 = time.perf_counter()
    out = chat_complete_vision(system, user_text, paths, llm_metrics=llm, **kwargs)
    elapsed = time.perf_counter() - t0
    tel.record_agent(agent, elapsed, out, llm)
    print(f"[agent] {agent} done ({elapsed:.1f}s)", flush=True)
    return out


def _record_agent_only(agent: str, output_text: str) -> None:
    get_telemetry().record_agent(agent, 0.0, output_text, None)


def planner_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    user = (
        f"{format_paper_block(paper)}\n\n"
        "Task: Write a short analysis plan (bullets only)."
    )
    plan = _call_text("planner", PLANNER_SYSTEM, user, max_tokens=512, temperature=0.2)
    return {"plan": plan}


def summarizer_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    plan = state.get("plan", "")
    user = (
        f"{format_paper_block(paper)}\n\n"
        f"Planner notes:\n{plan}\n\n"
        "Task: Write the paper summary."
    )
    summary = _call_text("summarizer", SUMMARIZER_SYSTEM, user, max_tokens=2048)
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
    methodology = _call_text("methodology", METHODOLOGY_SYSTEM, user, max_tokens=2048)
    return {"methodology": methodology}


def critic_node(state: AgentState) -> dict:
    paper = _require_paper(state)
    user = (
        f"{format_paper_block(paper)}\n\n"
        "Task: Write critical analysis (limitations, gaps, improvements)."
    )
    critique = _call_text("critic", CRITIC_SYSTEM, user, max_tokens=2048)
    return {"critique": critique}


def figure_node(state: AgentState) -> dict:
    """Analyze all extracted figures in one VLM request (up to max_figures_per_request)."""
    paper = _require_paper(state)
    if not paper.figures:
        msg = (
            "_No figures were extracted from this PDF. "
            "Figure/table analysis is not available._"
        )
        print("[agent] figure skipped (no extracted figures)", flush=True)
        _record_agent_only("figure", msg)
        return {"figure_analysis": msg}

    cfg = get_settings()
    figures = paper.figures[: cfg.max_figures_per_request]
    paths = [f.path for f in figures]
    lines = [
        f"Paper title: {paper.title}",
        f"Attached images: {len(paths)} (in order, from the PDF).",
    ]
    if len(paper.figures) > len(figures):
        lines.append(
            f"Note: only the first {len(figures)} figures are shown "
            f"(server limit {cfg.max_figures_per_request} images per request)."
        )
    for i, fig in enumerate(figures, start=1):
        lines.append(
            f"Image {i}: page {fig.page}, file {Path(fig.path).name}, "
            f"size {fig.width}x{fig.height}px"
        )
    lines.append(
        "\nTask: Analyze each attached image. Use ## Figure N (page P) headings."
    )
    user_text = "\n".join(lines)

    analysis = _call_vision(
        "figure",
        FIGURE_SYSTEM,
        user_text,
        paths,
        max_tokens=2048,
        temperature=0.2,
    )
    return {"figure_analysis": analysis}


def final_reviewer_node(state: AgentState) -> dict:
    summary = state.get("summary", "").strip()
    methodology = state.get("methodology", "").strip()
    critique = state.get("critique", "").strip()
    figure_analysis = state.get("figure_analysis", "").strip()
    if not summary or not methodology or not critique:
        raise ValueError(
            "Final reviewer needs summary, methodology, and critique in state."
        )
    if not figure_analysis:
        figure_analysis = "_Figure analysis was not produced._"

    paper = state.get("paper")
    title = paper.title if paper else "Unknown"
    user = (
        f"Paper title: {title}\n\n"
        "## Summarizer output\n"
        f"{summary}\n\n"
        "## Methodology output\n"
        f"{methodology}\n\n"
        "## Figure / Table analysis\n"
        f"{figure_analysis}\n\n"
        "## Critic output\n"
        f"{critique}\n\n"
        "Task: Produce the final consolidated Markdown report."
    )
    final_report = _call_text(
        "final_reviewer", FINAL_REVIEWER_SYSTEM, user, max_tokens=3072
    )
    return {"final_report": final_report}
