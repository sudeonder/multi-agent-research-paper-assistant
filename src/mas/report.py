"""Phase 6: assemble assignment deliverables into one consolidated report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mas.ingest import PaperDoc
from mas.state import AgentState


class ConsolidatedReport(BaseModel):
    """Four required outputs plus metadata for submission."""

    title: str
    source_path: str
    generated_at: str
    paper_summary: str
    critical_analysis: str
    figure_table_analysis: str
    final_consolidated_report: str
    plan: str = ""
    methodology: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def build_report(
    state: AgentState,
    *,
    paper: PaperDoc | None = None,
    run_meta: dict[str, Any] | None = None,
) -> ConsolidatedReport:
    """Map agent state to the four required deliverable sections."""
    doc = paper or state.get("paper")
    title = doc.title if doc else "Unknown"
    source = doc.source_path if doc else ""

    summary = (state.get("summary") or "").strip()
    methodology = (state.get("methodology") or "").strip()
    critique = (state.get("critique") or "").strip()
    figure_analysis = (state.get("figure_analysis") or "").strip()
    final_report = (state.get("final_report") or "").strip()
    plan = (state.get("plan") or "").strip()

    if not figure_analysis:
        figure_analysis = (
            "_No figure or table analysis was produced for this run._"
        )

    if not final_report:
        final_report = _stitch_final_report(
            title=title,
            summary=summary,
            methodology=methodology,
            figure_analysis=figure_analysis,
            critique=critique,
        )

    meta = dict(run_meta or {})
    if doc:
        meta.setdefault("n_pages", doc.n_pages)
        meta.setdefault("n_figures", len(doc.figures))

    return ConsolidatedReport(
        title=title,
        source_path=source,
        generated_at=datetime.now(timezone.utc).isoformat(),
        paper_summary=summary or "_Summary not available._",
        critical_analysis=critique or "_Critical analysis not available._",
        figure_table_analysis=figure_analysis,
        final_consolidated_report=final_report,
        plan=plan,
        methodology=methodology,
        metadata=meta,
    )


def _stitch_final_report(
    *,
    title: str,
    summary: str,
    methodology: str,
    figure_analysis: str,
    critique: str,
) -> str:
    """Fallback if Final Reviewer did not run."""
    parts = [f"# Consolidated Report: {title}\n"]
    if summary:
        parts.append("## Paper Summary\n" + summary)
    if methodology:
        parts.append("## Methodology\n" + methodology)
    if figure_analysis:
        parts.append("## Figure and Table Analysis\n" + figure_analysis)
    if critique:
        parts.append("## Critical Analysis\n" + critique)
    return "\n\n".join(parts)


def render_markdown(report: ConsolidatedReport) -> str:
    """Single Markdown file with all required sections for reviewers."""
    lines = [
        f"# Multi-Agent Paper Analysis: {report.title}",
        "",
        f"- **Source:** `{report.source_path}`",
        f"- **Generated (UTC):** {report.generated_at}",
        "",
        "---",
        "",
        "# 1. Paper Summary",
        "",
        report.paper_summary,
        "",
        "---",
        "",
        "# 2. Critical Analysis",
        "",
        report.critical_analysis,
        "",
        "---",
        "",
        "# 3. Figure / Table Analysis",
        "",
        report.figure_table_analysis,
        "",
        "---",
        "",
        "# 4. Final Consolidated Report",
        "",
        report.final_consolidated_report,
        "",
    ]
    if report.plan or report.methodology:
        lines.extend(
            [
                "---",
                "",
                "## Appendix: Additional Agent Outputs",
                "",
            ]
        )
        if report.plan:
            lines.extend(["### Planner\n", report.plan, ""])
        if report.methodology:
            lines.extend(["### Methodology (detailed)\n", report.methodology, ""])
    return "\n".join(lines)


def write_deliverables(
    report: ConsolidatedReport,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Write report.md and report.json; return paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / "report.md"
    json_path = out_dir / "report.json"

    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return {"markdown": md_path, "json": json_path}


def load_state_from_output_dir(out_dir: str | Path) -> tuple[AgentState, PaperDoc | None]:
    """Rebuild minimal state from per-agent .md files (for --report-only)."""
    out_dir = Path(out_dir)
    state: AgentState = {}

    paper_json = out_dir / "paper.json"
    if paper_json.is_file():
        from mas.ingest import PaperDoc

        state["paper"] = PaperDoc.model_validate_json(paper_json.read_text())

    for key, filename in (
        ("plan", "plan.md"),
        ("summary", "summary.md"),
        ("methodology", "methodology.md"),
        ("critique", "critique.md"),
        ("figure_analysis", "figure_analysis.md"),
        ("final_report", "final_report.md"),
    ):
        path = out_dir / filename
        if path.is_file():
            state[key] = path.read_text(encoding="utf-8")

    return state, state.get("paper")
