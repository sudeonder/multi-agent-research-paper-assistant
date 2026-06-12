"""Shared helpers for efficiency benchmarks."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mas.config import get_settings
from mas.ingest import PaperDoc
from mas.llm import chat_complete, get_client


@dataclass
class BenchRow:
    """One measured experiment row."""

    suite: str
    experiment: str
    variant: str
    latency_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteResult:
    name: str
    rows: list[BenchRow] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "summary": self.summary,
            "rows": [r.to_dict() for r in self.rows],
        }


def load_paper(paper_json: Path) -> PaperDoc:
    data = json.loads(paper_json.read_text())
    return PaperDoc.model_validate(data)


def check_server() -> dict[str, str]:
    cfg = get_settings()
    client = get_client(cfg)
    models = client.models.list()
    names = [m.id for m in models.data]
    if cfg.model_name not in names:
        raise RuntimeError(
            f"Model {cfg.model_name!r} not in server models: {names}"
        )
    return {"base_url": cfg.vllm_base_url, "model": cfg.model_name}


def results_dir(out_root: Path, tag: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_root / f"{ts}_{tag}" if tag else out_root / ts
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_report(
    out_dir: Path,
    *,
    tag: str,
    suites: list[SuiteResult],
    meta: dict[str, Any] | None = None,
) -> Path:
    payload = {
        "tag": tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "meta": meta or {},
        "suites": [s.to_dict() for s in suites],
    }
    path = out_dir / "benchmark_results.json"
    path.write_text(json.dumps(payload, indent=2))
    md = out_dir / "benchmark_summary.md"
    md.write_text(_format_markdown(payload))
    return path


def _format_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# MAS efficiency benchmarks",
        "",
        f"- Tag: `{payload.get('tag', '')}`",
        f"- Created: {payload.get('created_at', '')}",
        "",
    ]
    meta = payload.get("meta") or {}
    if meta:
        lines.append("## Run metadata")
        for k, v in meta.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    for suite in payload.get("suites", []):
        lines.append(f"## {suite['name']}")
        summary = suite.get("summary") or {}
        if summary:
            lines.append("")
            for k, v in summary.items():
                lines.append(f"- **{k}**: {v}")
            lines.append("")
        lines.append("| experiment | variant | latency (s) | prompt tok | completion tok | notes |")
        lines.append("|------------|---------|-------------|------------|----------------|-------|")
        for row in suite.get("rows", []):
            extra = row.get("extra") or {}
            note = extra.get("note", "")
            lines.append(
                f"| {row['experiment']} | {row['variant']} | "
                f"{row['latency_sec']:.3f} | {row.get('prompt_tokens') or ''} | "
                f"{row.get('completion_tokens') or ''} | {note} |"
            )
        lines.append("")
    return "\n".join(lines)


def timed_text_call(
    system: str,
    user: str,
    *,
    max_tokens: int,
    temperature: float = 0.2,
) -> tuple[str, float, dict[str, int | None]]:
    from mas.telemetry import LLMMetrics

    m = LLMMetrics()
    t0 = time.perf_counter()
    text = chat_complete(
        system,
        user,
        max_tokens=max_tokens,
        temperature=temperature,
        llm_metrics=m,
    )
    wall = time.perf_counter() - t0
    usage = {
        "prompt_tokens": m.prompt_tokens,
        "completion_tokens": m.completion_tokens,
        "total_tokens": m.total_tokens,
    }
    return text, wall, usage
