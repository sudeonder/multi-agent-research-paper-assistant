"""Optional Weights & Biases logging for pipeline runs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

_telemetry: RunTelemetry | None = None


@dataclass
class LLMMetrics:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_sec: float = 0.0
    prompt_chars: int = 0
    n_images: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_sec": self.latency_sec,
            "prompt_chars": self.prompt_chars,
            "n_images": self.n_images,
        }


@dataclass
class RunTelemetry:
    enabled: bool = False
    project: str = "mas_ra"
    run_name: str | None = None
    agent_times: dict[str, float] = field(default_factory=dict)
    agent_outputs: dict[str, int] = field(default_factory=dict)
    llm_by_agent: dict[str, LLMMetrics] = field(default_factory=dict)
    ingest_sec: float = 0.0
    ingest_stats: dict[str, Any] = field(default_factory=dict)
    _run: Any = None

    def init(self, config: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        import wandb

        cfg = config or {}
        self._run = wandb.init(
            project=os.getenv("WANDB_PROJECT", self.project),
            name=self.run_name,
            config=cfg,
            reinit=True,
        )

    def finish(self) -> None:
        if not self.enabled or self._run is None:
            return
        import wandb

        self._log_summary()
        wandb.finish()
        self._run = None

    def record_agent(
        self,
        agent: str,
        wall_sec: float,
        output_text: str,
        llm: LLMMetrics | None = None,
    ) -> None:
        """Store metrics locally; flush to W&B at end (safe for parallel agents)."""
        self.agent_times[agent] = wall_sec
        self.agent_outputs[agent] = len(output_text)
        if llm is not None:
            self.llm_by_agent[agent] = llm

    def _agent_payload(self, agent: str) -> dict[str, float | int]:
        wall = self.agent_times[agent]
        payload: dict[str, float | int] = {
            f"agent/{agent}_sec": wall,
            f"output/{agent}_chars": self.agent_outputs.get(agent, 0),
        }
        llm = self.llm_by_agent.get(agent)
        if llm is not None:
            payload[f"llm/{agent}/latency_sec"] = llm.latency_sec
            if llm.prompt_tokens is not None:
                payload[f"llm/{agent}/prompt_tokens"] = llm.prompt_tokens
            if llm.completion_tokens is not None:
                payload[f"llm/{agent}/completion_tokens"] = llm.completion_tokens
            if llm.total_tokens is not None:
                payload[f"llm/{agent}/total_tokens"] = llm.total_tokens
            payload[f"llm/{agent}/prompt_chars"] = llm.prompt_chars
            payload[f"llm/{agent}/n_images"] = llm.n_images
        return payload

    def flush_agent_metrics(self) -> None:
        """Log all per-agent metrics in one place (avoids parallel wandb.log races)."""
        if not self.enabled or self._run is None:
            return
        import wandb

        # Fixed order so charts and tables always list every agent (incl. figure).
        order = (
            "planner",
            "summarizer",
            "methodology",
            "critic",
            "figure",
            "final_reviewer",
        )
        payload: dict[str, float | int] = {}
        for agent in order:
            if agent in self.agent_times:
                payload.update(self._agent_payload(agent))
        # Any extra agents not in order
        for agent in self.agent_times:
            if agent not in order:
                payload.update(self._agent_payload(agent))
        if payload:
            wandb.log(payload)

    def record_ingest(self, sec: float, stats: dict[str, Any]) -> None:
        self.ingest_sec = sec
        self.ingest_stats = stats
        if not self.enabled or self._run is None:
            return
        import wandb

        wandb.log(
            {
                "ingest/sec": sec,
                "ingest/n_pages": stats.get("n_pages", 0),
                "ingest/n_chars": stats.get("n_chars", 0),
                "ingest/n_figures": stats.get("n_figures", 0),
            }
        )

    def record_pipeline(
        self,
        *,
        graph_sec: float,
        total_sec: float,
        report_sec: float = 0.0,
    ) -> None:
        if not self.enabled or self._run is None:
            return
        import wandb

        parallel_agents = ("summarizer", "methodology", "critic", "figure")
        parallel_times = [self.agent_times[a] for a in parallel_agents if a in self.agent_times]
        parallel_max = max(parallel_times) if parallel_times else 0.0
        parallel_sum = sum(parallel_times)

        payload = {
            "pipeline/total_sec": total_sec,
            "pipeline/graph_sec": graph_sec,
            "pipeline/report_sec": report_sec,
            "pipeline/ingest_sec": self.ingest_sec,
            "pipeline/parallel_max_sec": parallel_max,
            "pipeline/parallel_sum_sec": parallel_sum,
        }
        planner = self.agent_times.get("planner", 0.0)
        final = self.agent_times.get("final_reviewer", 0.0)
        payload["pipeline/critical_path_est_sec"] = (
            self.ingest_sec + planner + parallel_max + final + report_sec
        )
        wandb.log(payload)
        # Per-agent scalars logged here (after graph completes, incl. figure).
        self.flush_agent_metrics()

    def _log_summary(self) -> None:
        import wandb

        columns = [
            "agent",
            "wall_sec",
            "latency_sec",
            "prompt_tokens",
            "completion_tokens",
            "output_chars",
            "n_images",
        ]
        table = wandb.Table(columns=columns)
        for agent, wall in sorted(self.agent_times.items()):
            llm = self.llm_by_agent.get(agent)
            table.add_data(
                agent,
                round(wall, 3),
                round(llm.latency_sec, 3) if llm else None,
                llm.prompt_tokens if llm else None,
                llm.completion_tokens if llm else None,
                self.agent_outputs.get(agent),
                llm.n_images if llm else 0,
            )
        wandb.log({"agent_summary": table})


def init_telemetry(
    enabled: bool,
    *,
    project: str = "mas_ra",
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
) -> RunTelemetry:
    global _telemetry
    _telemetry = RunTelemetry(enabled=enabled, project=project, run_name=run_name)
    _telemetry.init(config)
    return _telemetry


def get_telemetry() -> RunTelemetry:
    global _telemetry
    if _telemetry is None:
        _telemetry = RunTelemetry(enabled=False)
    return _telemetry
