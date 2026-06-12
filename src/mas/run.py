"""CLI: ingest PDF + run multi-agent analysis."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from mas.config import get_settings
from mas.graph import run_analysis
from mas.ingest import ingest_pdf
from mas.report import build_report, write_deliverables
from mas.telemetry import get_telemetry, init_telemetry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-agent paper analysis (Phase 4)."
    )
    parser.add_argument("pdf", type=Path, help="Path to the research paper PDF")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip figure extraction (text-only, faster)",
    )
    parser.add_argument(
        "--agents-only",
        action="store_true",
        help="Skip ingest; requires --paper-json from a prior run",
    )
    parser.add_argument("--paper-json", type=Path, help="Cached PaperDoc JSON")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Only assemble report.md/json from existing outputs in -o/<stem>/",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Log metrics to Weights & Biases (project mas_ra by default)",
    )
    args = parser.parse_args(argv)

    cfg = get_settings()

    if args.report_only:
        if not args.pdf and not args.paper_json:
            print("error: --report-only needs a PDF path (for output folder name)", file=sys.stderr)
            return 1
        stem = (
            args.paper_json.parent.name
            if args.paper_json
            else args.pdf.stem
        )
        out_base = args.out_dir / stem
        if not out_base.is_dir():
            print(f"error: output dir not found: {out_base}", file=sys.stderr)
            return 1
        from mas.report import load_state_from_output_dir

        state, paper = load_state_from_output_dir(out_base)
        meta_path = out_base / "run_meta.json"
        run_meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {"server": cfg.vllm_base_url, "model": cfg.model_name}
        )
        report = build_report(state, paper=paper, run_meta=run_meta)
        paths = write_deliverables(report, out_base)
        print(f"Wrote {paths['markdown']}")
        print(f"Wrote {paths['json']}")
        return 0

    print(f"vLLM server: {cfg.vllm_base_url}  model: {cfg.model_name}")

    stem = args.pdf.stem if args.pdf else (args.paper_json.parent.name if args.paper_json else "run")
    run_name = os.getenv("WANDB_RUN_NAME", stem)
    init_telemetry(
        args.wandb,
        project=os.getenv("WANDB_PROJECT", "mas_ra"),
        run_name=run_name,
        config={
            "pdf": str(args.pdf) if args.pdf else None,
            "vllm_base_url": cfg.vllm_base_url,
            "model": cfg.model_name,
            "max_paper_chars": cfg.max_paper_chars,
            "agents_only": args.agents_only,
            "skip_ingest": args.skip_ingest,
            "graph": "parallel_send_join",
        },
    )
    if args.wandb:
        print(f"W&B logging enabled (project={os.getenv('WANDB_PROJECT', 'mas_ra')})")

    tel = get_telemetry()
    t_total = time.perf_counter()

    try:
        if args.agents_only:
            if not args.paper_json or not args.paper_json.is_file():
                print("error: --agents-only needs --paper-json", file=sys.stderr)
                return 1
            from mas.ingest import PaperDoc

            paper = PaperDoc.model_validate_json(args.paper_json.read_text())
        else:
            print(f"Ingesting {args.pdf} ...")
            t_ingest = time.perf_counter()
            paper = ingest_pdf(
                args.pdf,
                args.out_dir,
                max_figures=0 if args.skip_ingest else 12,
            )
            ingest_sec = time.perf_counter() - t_ingest
            tel.record_ingest(
                ingest_sec,
                {
                    "n_pages": paper.n_pages,
                    "n_chars": len(paper.full_text),
                    "n_figures": len(paper.figures),
                },
            )
            print(f"Ingest done in {ingest_sec:.1f}s")
            cache = args.out_dir / args.pdf.stem / "paper.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(paper.model_dump_json(indent=2))
            print(f"Cached paper -> {cache}")

        print(f"Paper figures extracted: {len(paper.figures)}")
        print(
            "Running agents (Planner -> S/M/C/Figure parallel -> join -> Final) ..."
        )
        t_graph = time.perf_counter()
        result = run_analysis({"paper": paper})
        graph_sec = time.perf_counter() - t_graph
        print(f"Agents done in {graph_sec:.1f}s")

        out_base = args.out_dir / Path(paper.source_path).stem
        out_base.mkdir(parents=True, exist_ok=True)

        for key in (
            "plan",
            "summary",
            "methodology",
            "critique",
            "figure_analysis",
            "final_report",
        ):
            text = result.get(key, "")
            if text:
                path = out_base / f"{key}.md"
                path.write_text(text, encoding="utf-8")
                print(f"Wrote {path}")

        meta = {
            "title": paper.title,
            "source": paper.source_path,
            "n_pages": paper.n_pages,
            "n_figures": len(paper.figures),
            "server": cfg.vllm_base_url,
            "model": cfg.model_name,
        }
        (out_base / "run_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

        t_report = time.perf_counter()
        report = build_report(result, paper=paper, run_meta=meta)
        paths = write_deliverables(report, out_base)
        report_sec = time.perf_counter() - t_report
        print(f"Wrote {paths['markdown']}")
        print(f"Wrote {paths['json']}")

        total_sec = time.perf_counter() - t_total
        tel.record_pipeline(
            graph_sec=graph_sec,
            total_sec=total_sec,
            report_sec=report_sec,
        )
        if tel.agent_times:
            print("\nAgent wall times (sec):")
            for name, sec in sorted(tel.agent_times.items()):
                print(f"  {name}: {sec:.2f}")
        if args.wandb:
            print(
                "W&B: see agent/*_sec, llm/*/prompt_tokens, pipeline/*, table agent_summary"
            )
        print(f"Done. Total wall time: {total_sec:.1f}s")
        return 0
    finally:
        tel.finish()


if __name__ == "__main__":
    raise SystemExit(main())
