"""CLI: ingest PDF + run multi-agent analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mas.config import get_settings
from mas.graph import run_analysis
from mas.ingest import ingest_pdf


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
    args = parser.parse_args(argv)

    cfg = get_settings()
    print(f"🚀 vLLM server: {cfg.vllm_base_url}  •  🤖 model: {cfg.model_name}")

    if args.agents_only:
        if not args.paper_json or not args.paper_json.is_file():
            print("error: --agents-only needs --paper-json", file=sys.stderr)
            return 1
        from mas.ingest import PaperDoc

        paper = PaperDoc.model_validate_json(args.paper_json.read_text())
    else:
        print(f"Ingesting {args.pdf} ...")
        paper = ingest_pdf(
            args.pdf,
            args.out_dir,
            max_figures=0 if args.skip_ingest else 12,
        )
        stem = args.pdf.stem
        cache = args.out_dir / stem / "paper.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(paper.model_dump_json(indent=2))
        print(f"Cached paper -> {cache}")

    print("Running agents (Planner -> S/M/C parallel -> Final) ...")
    result = run_analysis({"paper": paper})

    stem = Path(paper.source_path).stem
    out_base = args.out_dir / stem
    out_base.mkdir(parents=True, exist_ok=True)

    for key in ("plan", "summary", "methodology", "critique", "final_report"):
        text = result.get(key, "")
        if text:
            path = out_base / f"{key}.md"
            path.write_text(text, encoding="utf-8")
            print(f"Wrote {path}")

    meta = {
        "title": paper.title,
        "source": paper.source_path,
        "n_pages": paper.n_pages,
        "server": cfg.vllm_base_url,
        "model": cfg.model_name,
    }
    (out_base / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
