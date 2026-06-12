"""Run efficiency benchmarks against the shared vLLM server.

Usage:
  python -m mas.benchmarks run --suite all
  python -m mas.benchmarks run --suite prefix_cache,parallelism --tag prefix_on
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mas.benchmarks.client_burst import run_client_burst_suite
from mas.benchmarks.common import check_server, load_paper, results_dir, write_report
from mas.benchmarks.parallelism import (
    run_client_parallelism_suite,
    run_graph_parallelism_suite,
)
from mas.benchmarks.prefix_cache import run_prefix_cache_suite
from mas.benchmarks.vision_batch import run_vision_batch_suite
from mas.config import get_settings

SUITES = {
    "prefix_cache": "prefix_cache",
    "parallelism": "parallelism",
    "vision": "vision",
    "burst": "burst",
    "all": "all",
}


def _default_paper_json() -> Path:
    return Path("outputs/attention-is-all-you-need-Paper/paper.json")


def _run_suites(
    names: list[str],
    paper_json: Path,
    *,
    max_tokens: int,
    prefix_repeats: int,
    burst_n: int,
    tag: str,
    out_root: Path,
) -> int:
    paper = load_paper(paper_json)
    server = check_server()
    cfg = get_settings()

    want_all = "all" in names
    selected = set(names) - {"all"} if not want_all else set(SUITES) - {"all"}

    out_dir = results_dir(out_root, tag)
    suites = []
    t0 = time.perf_counter()

    print(f"Benchmark output -> {out_dir}")
    print(f"Server: {server['base_url']}  model: {server['model']}")
    print(f"Paper: {paper.title} ({paper.n_pages} pages, {len(paper.figures)} figures)")
    print(f"max_tokens={max_tokens}  tag={tag!r}")

    if "prefix_cache" in selected:
        print("\n=== A1 prefix_cache (sequential shared-prefix requests) ===")
        suites.append(
            run_prefix_cache_suite(paper, max_tokens=max_tokens, repeats=prefix_repeats)
        )
        print("  summary:", suites[-1].summary)

    if "parallelism" in selected:
        print("\n=== A2 parallelism (client thread pool) ===")
        suites.append(run_client_parallelism_suite(paper, max_tokens=max_tokens))
        print("  summary:", suites[-1].summary)
        print("\n=== A2 parallelism (LangGraph parallel vs sequential) ===")
        suites.append(run_graph_parallelism_suite(paper, max_tokens=max_tokens))
        print("  summary:", suites[-1].summary)

    if "vision" in selected:
        print("\n=== B1 vision_batch (one request vs per-image) ===")
        suites.append(run_vision_batch_suite(paper, max_tokens=max_tokens))
        print("  summary:", suites[-1].summary)

    if "burst" in selected:
        print("\n=== D1 client_burst (concurrent vs sequential HTTP) ===")
        suites.append(
            run_client_burst_suite(paper, max_tokens=max_tokens, n_requests=burst_n)
        )
        print("  summary:", suites[-1].summary)

    elapsed = time.perf_counter() - t0
    meta = {
        "paper_json": str(paper_json.resolve()),
        "server": server["base_url"],
        "model": cfg.model_name,
        "max_tokens": max_tokens,
        "prefix_repeats": prefix_repeats,
        "burst_n": burst_n,
        "total_benchmark_sec": round(elapsed, 2),
        "suites_run": [s.name for s in suites],
    }
    path = write_report(out_dir, tag=tag, suites=suites, meta=meta)
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Results: {path}")
    print(f"Summary: {out_dir / 'benchmark_summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MAS efficiency benchmarks")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run benchmark suites")
    run_p.add_argument(
        "--suite",
        default="all",
        help="Comma-separated: prefix_cache, parallelism, vision, burst, all",
    )
    run_p.add_argument(
        "--paper-json",
        type=Path,
        default=None,
        help="Cached paper.json from ingest (default: Attention paper output)",
    )
    run_p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Root directory for timestamped result folders",
    )
    run_p.add_argument(
        "--tag",
        default="run",
        help="Label for this run (e.g. prefix_on, prefix_off)",
    )
    run_p.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Short completions for faster benchmark runs",
    )
    run_p.add_argument(
        "--prefix-repeats",
        type=int,
        default=4,
        help="Number of sequential prefix-cache probe requests",
    )
    run_p.add_argument(
        "--burst-n",
        type=int,
        default=4,
        help="Concurrent/sequential requests in client_burst suite",
    )

    args = parser.parse_args(argv)
    if args.command != "run":
        parser.error(f"Unknown command {args.command}")

    paper_json = args.paper_json or _default_paper_json()
    if not paper_json.is_file():
        print(
            f"Missing {paper_json}. Run ingest first:\n"
            "  bash scripts/ingest_pdf.sh papers/attention-is-all-you-need-Paper.pdf",
            file=sys.stderr,
        )
        return 1

    names = [s.strip() for s in args.suite.split(",") if s.strip()]
    unknown = set(names) - set(SUITES)
    if unknown:
        print(f"Unknown suite(s): {unknown}. Choose from {sorted(SUITES)}", file=sys.stderr)
        return 1

    return _run_suites(
        names,
        paper_json,
        max_tokens=args.max_tokens,
        prefix_repeats=args.prefix_repeats,
        burst_n=args.burst_n,
        tag=args.tag,
        out_root=args.out_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
