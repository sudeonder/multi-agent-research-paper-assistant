# Efficiency benchmarks (Phase 7)

Measures inference efficiency of the shared vLLM server and the MAS client/orchestration layer. Results are written under `benchmarks/results/<timestamp>_<tag>/`.

## Prerequisites

1. vLLM server running (`scripts/serve_vllm.sh` or `serve_vllm_no_prefix.sh`).
2. Paper ingested so figure PNG paths exist:

```bash
bash scripts/ingest_pdf.sh papers/attention-is-all-you-need-Paper.pdf
```

3. `.env` points at the live server (`VLLM_BASE_URL`, `VLLM_MODEL`).

## Quick run (all suites)

```bash
bash scripts/run_benchmarks.sh
```

Optional env vars: `TAG=prefix_on`, `SUITE=prefix_cache`, `MAX_TOKENS=128`.

## Suites

| ID | Suite | What it measures |
|----|--------|------------------|
| **A1** | `prefix_cache` | Sequential requests with the same paper prefix. Compare `cold_over_warm_mean` between server with and without `--enable-prefix-caching`. |
| **A2** | `parallelism` | (1) Three text agents via thread pool vs sequential HTTP. (2) LangGraph parallel `Send`+join vs sequential chain (planner→S→M→C→figure). |
| **B1** | `vision` | One multimodal request with all figures vs one request per image. |
| **D1** | `burst` | Four concurrent vs four sequential completions (same prefix). |

## A1 ablation: prefix caching ON vs OFF

**ON** (default server):

```bash
# sbatch scripts/serve_vllm.sh  (already has --enable-prefix-caching)
bash scripts/run_benchmarks.sh --suite prefix_cache --tag prefix_on
```

**OFF** — stop the cached server, start without prefix caching, update `.env` if the node/port changed, then:

```bash
# sbatch scripts/serve_vllm_no_prefix.sh
bash scripts/run_benchmarks.sh --suite prefix_cache --tag prefix_off
```

Compare `benchmark_summary.md` in both result folders: lower `warm_mean_latency_sec` and higher `cold_over_warm_mean` on the ON server indicate prefix-cache benefit.

## Partial runs

```bash
python -m mas.benchmarks run --suite parallelism,vision --tag smoke --max-tokens 64
```

## Outputs

- `benchmark_results.json` — raw rows + summary stats per suite
- `benchmark_summary.md` — tables for the technical report

## Relating to production pipeline

A full `mas.run` logs `pipeline/parallel_max_sec` and `pipeline/parallel_sum_sec` to W&B. Benchmark **A2** isolates the same idea with short completions so ablations finish in minutes instead of running six full agents twice.
