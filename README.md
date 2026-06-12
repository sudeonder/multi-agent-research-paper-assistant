# Multi-Agent Research Paper Assistant

Multi-agent research paper analysis: PDF ingest → LangGraph agents → consolidated report, backed by one shared vLLM server (Qwen2.5-VL-7B).

## Run pipeline

```bash
conda activate mas && export PYTHONPATH=~/mas/src
bash scripts/ingest_pdf.sh papers/attention-is-all-you-need-Paper.pdf
bash scripts/run_pipeline.sh --wandb
```

## Efficiency benchmarks (Phase 7)

See [benchmarks/README.md](benchmarks/README.md). Quick start:

```bash
bash scripts/run_benchmarks.sh
```

## Assignment deliverables (Phase 8)

| Document | Description |
|----------|-------------|
| [docs/architecture.md](docs/architecture.md) | System architecture diagram (inference, orchestration, communication, model sharing) |
| [docs/technical_report.md](docs/technical_report.md) | One-page technical report (design, efficiency, results, discussion) |

Export to PDF (optional): open the Markdown in VS Code / Pandoc, or `pandoc docs/technical_report.md -o technical_report.pdf`.
