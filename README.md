# Multi-Agent Research Paper Assistant

Multi-agent research paper analysis: PDF ingest → LangGraph agents → consolidated report, backed by one shared vLLM server (Qwen2.5-VL-7B).

## Setup

Create the conda environment once (Python 3.12 + dependencies from `requirements.txt`):

```bash
cd ~/mas
bash scripts/setup_env.sh
```

If you prefer manual setup:

```bash
conda create -n mas python=3.12 -y
conda activate mas
pip install -r requirements.txt
```

Copy env config and set your vLLM server URL:

```bash
cp .env.example .env
# edit VLLM_BASE_URL (e.g. http://gpu4:8000/v1)
```

## Run pipeline

Prerequisite: vLLM server running on a GPU node (`sbatch scripts/serve_vllm.sh`).

```bash
cd ~/mas
conda activate mas
export PYTHONPATH=src

bash scripts/ingest_pdf.sh papers/attention-is-all-you-need-Paper.pdf
bash scripts/run_pipeline.sh --wandb
```

## Efficiency benchmarks

See [benchmarks/README.md](benchmarks/README.md). Quick start:

```bash
conda activate mas
export PYTHONPATH=src
bash scripts/run_benchmarks.sh
```

## Assignment deliverables

| Document | Description |
|----------|-------------|
| [docs/architecture.md](docs/architecture.md) | System architecture diagram (inference, orchestration, communication, model sharing) |
| [docs/technical_report.md](docs/technical_report.md) | One-page technical report (Markdown) |
| [docs/technical_report.tex](docs/technical_report.tex) | Formal paper-style report (LaTeX, two-column) |
