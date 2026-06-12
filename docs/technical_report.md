# Multi-Agent Research Paper Assistant — Technical Report (1 page)

**Authors:** [your name] · **Model:** Qwen2.5-VL-7B-Instruct · **Stack:** vLLM 0.22, LangGraph 1.2.2, PyMuPDF · **Test paper:** *Attention Is All You Need* (11 pages, 3 figures)

---

## 1. System design

We built a **multi-agent PDF analysis pipeline** on a SLURM cluster. A CPU client on the login node ingests a paper, runs a LangGraph workflow, and writes per-agent Markdown plus a consolidated report. All inference uses **one shared vLLM server** on a single RTX 4090 (see architecture diagram in `docs/architecture.md`).

**Ingestion** (`ingest.py`) extracts full text, section hints, and figure PNGs into a `PaperDoc` object cached as `paper.json`.

**Orchestration** (`graph.py`) implements six roles: **Planner** produces a short plan; **Summarizer**, **Methodology**, **Critic**, and **Figure** run **in parallel** via LangGraph `Send()`; a **`join_analyses` barrier** ensures **Final Reviewer** waits for all four (including the VLM figure agent). Agents communicate through a shared **`AgentState`** blackboard (plan, summary, methodology, critique, figure_analysis, final_report)—not direct message passing.

**Model access** is uniform: each node calls `llm.py`, which POSTs to `/v1/chat/completions` on the shared server. Text agents reuse `format_paper_block(paper)` for consistent paper context; the Figure agent sends one multimodal request with up to four base64 images.

---

## 2. Efficient inference strategy

| Technique | Implementation | Rationale |
|-----------|----------------|-----------|
| **Single shared VLM** | One `vllm serve` job; `VLLM_BASE_URL` in `.env` | One 7B copy in VRAM (~20 GB); no per-agent model loads |
| **Prefix caching** | `--enable-prefix-caching` in `serve_vllm.sh` | Reuse KV blocks when prompt prefixes match (benchmarked ON vs OFF) |
| **Parallel agents** | `Send()` fan-out + join barrier | Overlap I/O-bound HTTP waits; wall time ≈ max(agent times), not sum |
| **Standardized paper block** | `format_paper_block()` in every text prompt | Same document prefix across agents; aids cache-friendly prompts |
| **Batched vision** | One `chat_complete_vision()` call with all figures | Fewer round-trips than per-image requests |
| **Short benchmark mode** | `max_tokens=128` in benchmarks | Isolates scheduling/cache effects without full 2k-token generations |

vLLM handles concurrent requests with **continuous batching** on one GPU: multiple agent HTTP calls queue and share the same engine rather than loading separate models.

---

## 3. Experimental results

**End-to-end pipeline** (full `max_tokens`, W&B run on *Attention* paper, gpu3:8000):

| Metric | Value |
|--------|------:|
| Total wall time | **78.3 s** |
| Ingest | 0.4 s |
| Agent graph | 77.8 s |
| Parallel wave (max of S/M/C/Figure) | **23.9 s** |
| Parallel wave (sum if sequential) | 68.8 s |
| Final Reviewer | 48.5 s |

Parallel analysis saves ~**45 s** versus running the four analysis agents strictly one-after-another (68.8 − 23.9). Critical path ≈ ingest + planner + **parallel_max** + final.

**Controlled benchmarks** (`max_tokens=128`, same paper, `benchmarks/results/`):

| Experiment | Result |
|------------|--------|
| **A2 Client parallelism** (3 text agents) | 6.51 s sequential → **2.28 s** parallel wall (**2.86×**) |
| **A2 LangGraph** parallel vs sequential chain | 10.46 s → **3.82 s** (**2.74×**) |
| **B1 Vision batching** (3 figures) | 6.94 s per-image sum → **2.76 s** batched (**2.52×**) |
| **D1 HTTP burst** (4 requests) | 4.20 s → **1.30 s** parallel (**3.22×**) |
| **A1 Prefix probe** (4 sequential, cache ON) | cold 2.19 s, warm mean 2.31 s — limited gain when **system prompts differ** per agent; stronger effect expected on identical full prefixes (see burst suite) |

---

## 4. Reflection and discussion

**Strengths:** The design meets the assignment constraints: ≥3 agents, one shared inference server, LangGraph orchestration, and measurable efficiency gains from parallelism and batched VLM calls. Optional W&B telemetry (`mas_ra`) logs per-agent latency and token usage for reproducibility.

**Limitations:** (1) GPU nodes are not fully isolated—other vLLM jobs can share VRAM. (2) Prefix-cache benefit across agents is reduced because each role uses a **different system prompt**, so token-level prefixes diverge at the start of the composed prompt; caching helps most for repeated identical requests. (3) Final Reviewer is sequential and dominates wall time (~48 s)—future work could stream or trim inputs. (4) Figure analysis quality depends on PNG extraction heuristics.

**Conclusion:** Sharing one vLLM VLM across LangGraph agents is practical on a 24 GB GPU; **parallel orchestration plus batched vision** yield ~2.5–3× speedups in micro-benchmarks, and ~3× on the analysis wave in production metrics—without multiplying model copies.

---

*Diagram:* `docs/architecture.md` · *Benchmarks:* `benchmarks/README.md` · *Reproduce:* `bash scripts/run_pipeline.sh --wandb` and `bash scripts/run_benchmarks.sh`
