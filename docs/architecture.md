# System Architecture — Multi-Agent Research Paper Assistant

## Diagram

```mermaid
flowchart TB
    subgraph client ["Login node (CPU) — Client pipeline"]
        PDF["PDF input"]
        ING["PDF ingestion\n(PyMuPDF)"]
        DOC["PaperDoc\n(text + figure PNGs)"]
        LG["LangGraph orchestration\nStateGraph + Send/join"]
        STATE[("AgentState\nblackboard")]
        REP["Report assembly\nreport.md / report.json"]

        PDF --> ING --> DOC
        DOC --> LG
        LG <--> STATE
        LG --> REP
    end

    subgraph agents ["Specialist agents (LangGraph nodes)"]
        P["Planner"]
        S["Summarizer"]
        M["Methodology"]
        C["Critic"]
        F["Figure (VLM)"]
        R["Final Reviewer"]
    end

    subgraph comm ["Communication"]
        HTTP["OpenAI-compatible HTTP\nPOST /v1/chat/completions"]
        LLM["llm.py client\nchat_complete / chat_complete_vision"]
    end

    subgraph server ["GPU node — Shared inference engine"]
        SLURM["SLURM sbatch\nserve_vllm.sh"]
        VLLM["vLLM 0.22\nQwen2.5-VL-7B-Instruct"]
        GPU["Single RTX 4090\nprefix caching ON"]
        SLURM --> VLLM --> GPU
    end

    LG --> P
    P -->|"Send() parallel fan-out"| S
    P --> M
    P --> C
    P --> F
    S --> JOIN["join_analyses\nbarrier"]
    M --> JOIN
    C --> JOIN
    F --> JOIN
    JOIN --> R
    R --> REP

    P & S & M & C --> LLM
    F --> LLM
    R --> LLM
    LLM --> HTTP
    HTTP --> VLLM

    VLLM -->|"completions + token usage"| HTTP
    HTTP --> LLM
    LLM -->|"update state fields"| STATE
```

## Legend

| Component | Role |
|-----------|------|
| **Inference engine** | One `vllm serve` process on a SLURM GPU node (`scripts/serve_vllm.sh`). Serves **Qwen2.5-VL-7B-Instruct** with `--enable-prefix-caching`, continuous batching, and multimodal support (≤4 images/prompt). |
| **Agent orchestration** | **LangGraph** `StateGraph`: Planner → parallel analysis (`Send`) → `join_analyses` → Final Reviewer. Six agent roles; five call the model, Final merges outputs. |
| **Communication flow** | Agents do **not** call each other directly. Each node reads/writes shared **`AgentState`**. Model access is **stateless HTTP** via `llm.py` (OpenAI Python SDK → `VLLM_BASE_URL`). |
| **Model sharing** | **One model, one server, one GPU** for all text and vision agents. Parallel agents issue concurrent HTTP requests; vLLM schedules/batches them on the same engine. |

## Request flow (single agent)

```mermaid
sequenceDiagram
    participant LG as LangGraph
    participant A as Agent node
    participant L as llm.py
    participant V as vLLM server

    LG->>A: invoke(state)
    A->>A: build system + user prompt
    A->>L: chat_complete / chat_complete_vision
    L->>V: HTTP POST /v1/chat/completions
    V-->>L: completion JSON
    L-->>A: text
    A-->>LG: {field: text} merges into state
```

## Deployment topology

```mermaid
flowchart LR
    LEYLAK["leylak\nlogin node"] -->|"HTTP :8000"| GPU3["gpu3 / gpu4\nRTX 4090"]
    LEYLAK -->|"sbatch"| GPU3
```

- **Process A (GPU):** long-running vLLM server job.
- **Process B (login):** `python -m mas.run` — ingest + LangGraph + report; no local GPU.
