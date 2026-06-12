# System Architecture — Multi-Agent Research Paper Assistant

## LangGraph agent workflow

Basic `StateGraph` compiled in `graph.py`. All nodes read/write shared **`AgentState`**; each agent node calls the shared vLLM server via `llm.py`.

```mermaid
flowchart TB
    START([START]) --> P[Planner]

    P -->|"Send()"| S[Summarizer]
    P -->|"Send()"| M[Methodology]
    P -->|"Send()"| C[Critic]
    P -->|"Send()"| F[Figure VLM]

    S --> J[join_analyses]
    M --> J
    C --> J
    F --> J

    J --> R[Final Reviewer]
    R --> END_NODE([END])

    STATE[("AgentState blackboard")]
    STATE -.->|paper, plan| P
    STATE -.->|paper, plan| S
    STATE -.->|paper| M
    STATE -.->|paper| C
    STATE -.->|paper + figure PNGs| F
    STATE -.->|summary, methodology,\ncritique, figure_analysis| R

    P -.->|plan| STATE
    S -.->|summary| STATE
    M -.->|methodology| STATE
    C -.->|critique| STATE
    F -.->|figure_analysis| STATE
    R -.->|final_report| STATE
```

| Node | Reads from state | Writes to state | Model call |
|------|------------------|-----------------|------------|
| **Planner** | `paper` | `plan` | Text |
| **Summarizer** | `paper`, `plan` | `summary` | Text |
| **Methodology** | `paper` | `methodology` | Text |
| **Critic** | `paper` | `critique` | Text |
| **Figure** | `paper`, figure paths | `figure_analysis` | Vision (≤4 images) |
| **join_analyses** | — | — | Barrier (waits for all four) |
| **Final Reviewer** | all analyses | `final_report` | Text |

**Execution order:** Planner runs first → four analysis agents run **in parallel** (`Send`) → `join_analyses` blocks until all finish → Final Reviewer runs once.

---

## System architecture

```mermaid
flowchart TB
    subgraph client ["Login node (CPU)"]
        PDF[PDF] --> ING[ingest.py]
        ING --> DOC[PaperDoc]
        DOC --> LG[LangGraph\ngraph.py]
        LG --> REP[report.py]
    end

    subgraph graph ["LangGraph agents"]
        direction TB
        P2[Planner] --> PAR[Parallel: S / M / C / Figure]
        PAR --> J2[join]
        J2 --> FR[Final Reviewer]
    end

    subgraph infer ["GPU node — shared inference"]
        VLLM[vLLM :8000\nQwen2.5-VL-7B\nprefix caching]
    end

    LG --> graph
    P2 & PAR & FR --> HTTP[llm.py\nOpenAI HTTP client]
    HTTP <--> VLLM
```

---

## Communication and model sharing

```mermaid
sequenceDiagram
    participant LG as LangGraph
    participant A as Agent node
    participant L as llm.py
    participant V as vLLM server

    LG->>A: invoke(AgentState)
    A->>A: build prompts from state
    A->>L: chat_complete / chat_complete_vision
    L->>V: POST /v1/chat/completions
    V-->>L: completion + token usage
    L-->>A: text
    A-->>LG: merge {field: value} into state
```

| Concern | How it works |
|---------|----------------|
| **Agent orchestration** | LangGraph `StateGraph` + `Send()` fan-out + `join_analyses` barrier |
| **Inter-agent communication** | Shared `AgentState` blackboard — no direct agent-to-agent messages |
| **Inference engine** | One `vllm serve` job (`scripts/serve_vllm.sh`) on one RTX 4090 |
| **Model sharing** | All agents use the same `VLLM_BASE_URL` and model name; parallel requests are batched by vLLM on one GPU |

---

## Deployment

```mermaid
flowchart LR
    LOGIN[Login node\nmas.run] -->|HTTP :8000| GPU[GPU node\ngpu3 / gpu4]
    LOGIN -->|sbatch| GPU
```

- **Process A (GPU):** long-running vLLM server (`sbatch scripts/serve_vllm.sh`).
- **Process B (login):** `python -m mas.run` — ingest, LangGraph, report; no local GPU.
