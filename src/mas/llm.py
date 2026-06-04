"""Shared OpenAI-compatible client for the vLLM server."""

from __future__ import annotations

from openai import OpenAI

from mas.config import Settings, get_settings
from mas.ingest import PaperDoc

def get_client(settings: Settings | None = None) -> OpenAI:
    cfg = settings or get_settings()
    return OpenAI(base_url=cfg.vllm_base_url, api_key=cfg.api_key)


def trim_paper_text(text: str, max_chars: int) -> str:
    """Fit paper text into context; keep head + tail if truncation is needed."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head - 80
    return (
        text[:head]
        + "\n\n[... middle of paper omitted for context limit ...]\n\n"
        + text[-tail:]
    )


def format_paper_block(paper: PaperDoc, settings: Settings | None = None) -> str:
    """Standard paper block reused across agents (helps prefix caching)."""
    cfg = settings or get_settings()
    body = trim_paper_text(paper.full_text, cfg.max_paper_chars)
    return (
        f"Title: {paper.title}\n"
        f"Pages: {paper.n_pages}\n\n"
        "=== PAPER START ===\n"
        f"{body}\n"
        "=== PAPER END ==="
    )


def chat_complete(
    system: str,
    user: str,
    *,
    settings: Settings | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Single non-streaming chat completion against the shared server."""
    cfg = settings or get_settings()
    client = get_client(cfg)
    response = client.chat.completions.create(
        model=cfg.model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature if temperature is not None else cfg.default_temperature,
        max_tokens=max_tokens if max_tokens is not None else cfg.default_max_tokens,
    )
    content = response.choices[0].message.content
    return (content or "").strip()
