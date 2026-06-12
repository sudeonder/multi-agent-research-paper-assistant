"""Shared OpenAI-compatible client for the vLLM server."""

from __future__ import annotations

import base64
import time
from io import BytesIO
from pathlib import Path

from openai import OpenAI
from PIL import Image

from mas.config import Settings, get_settings
from mas.ingest import PaperDoc
from mas.telemetry import LLMMetrics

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


def _fill_usage(metrics: LLMMetrics | None, response: object, latency_sec: float) -> None:
    if metrics is None:
        return
    metrics.latency_sec = latency_sec
    usage = getattr(response, "usage", None)
    if usage is not None:
        metrics.prompt_tokens = getattr(usage, "prompt_tokens", None)
        metrics.completion_tokens = getattr(usage, "completion_tokens", None)
        metrics.total_tokens = getattr(usage, "total_tokens", None)


def chat_complete(
    system: str,
    user: str,
    *,
    settings: Settings | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    llm_metrics: LLMMetrics | None = None,
) -> str:
    """Single non-streaming chat completion against the shared server."""
    cfg = settings or get_settings()
    client = get_client(cfg)
    if llm_metrics is not None:
        llm_metrics.prompt_chars = len(system) + len(user)
        llm_metrics.n_images = 0
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=cfg.model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature if temperature is not None else cfg.default_temperature,
        max_tokens=max_tokens if max_tokens is not None else cfg.default_max_tokens,
    )
    _fill_usage(llm_metrics, response, time.perf_counter() - t0)
    content = response.choices[0].message.content
    return (content or "").strip()


def _image_to_data_url(path: str | Path, max_side: int) -> str:
    """Load PNG/JPEG, optionally resize, return data URL for the VLM API."""
    path = Path(path)
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def chat_complete_vision(
    system: str,
    user_text: str,
    image_paths: list[str | Path],
    *,
    settings: Settings | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    llm_metrics: LLMMetrics | None = None,
) -> str:
    """Multimodal chat: one user message with text + all images (same vLLM server)."""
    if not image_paths:
        raise ValueError("chat_complete_vision requires at least one image path")

    cfg = settings or get_settings()
    content: list[dict] = [{"type": "text", "text": user_text}]
    for p in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_to_data_url(p, cfg.max_image_side_px)},
            }
        )

    if llm_metrics is not None:
        llm_metrics.prompt_chars = len(system) + len(user_text)
        llm_metrics.n_images = len(image_paths)

    client = get_client(cfg)
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=cfg.model_name,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        temperature=temperature if temperature is not None else cfg.default_temperature,
        max_tokens=max_tokens if max_tokens is not None else cfg.default_max_tokens,
    )
    _fill_usage(llm_metrics, response, time.perf_counter() - t0)
    return (response.choices[0].message.content or "").strip()
