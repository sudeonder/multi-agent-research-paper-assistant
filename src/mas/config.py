"""Runtime configuration (env vars + defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Connection settings for the shared vLLM server."""

    vllm_base_url: str = "http://gpu4:8000/v1"
    model_name: str = "qwen2.5-vl"
    api_key: str = "EMPTY"
    # Rough char budget for paper text in prompts (~4 chars/token; leave room for
    # system + task + model output within server max_model_len).
    max_paper_chars: int = 28_000
    default_temperature: float = 0.3
    default_max_tokens: int = 2048
    # Vision (Figure agent) — must match vLLM --limit-mm-per-prompt image=N
    max_figures_per_request: int = 4
    max_image_side_px: int = 1024


def get_settings() -> Settings:
    return Settings(
        vllm_base_url=os.getenv("VLLM_BASE_URL", Settings.vllm_base_url),
        model_name=os.getenv("VLLM_MODEL", Settings.model_name),
        api_key=os.getenv("VLLM_API_KEY", Settings.api_key),
        max_paper_chars=int(os.getenv("MAX_PAPER_CHARS", str(Settings.max_paper_chars))),
        default_temperature=float(
            os.getenv("LLM_TEMPERATURE", str(Settings.default_temperature))
        ),
        default_max_tokens=int(
            os.getenv("LLM_MAX_TOKENS", str(Settings.default_max_tokens))
        ),
        max_figures_per_request=int(
            os.getenv("MAX_FIGURES_PER_REQUEST", str(Settings.max_figures_per_request))
        ),
        max_image_side_px=int(
            os.getenv("MAX_IMAGE_SIDE_PX", str(Settings.max_image_side_px))
        ),
    )
