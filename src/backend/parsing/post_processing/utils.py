"""Shared Gemini & async utilities for `post_processing` (`annotate` and `enrich`)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from google import genai
from google.genai import types

_T = TypeVar("_T")

# USD per 1M tokens: (input_per_1m, output_and_thinking_per_1m)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}


class _UsageTracker:
    def __init__(self, default_model: str = "") -> None:
        self.model = default_model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0
        self.cost_usd = 0.0

    def add(self, resp: Any, model: str) -> None:
        self.calls += 1
        if model:
            self.model = model
        um = getattr(resp, "usage_metadata", None)
        if um is None:
            return
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        thk_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.thinking_tokens += thk_tok
        in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
        self.cost_usd += (in_tok * in_rate + (out_tok + thk_tok) * out_rate) / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.input_tokens + self.output_tokens + self.thinking_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


def _resolve_model(model: str | None = None) -> str:
    target = (model or os.getenv("GEMINI_MODEL", "")).strip()
    if not target:
        raise ValueError("Missing `GEMINI_MODEL` in environment or `model` argument.")
    return target


def _resolve_api_key(api_key: str | None = None) -> str:
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Missing `GEMINI_API_KEY` in environment or `api_key` argument.")
    return key


def _thinking_cfg(level: str | None) -> types.ThinkingConfig | None:
    return types.ThinkingConfig(thinking_level=level) if level else None


def _run_coro(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine safely from sync code (works in CLI, FastAPI worker threads, and Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _generate_with_retry_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
    max_retries: int = 2,
    tracker: _UsageTracker | None = None,
):
    """Call `cli.aio.models.generate_content` with exponential backoff on transient API errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await cli.aio.models.generate_content(model=model, contents=contents, config=config)
            if tracker is not None:
                tracker.add(resp, model)
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc
