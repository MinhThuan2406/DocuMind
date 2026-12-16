"""Shared OpenRouter LLM & async utilities for `post_processing` (`annotate` and `enrich`)."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from PIL import Image
from pydantic import BaseModel

_T = TypeVar("_T")

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_OPENROUTER_MODEL = "anthropic/claude-haiku-5.5"
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)

# Fallback USD per 1M tokens when OpenRouter does not return `usage.cost`: (input, output)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "anthropic/claude-haiku-latest": (0.10, 0.50),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
}


@dataclass
class LLMConfig:
    response_mime_type: str | None = None
    response_schema: type[BaseModel] | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None


@dataclass
class _UsageMetadata:
    prompt_token_count: int = 0
    candidates_token_count: int = 0
    thoughts_token_count: int = 0
    cost_usd: float | None = None


@dataclass
class _LLMResponse:
    text: str
    usage_metadata: _UsageMetadata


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
        reported_cost = getattr(um, "cost_usd", None)
        if isinstance(reported_cost, (int, float)) and reported_cost > 0:
            self.cost_usd += float(reported_cost)
        else:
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
    if model and model.strip():
        return model.strip()
    return os.getenv("OPENROUTER_MODEL", "").strip() or _DEFAULT_OPENROUTER_MODEL


def _configured_api_key(api_key: str | None = None) -> str:
    return (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()


def _resolve_api_key(api_key: str | None = None) -> str:
    key = _configured_api_key(api_key)
    if not key:
        raise ValueError("Missing `OPENROUTER_API_KEY` in environment or `api_key` argument.")
    return key


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    rgb = img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img
    rgb.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _strip_json_fences(text: str) -> str:
    m = _JSON_FENCE_RE.match(text or "")
    return m.group(1).strip() if m else (text or "").strip()


def _normalize_strict_schema(node: Any) -> Any:
    """Ensure every object in a Pydantic JSON Schema satisfies Anthropic/OpenAI `strict: true`."""
    if isinstance(node, list):
        return [_normalize_strict_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "default":
            continue
        out[k] = _normalize_strict_schema(v)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())
        out["additionalProperties"] = False
    return out


class _OpenRouterModels:
    def __init__(self, api_key: str, base_url: str, timeout: float = 180.0) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def _build_payload(
        self,
        *,
        model: str,
        contents: list[Any],
        config: LLMConfig | None,
    ) -> tuple[dict[str, Any], bool]:
        content_parts: list[dict[str, Any]] = []
        for item in contents:
            if isinstance(item, Image.Image):
                content_parts.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(item)}})
            elif item is not None:
                txt = str(item)
                if txt:
                    content_parts.append({"type": "text", "text": txt})

        want_json = False
        schema_cls = config.response_schema if config is not None else None
        resp_mime = config.response_mime_type if config is not None else None
        if schema_cls is not None and isinstance(schema_cls, type) and issubclass(schema_cls, BaseModel):
            want_json = True
        elif resp_mime == "application/json":
            want_json = True

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content_parts}],
        }
        if config is not None:
            if config.temperature is not None:
                payload["temperature"] = float(config.temperature)
            if config.max_output_tokens is not None:
                payload["max_tokens"] = int(config.max_output_tokens)
            if config.reasoning_effort:
                effort = str(config.reasoning_effort).strip().lower()
                if effort in ("low", "medium", "high"):
                    payload["reasoning"] = {"effort": effort}

        if want_json and schema_cls is not None and isinstance(schema_cls, type) and issubclass(schema_cls, BaseModel):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "strict": True,
                    "schema": _normalize_strict_schema(schema_cls.model_json_schema()),
                },
            }
        elif want_json:
            payload["response_format"] = {"type": "json_object"}

        return payload, want_json

    async def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: LLMConfig | None = None,
    ) -> _LLMResponse:
        payload, want_json = self._build_payload(model=model, contents=contents, config=config)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:5173"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "DocuMind"),
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:400]}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content") or ""
        if isinstance(raw_content, list):
            text = "".join(str(part.get("text") or "") for part in raw_content if isinstance(part, dict))
        else:
            text = str(raw_content)
        if want_json:
            text = _strip_json_fences(text)

        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        thk_tok = int(comp_details.get("reasoning_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        out_tok = max(0, comp_tok - thk_tok)
        um = _UsageMetadata(
            prompt_token_count=int(usage.get("prompt_tokens") or 0),
            candidates_token_count=out_tok,
            thoughts_token_count=thk_tok,
            cost_usd=usage.get("cost"),
        )
        return _LLMResponse(text=text, usage_metadata=um)


class _OpenRouterAio:
    def __init__(self, models: _OpenRouterModels) -> None:
        self.models = models

    async def aclose(self) -> None:
        return None


class OpenRouterClient:
    """Async OpenRouter client exposing `cli.aio.models.generate_content(...)`."""

    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        url = (base_url or os.getenv("OPENROUTER_BASE_URL") or _OPENROUTER_BASE_URL).strip()
        self.aio = _OpenRouterAio(_OpenRouterModels(api_key=api_key, base_url=url))

    def close(self) -> None:
        return None


def _create_llm_client(api_key: str | None = None) -> OpenRouterClient:
    """Create the OpenRouter async LLM client."""
    return OpenRouterClient(api_key=_resolve_api_key(api_key))


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.getenv(name, "").strip()
    try:
        val = int(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def _env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name, "").strip()
    try:
        val = float(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def _run_coro(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine safely from sync code (works in CLI, FastAPI worker threads, and Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _generate_with_retry_async(
    cli: OpenRouterClient,
    *,
    model: str,
    contents: list[Any],
    config: LLMConfig,
    max_retries: int = 2,
    timeout_sec: float | None = None,
    tracker: _UsageTracker | None = None,
    on_retry: Callable[[int, int, Exception, float], None] | None = None,
) -> _LLMResponse:
    """Call `cli.aio.models.generate_content` with exponential backoff on transient API errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            coro = cli.aio.models.generate_content(model=model, contents=contents, config=config)
            resp = await (asyncio.wait_for(coro, timeout=timeout_sec) if timeout_sec else coro)
            if tracker is not None:
                tracker.add(resp, model)
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = 1.5 * (2**attempt)
                if on_retry is not None:
                    on_retry(attempt + 1, max_retries, exc, delay)
                await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
