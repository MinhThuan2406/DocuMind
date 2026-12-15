"""Shared Gemini, rate-limiting, capability/pricing, and async utilities for `post_processing`."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import sqlite3
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import types

from backend.parsing.post_processing.router import (
    _GLOBAL_MODEL_ROUTER,
    ModelRouter,
    classify_api_error,
    extract_retry_delay,
    normalize_model_name,
    resolve_model_pool,
)

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")

# USD per 1M tokens: (input_per_1m, output_and_thinking_per_1m)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}

# Gemini 3.5+ models removed support for temperature/top_p/top_k (passing them raises HTTP 400).
_NO_TEMPERATURE_MODEL_RE = re.compile(r"^gemini-(?:3\.[5-9]|3\.\d{2,}|[4-9])", re.IGNORECASE)

_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _normalize_model_name(model: str) -> str:
    return (model or "").strip().removeprefix("models/")


def model_supports_temperature(model: str) -> bool:
    """Return False for Gemini 3.5+ models that reject `temperature`."""
    norm = _normalize_model_name(model)
    return not bool(_NO_TEMPERATURE_MODEL_RE.match(norm))


def get_model_pricing(model: str) -> tuple[float, float]:
    """Return `(input_per_1m, output_and_thinking_per_1m)` USD pricing for `model`."""
    return _MODEL_PRICING_PER_1M.get(_normalize_model_name(model), (0.0, 0.0))


def build_generate_config(
    model: str,
    *,
    temperature: float | None = 0.0,
    thinking: str | None = None,
    response_mime_type: str | None = None,
    response_schema: Any = None,
    max_output_tokens: int | None = None,
) -> types.GenerateContentConfig:
    """Build `GenerateContentConfig`, automatically omitting `temperature` on models that reject it."""
    kwargs: dict[str, Any] = {}
    if response_mime_type is not None:
        kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
    if temperature is not None and model_supports_temperature(model):
        kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    tcfg = _thinking_cfg(thinking)
    if tcfg is not None:
        kwargs["thinking_config"] = tcfg
    return types.GenerateContentConfig(**kwargs)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _adapt_config_for_model(config: types.GenerateContentConfig, model: str) -> types.GenerateContentConfig:
    """Strip unsupported parameters (e.g. `temperature` on Gemini 3.5+) when rotating to another model."""
    if not model_supports_temperature(model) and getattr(config, "temperature", None) is not None:
        return config.model_copy(update={"temperature": None})
    return config


class _UsageTracker:
    def __init__(self, default_model: str = "") -> None:
        self.model = default_model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0
        self.cost_usd = 0.0
        self.models_used: dict[str, int] = {}

    def add(self, resp: Any, model: str) -> None:
        self.calls += 1
        norm_m = normalize_model_name(model)
        if norm_m:
            self.model = norm_m
            self.models_used[norm_m] = self.models_used.get(norm_m, 0) + 1
        um = getattr(resp, "usage_metadata", None)
        if um is None:
            return
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        thk_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.thinking_tokens += thk_tok
        in_rate, out_rate = get_model_pricing(model)
        self.cost_usd += (in_tok * in_rate + (out_tok + thk_tok) * out_rate) / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.input_tokens + self.output_tokens + self.thinking_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }
        if self.models_used:
            out["models_used"] = dict(self.models_used)
        return out


def _resolve_model(model: str | None = None) -> str:
    if model and model.strip():
        return normalize_model_name(model)
    pool = resolve_model_pool(None)
    if pool:
        return pool[0]
    raise ValueError("Missing `GEMINI_MODEL` or `GEMINI_MODEL_POOL` in environment or `model` argument.")


def _resolve_api_key(api_key: str | None = None) -> str:
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Missing `GEMINI_API_KEY` in environment or `api_key` argument.")
    return key


def _create_gemini_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini client pinned to `v1beta` so both GA and preview models resolve."""
    return genai.Client(api_key=_resolve_api_key(api_key), http_options={"api_version": "v1beta"})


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


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg and ("PerDay" in msg or "RequestsPerDay" in msg)


def _is_retryable_api_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    msg = str(exc)
    if _is_daily_quota_error(exc):
        return False
    retryable_markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "TooManyRequests",
        "503",
        "UNAVAILABLE",
        "ServiceUnavailable",
        "500",
        "502",
        "504",
        "DEADLINE_EXCEEDED",
        "TimeoutError",
        "ConnectionError",
        "RemoteProtocolError",
    )
    return any(m in msg for m in retryable_markers)


def _extract_retry_delay(exc: Exception) -> float | None:
    m = _RETRY_DELAY_RE.search(str(exc))
    if not m:
        return None
    try:
        return max(1.0, min(90.0, float(m.group(1))))
    except ValueError:
        return None


class _GlobalRateLimiter:
    """Cross-process (SQLite WAL) + thread-safe Gemini RPM limiter & shared 429 cooldown."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()
        self._cooldown_until: float = 0.0
        self._db_path = self._resolve_db_path(db_path)
        self._use_sqlite = self._init_db()

    @staticmethod
    def _resolve_db_path(db_path: str | Path | None) -> Path:
        if db_path is not None:
            return Path(db_path)
        env_path = os.getenv("DOCUMIND_RATE_LIMIT_DB", "").strip()
        if env_path:
            return Path(env_path)
        return Path(tempfile.gettempdir()) / "documind_rate_limit.db"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self) -> bool:
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS rate_events (ts REAL NOT NULL);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_rate_events_ts ON rate_events(ts);")
                conn.execute("CREATE TABLE IF NOT EXISTS rate_state (key TEXT PRIMARY KEY, val REAL NOT NULL);")
            return True
        except sqlite3.Error:
            return False

    def notify_cooldown(self, delay_sec: float) -> None:
        if delay_sec <= 0:
            return
        target = time.time() + delay_sec
        with self._lock:
            if target > self._cooldown_until:
                self._cooldown_until = target
            if self._use_sqlite:
                try:
                    with closing(self._connect()) as conn:
                        conn.execute("BEGIN IMMEDIATE;")
                        row = conn.execute("SELECT val FROM rate_state WHERE key = 'cooldown_until';").fetchone()
                        cur = float(row[0]) if row else 0.0
                        if target > cur:
                            conn.execute(
                                "INSERT OR REPLACE INTO rate_state(key, val) VALUES ('cooldown_until', ?);",
                                (target,),
                            )
                        conn.execute("COMMIT;")
                except sqlite3.Error:
                    pass

    def _try_acquire_slot(self, rpm: int) -> float:
        """Attempt to claim one RPM slot. Returns 0.0 on success, or seconds to wait."""
        now = time.time()
        with self._lock:
            if self._use_sqlite:
                try:
                    with closing(self._connect()) as conn:
                        conn.execute("BEGIN IMMEDIATE;")
                        row = conn.execute("SELECT val FROM rate_state WHERE key = 'cooldown_until';").fetchone()
                        cooldown = max(self._cooldown_until, float(row[0]) if row else 0.0)
                        if now < cooldown:
                            conn.execute("COMMIT;")
                            return cooldown - now
                        if rpm > 0:
                            cutoff = now - 60.0
                            conn.execute("DELETE FROM rate_events WHERE ts <= ?;", (cutoff,))
                            cnt_row = conn.execute("SELECT COUNT(*), MIN(ts) FROM rate_events;").fetchone()
                            cnt = int(cnt_row[0] or 0)
                            oldest = cnt_row[1]
                            if cnt >= rpm and oldest is not None:
                                conn.execute("COMMIT;")
                                return (float(oldest) + 60.0) - now + 0.25
                            conn.execute("INSERT INTO rate_events(ts) VALUES (?);", (now,))
                        conn.execute("COMMIT;")
                        return 0.0
                except sqlite3.Error:
                    # Fall back to in-memory pacing if SQLite is transiently unavailable
                    pass

            if now < self._cooldown_until:
                return self._cooldown_until - now
            if rpm > 0:
                cutoff = now - 60.0
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) >= rpm:
                    return (self._timestamps[0] + 60.0) - now + 0.25
                self._timestamps.append(now)
            return 0.0

    async def acquire(self) -> None:
        rpm = _env_int("GEMINI_RPM_LIMIT", 5, minimum=0)
        while True:
            wait = self._try_acquire_slot(rpm)
            if wait <= 0.0:
                return
            await asyncio.sleep(max(0.1, wait))


_GLOBAL_RATE_LIMITER = _GlobalRateLimiter()


async def _generate_with_retry_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
    max_retries: int | None = None,
    timeout_sec: float | None = None,
    tracker: _UsageTracker | None = None,
    on_retry: Callable[[int, int, Exception, float], None] | None = None,
    router: ModelRouter | None = None,
    allow_fallback: bool = True,
    exclude_models: set[str] | None = None,
):
    """Call `cli.aio.models.generate_content` with smart per-model rotation, circuit-breaker fallback, and timeout.

    When multiple models are configured in `GEMINI_MODEL_POOL` (or `GEMINI_FALLBACK_MODELS`),
    errors (`429`, `503`, `404`, `TimeoutError`) immediately cool down only the failing model
    and rotate to the next healthy model with 0ms wasted sleep.
    """
    retries = _env_int("ENRICH_MAX_RETRIES", 5, minimum=0) if max_retries is None else max(0, max_retries)
    eff_timeout = (
        _env_float("GEMINI_CALL_TIMEOUT_SEC", 60.0, minimum=5.0)
        if timeout_sec is None
        else max(1.0, float(timeout_sec))
    )
    rpm = _env_int("GEMINI_RPM_LIMIT", 5, minimum=0)
    pool = resolve_model_pool(model, allow_fallback=allow_fallback)
    if not pool:
        pool = [normalize_model_name(model)]
    active_router = router or _GLOBAL_MODEL_ROUTER

    # Multi-model smart rotation & fallback path
    if len(pool) > 1:
        max_attempts = max(retries + 1, len(pool) + 1)
        last_exc: Exception | None = None
        tried_in_round: set[str] = set(normalize_model_name(x) for x in (exclude_models or ()))

        for attempt in range(max_attempts):
            # Pick highest-priority ready model (skipping models that already failed in this round)
            chosen, wait_s = active_router.try_acquire(pool, rpm=rpm, exclude=tried_in_round)
            if chosen is None and tried_in_round:
                # Reset per-round exclusions if all remaining models were tried and retry non-exhausted pool
                tried_in_round.clear()
                chosen, wait_s = active_router.try_acquire(pool, rpm=rpm)
            if chosen is None:
                if wait_s < 0:
                    # Every model in pool is exhausted
                    break
                sleep_s = min(wait_s, 65.0)
                if on_retry is not None and last_exc is not None:
                    try:
                        on_retry(attempt + 1, max_attempts, last_exc, sleep_s)
                    except Exception:
                        pass
                await asyncio.sleep(sleep_s)
                chosen, wait_s = active_router.try_acquire(pool, rpm=rpm)
                if chosen is None and attempt == max_attempts - 1 and 0 < wait_s <= 15.0:
                    _LOGGER.info("Waiting %.1fs for a Gemini model to leave cooldown before the final call", wait_s)
                    await asyncio.sleep(wait_s)
                    chosen, wait_s = active_router.try_acquire(pool, rpm=rpm)
                if chosen is None:
                    if wait_s < 0:
                        break
                    continue

            eff_cfg = _adapt_config_for_model(config, chosen)
            t0 = time.perf_counter()
            try:
                coro = cli.aio.models.generate_content(model=chosen, contents=contents, config=eff_cfg)
                resp = await asyncio.wait_for(coro, timeout=eff_timeout)
                active_router.record_success(chosen, (time.perf_counter() - t0) * 1000.0)
                if tracker is not None:
                    tracker.add(resp, chosen)
                return resp
            except Exception as exc:
                last_exc = exc
                tried_in_round.add(chosen)
                err_kind, cd_sec = active_router.record_failure(chosen, exc)
                if err_kind == "fatal" or attempt >= max_attempts - 1:
                    break
                _LOGGER.warning(
                    "Model %s failed (%s, cooldown %.0fs) — rotating immediately (attempt %d/%d)",
                    chosen,
                    err_kind,
                    cd_sec,
                    attempt + 1,
                    max_attempts,
                )
                if on_retry is not None:
                    try:
                        on_retry(attempt + 1, max_attempts, exc, 0.0)
                    except Exception:
                        pass

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini model became available within the retry budget")

    # Single-model path (preserves exact legacy pacing, retry, and backoff behavior)
    single_model = pool[0]
    eff_cfg = _adapt_config_for_model(config, single_model)
    last_exc = None
    for attempt in range(retries + 1):
        await _GLOBAL_RATE_LIMITER.acquire()
        try:
            coro = cli.aio.models.generate_content(model=single_model, contents=contents, config=eff_cfg)
            resp = await asyncio.wait_for(coro, timeout=eff_timeout)
            if tracker is not None:
                tracker.add(resp, single_model)
            return resp
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_api_error(exc) or attempt >= retries:
                break
            hinted = extract_retry_delay(exc)
            if hinted is not None:
                delay = hinted + random.uniform(0.5, 1.5)
                _GLOBAL_RATE_LIMITER.notify_cooldown(delay)
            elif "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                delay = min(65.0, 12.0 * (attempt + 1)) + random.uniform(0.5, 2.0)
                _GLOBAL_RATE_LIMITER.notify_cooldown(delay)
            else:
                delay = min(30.0, 2.0 * (2**attempt)) + random.uniform(0.2, 1.0)
            _LOGGER.warning(
                "Gemini call retry %d/%d (%s: %s) — sleeping %.1fs",
                attempt + 1,
                retries,
                type(exc).__name__,
                str(exc)[:160],
                delay,
            )
            if on_retry is not None:
                try:
                    on_retry(attempt + 1, retries, exc, delay)
                except Exception:
                    pass
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
