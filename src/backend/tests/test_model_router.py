"""Unit tests for ModelRouter, smart per-model rotation/fallback, config adaptation, and cross-process state."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.post_processing.router import (
    ModelRouter,
    classify_api_error,
    resolve_model_pool,
)
from backend.parsing.post_processing.utils import (
    _UsageTracker,
    _adapt_config_for_model,
    _generate_with_retry_async,
    build_generate_config,
)


class _FakeUsage:
    def __init__(self, inp: int = 1000, out: int = 500, thk: int = 0) -> None:
        self.prompt_token_count = inp
        self.candidates_token_count = out
        self.thoughts_token_count = thk


def _set_env(updates: dict[str, str | None]) -> dict[str, str | None]:
    old: dict[str, str | None] = {}
    for k, v in updates.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return old


def test_error_classification_and_pool_resolution() -> None:
    assert classify_api_error(RuntimeError("503 UNAVAILABLE high demand")) == "transient"
    assert classify_api_error(TimeoutError()) == "transient"
    assert classify_api_error(RuntimeError("429 RESOURCE_EXHAUSTED retry in 15s")) == "rate_limit"
    assert classify_api_error(RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")) == "daily_quota"
    assert classify_api_error(RuntimeError("404 NOT_FOUND model is no longer available")) == "model_unavailable"
    assert classify_api_error(RuntimeError("401 UNAUTHENTICATED invalid api key")) == "fatal"

    old = _set_env({
        "GEMINI_MODEL_POOL": "gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-3.6-flash",
        "GEMINI_MODEL": "gemini-3.1-flash-lite",
    })
    try:
        assert resolve_model_pool(None) == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]
        assert resolve_model_pool("gemini-3.6-flash") == ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
        assert resolve_model_pool("gemini-3.6-flash", allow_fallback=False) == ["gemini-3.6-flash"]
    finally:
        _set_env(old)


def test_zero_wait_failover_and_config_adaptation() -> None:
    """When primary returns 503, router fails over in 0ms, strips temperature on 3.5+, and skips cooled model next call."""
    with tempfile.TemporaryDirectory() as td:
        router = ModelRouter(db_path=Path(td) / "router.db")
        old = _set_env({
            "GEMINI_MODEL_POOL": "gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-3.6-flash",
            "GEMINI_RPM_LIMIT": "0",
        })
        seen_calls: list[tuple[str, float | None]] = []

        class _FakeModels:
            async def generate_content(self, *, model: str, contents: Any, config: Any):
                seen_calls.append((model, getattr(config, "temperature", None)))
                if model == "gemini-3.1-flash-lite":
                    raise RuntimeError("503 UNAVAILABLE: high demand")
                return SimpleNamespace(text='{"ok": true}', usage_metadata=_FakeUsage(1000, 200))

        fake_cli = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
        tracker = _UsageTracker(default_model="gemini-3.1-flash-lite")

        try:
            cfg = build_generate_config("gemini-3.1-flash-lite", temperature=0.0, thinking="low")
            assert cfg.temperature == 0.0

            t0 = time.perf_counter()
            # Call 1: tries 3.1-flash-lite (503) -> immediately rotates to 3.5-flash-lite (temperature stripped!)
            r1 = asyncio.run(
                _generate_with_retry_async(
                    fake_cli,  # type: ignore[arg-type]
                    model="gemini-3.1-flash-lite",
                    contents=["test"],
                    config=cfg,
                    tracker=tracker,
                    router=router,
                )
            )
            # Call 2: primary is in cooldown -> goes STRAIGHT to 3.5-flash-lite without hitting primary again!
            r2 = asyncio.run(
                _generate_with_retry_async(
                    fake_cli,  # type: ignore[arg-type]
                    model="gemini-3.1-flash-lite",
                    contents=["test 2"],
                    config=cfg,
                    tracker=tracker,
                    router=router,
                )
            )
            elapsed = time.perf_counter() - t0
            assert r1.text == '{"ok": true}' and r2.text == '{"ok": true}'
            assert elapsed < 1.0, f"Expected near-0ms failover, took {elapsed:.2f}s"
            assert seen_calls == [
                ("gemini-3.1-flash-lite", 0.0),
                ("gemini-3.5-flash-lite", None),  # temperature automatically stripped for Gemini 3.5+!
                ("gemini-3.5-flash-lite", None),  # primary skipped while cooling down!
            ], f"Unexpected call sequence: {seen_calls}"
            d = tracker.to_dict()
            assert d["models_used"] == {"gemini-3.5-flash-lite": 2}
        finally:
            _set_env(old)


def test_rpm_overflow_rotates_to_secondary_without_sleeping() -> None:
    """When primary reaches its RPM cap, the next request immediately uses secondary model."""
    with tempfile.TemporaryDirectory() as td:
        router = ModelRouter(db_path=Path(td) / "router.db")
        pool = ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
        m1, w1 = router.try_acquire(pool, rpm=2)
        m2, w2 = router.try_acquire(pool, rpm=2)
        m3, w3 = router.try_acquire(pool, rpm=2)
        assert (m1, w1) == ("gemini-3.5-flash-lite", 0.0)
        assert (m2, w2) == ("gemini-3.5-flash-lite", 0.0)
        assert (m3, w3) == ("gemini-3.6-flash", 0.0), f"Expected overflow rotation to 3.6-flash, got {(m3, w3)}"


def test_all_exhausted_and_fatal_fail_fast() -> None:
    """Daily quota / 404 on all models fails immediately without sleep; 401 fatal stops on first model."""
    with tempfile.TemporaryDirectory() as td:
        router = ModelRouter(db_path=Path(td) / "router.db")
        old = _set_env({
            "GEMINI_MODEL_POOL": "gemini-3.5-flash-lite,gemini-3.6-flash",
            "GEMINI_RPM_LIMIT": "0",
        })
        calls_seen: list[str] = []

        class _AllExhausted:
            async def generate_content(self, *, model: str, contents: Any, config: Any):
                calls_seen.append(model)
                raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")

        class _FatalAuth:
            async def generate_content(self, *, model: str, contents: Any, config: Any):
                calls_seen.append(model)
                raise RuntimeError("401 UNAUTHENTICATED bad key")

        try:
            t0 = time.perf_counter()
            try:
                asyncio.run(
                    _generate_with_retry_async(
                        SimpleNamespace(aio=SimpleNamespace(models=_AllExhausted())),  # type: ignore[arg-type]
                        model="gemini-3.5-flash-lite",
                        contents=["hi"],
                        config=types.GenerateContentConfig(),
                        router=router,
                    )
                )
                raise AssertionError("Should have raised when all models exhausted")
            except RuntimeError as exc:
                assert "PerDay" in str(exc)
            assert (time.perf_counter() - t0) < 1.0
            assert calls_seen == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]

            # Fatal error must NOT rotate to second model
            router.reset()
            calls_seen.clear()
            try:
                asyncio.run(
                    _generate_with_retry_async(
                        SimpleNamespace(aio=SimpleNamespace(models=_FatalAuth())),  # type: ignore[arg-type]
                        model="gemini-3.5-flash-lite",
                        contents=["hi"],
                        config=types.GenerateContentConfig(),
                        router=router,
                    )
                )
                raise AssertionError("Should have raised on 401")
            except RuntimeError as exc:
                assert "401" in str(exc)
            assert calls_seen == ["gemini-3.5-flash-lite"], f"Fatal error should not rotate: {calls_seen}"
        finally:
            _set_env(old)


def test_cross_process_sqlite_state_sync() -> None:
    """Two ModelRouter instances sharing SQLite DB observe each other's cooldowns & exhausted states."""
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "shared_router.db"
        r1 = ModelRouter(db_path=db)
        r2 = ModelRouter(db_path=db)
        r1.record_failure("gemini-3.1-flash-lite", RuntimeError("503 UNAVAILABLE"))
        chosen, wait_s = r2.try_acquire(["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"], rpm=0)
        assert chosen == "gemini-3.5-flash-lite" and wait_s == 0.0


def test_exhausted_pool_reports_model_availability_instead_of_asserting() -> None:
    old = _set_env({"GEMINI_MODEL_POOL": "gemini-3.1-flash-lite,gemini-3.5-flash-lite"})
    router = SimpleNamespace(try_acquire=lambda *args, **kwargs: (None, -1.0))
    try:
        try:
            asyncio.run(_generate_with_retry_async(
                SimpleNamespace(), model="gemini-3.1-flash-lite", contents=[],
                config=build_generate_config("gemini-3.1-flash-lite"), router=router,
            ))
        except RuntimeError as exc:
            assert "No Gemini model" in str(exc)
        else:
            raise AssertionError("Expected an explicit availability error")
    finally:
        _set_env(old)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} router tests passed.")
