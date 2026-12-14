"""Per-model health tracking, RPM pacing, circuit-breaker cooldown, and smart rotation/fallback."""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)

# Default quality-equivalent ordered pool (empirically verified against `gemini-3-flash-preview` baseline).
DEFAULT_MODEL_POOL: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
)


def normalize_model_name(model: str) -> str:
    return (model or "").strip().removeprefix("models/")


def resolve_model_pool(primary_model: str | None = None, *, allow_fallback: bool = True) -> list[str]:
    """Build an ordered, deduplicated candidate model pool.

    Precedence:
    1. Explicit `primary_model` (if provided) is always tried first.
    2. If `allow_fallback` is True, append models from `GEMINI_MODEL_POOL` (or `GEMINI_FALLBACK_MODELS`).
    3. If `primary_model` is None and `GEMINI_MODEL_POOL` is unset, use `GEMINI_MODEL` (+ any `GEMINI_FALLBACK_MODELS`).
    """
    pool: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        m = normalize_model_name(raw)
        if m and m not in seen:
            seen.add(m)
            pool.append(m)

    if primary_model:
        _add(primary_model)

    env_pool = os.getenv("GEMINI_MODEL_POOL", "").strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    env_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()

    if not primary_model:
        if env_pool:
            for part in env_pool.split(","):
                _add(part)
        elif env_model:
            _add(env_model)
            if allow_fallback and env_fallbacks:
                for part in env_fallbacks.split(","):
                    _add(part)
    elif allow_fallback:
        if env_pool:
            for part in env_pool.split(","):
                _add(part)
        if env_fallbacks:
            for part in env_fallbacks.split(","):
                _add(part)

    return pool


def classify_api_error(exc: Exception) -> str:
    """Classify a Gemini API exception into a routing action.

    Returns one of:
    - `"model_unavailable"`: 404 / deprecated / not found -> disable model for 24h & failover immediately.
    - `"daily_quota"`: 429 PerDay / RequestsPerDay -> disable model for 6h & failover immediately.
    - `"rate_limit"`: 429 RPM/TPM -> per-model cooldown (hinted delay or 18s) & failover immediately.
    - `"transient"`: 503/500/502/504/Timeout/Connection -> circuit-breaker cooldown & failover immediately.
    - `"fatal"`: 400/401/403 bad auth/request -> do not rotate or retry.
    """
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "transient"
    msg = str(exc)
    low = msg.lower()

    if "404" in msg or "not_found" in low or "no longer available" in low:
        return "model_unavailable"
    if "429" in msg and ("perday" in low or "requestsperday" in low):
        return "daily_quota"
    if "429" in msg or "resource_exhausted" in low or "toomanyrequests" in low:
        return "rate_limit"
    transient_markers = (
        "503",
        "unavailable",
        "serviceunavailable",
        "500",
        "502",
        "504",
        "deadline_exceeded",
        "timeouterror",
        "connectionerror",
        "remoteprotocolerror",
        "high demand",
    )
    if any(m in low for m in transient_markers):
        return "transient"
    return "fatal"


def extract_retry_delay(exc: Exception) -> float | None:
    m = _RETRY_DELAY_RE.search(str(exc))
    if not m:
        return None
    try:
        return max(1.0, min(90.0, float(m.group(1))))
    except ValueError:
        return None


@dataclass
class _ModelHealth:
    timestamps: deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0
    exhausted_until: float = 0.0
    consecutive_failures: int = 0
    ewma_latency_ms: float = 0.0
    success_count: int = 0
    failure_count: int = 0


class ModelRouter:
    """Thread-safe & cross-process (SQLite WAL) per-model health tracker, RPM limiter, and smart selector."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._health: dict[str, _ModelHealth] = {}
        self._db_path = self._resolve_db_path(db_path)
        self._use_sqlite = self._init_db()

    @staticmethod
    def _resolve_db_path(db_path: str | Path | None) -> Path:
        if db_path is not None:
            return Path(db_path)
        env_path = os.getenv("DOCUMIND_MODEL_ROUTER_DB", "").strip()
        if env_path:
            return Path(env_path)
        return Path(tempfile.gettempdir()) / "documind_model_router.db"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self) -> bool:
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS model_rate_events (model TEXT NOT NULL, ts REAL NOT NULL);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_model_rate_events ON model_rate_events(model, ts);"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS model_state ("
                    "model TEXT PRIMARY KEY, "
                    "cooldown_until REAL NOT NULL DEFAULT 0, "
                    "exhausted_until REAL NOT NULL DEFAULT 0, "
                    "consecutive_failures INTEGER NOT NULL DEFAULT 0"
                    ");"
                )
            return True
        except sqlite3.Error:
            return False

    def _get_health(self, model: str) -> _ModelHealth:
        m = normalize_model_name(model)
        h = self._health.get(m)
        if h is None:
            h = _ModelHealth()
            self._health[m] = h
        return h

    def _sync_state_from_db(self, conn: sqlite3.Connection, model: str, h: _ModelHealth) -> None:
        row = conn.execute(
            "SELECT cooldown_until, exhausted_until, consecutive_failures FROM model_state WHERE model = ?;",
            (model,),
        ).fetchone()
        if row:
            h.cooldown_until = max(h.cooldown_until, float(row[0] or 0.0))
            h.exhausted_until = max(h.exhausted_until, float(row[1] or 0.0))
            h.consecutive_failures = max(h.consecutive_failures, int(row[2] or 0))

    def _write_state_to_db(self, model: str, cooldown_until: float, exhausted_until: float, failures: int) -> None:
        if not self._use_sqlite:
            return
        try:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    "INSERT OR REPLACE INTO model_state(model, cooldown_until, exhausted_until, consecutive_failures) "
                    "VALUES (?, ?, ?, ?);",
                    (model, cooldown_until, exhausted_until, failures),
                )
                conn.execute("COMMIT;")
        except sqlite3.Error:
            pass

    def record_success(self, model: str, latency_ms: float) -> None:
        m = normalize_model_name(model)
        with self._lock:
            h = self._get_health(m)
            h.consecutive_failures = 0
            h.cooldown_until = 0.0
            h.success_count += 1
            if latency_ms > 0:
                h.ewma_latency_ms = latency_ms if h.ewma_latency_ms <= 0 else (0.3 * latency_ms + 0.7 * h.ewma_latency_ms)
            exhausted = h.exhausted_until
        self._write_state_to_db(m, 0.0, exhausted, 0)

    def record_failure(self, model: str, exc: Exception) -> tuple[str, float]:
        """Update per-model circuit breaker / cooldown state. Returns `(error_kind, cooldown_sec)`."""
        m = normalize_model_name(model)
        kind = classify_api_error(exc)
        now = time.time()
        cooldown_sec = 0.0

        with self._lock:
            h = self._get_health(m)
            h.failure_count += 1
            h.consecutive_failures += 1

            if kind == "model_unavailable":
                cooldown_sec = 86400.0  # 24h
                h.exhausted_until = max(h.exhausted_until, now + cooldown_sec)
            elif kind == "daily_quota":
                cooldown_sec = 21600.0  # 6h
                h.exhausted_until = max(h.exhausted_until, now + cooldown_sec)
            elif kind == "rate_limit":
                hinted = extract_retry_delay(exc)
                cooldown_sec = (hinted + 1.0) if hinted is not None else min(60.0, 15.0 * h.consecutive_failures)
                h.cooldown_until = max(h.cooldown_until, now + cooldown_sec)
            elif kind == "transient":
                # Circuit-breaker backoff: 20s -> 45s -> 120s -> 300s
                tiers = (20.0, 45.0, 120.0, 300.0)
                cooldown_sec = tiers[min(h.consecutive_failures - 1, len(tiers) - 1)]
                h.cooldown_until = max(h.cooldown_until, now + cooldown_sec)

            cd_until = h.cooldown_until
            ex_until = h.exhausted_until
            fails = h.consecutive_failures

        if kind in ("model_unavailable", "daily_quota", "rate_limit", "transient"):
            self._write_state_to_db(m, cd_until, ex_until, fails)
        return kind, cooldown_sec

    def try_acquire(
        self,
        pool: list[str],
        *,
        rpm: int = 0,
        exclude: set[str] | None = None,
    ) -> tuple[str | None, float]:
        """Try to pick and claim an RPM slot on the highest-priority ready model in `pool`.

        Returns:
        - `(model_name, 0.0)` when a model is immediately ready and its RPM slot is claimed.
        - `(None, wait_sec)` when all non-exhausted models are cooling/at-RPM (`wait_sec > 0`).
        - `(None, -1.0)` when every model in `pool` is exhausted/excluded.
        """
        excl = {normalize_model_name(x) for x in (exclude or ())}
        now = time.time()
        min_wait: float | None = None

        with self._lock:
            conn: sqlite3.Connection | None = None
            if self._use_sqlite:
                try:
                    conn = self._connect()
                    conn.execute("BEGIN IMMEDIATE;")
                except sqlite3.Error:
                    conn = None

            try:
                for raw_m in pool:
                    m = normalize_model_name(raw_m)
                    if not m or m in excl:
                        continue
                    h = self._get_health(m)
                    if conn is not None:
                        self._sync_state_from_db(conn, m, h)

                    if now < h.exhausted_until:
                        continue

                    if now < h.cooldown_until:
                        w = h.cooldown_until - now
                        if min_wait is None or w < min_wait:
                            min_wait = w
                        continue

                    # Check per-model RPM slot
                    if rpm > 0:
                        cutoff = now - 60.0
                        if conn is not None:
                            conn.execute("DELETE FROM model_rate_events WHERE model = ? AND ts <= ?;", (m, cutoff))
                            cnt_row = conn.execute(
                                "SELECT COUNT(*), MIN(ts) FROM model_rate_events WHERE model = ?;",
                                (m,),
                            ).fetchone()
                            cnt = int(cnt_row[0] or 0)
                            oldest = cnt_row[1]
                            if cnt >= rpm and oldest is not None:
                                w = (float(oldest) + 60.0) - now + 0.2
                                if min_wait is None or w < min_wait:
                                    min_wait = w
                                continue
                            conn.execute("INSERT INTO model_rate_events(model, ts) VALUES (?, ?);", (m, now))
                        else:
                            while h.timestamps and h.timestamps[0] <= cutoff:
                                h.timestamps.popleft()
                            if len(h.timestamps) >= rpm:
                                w = (h.timestamps[0] + 60.0) - now + 0.2
                                if min_wait is None or w < min_wait:
                                    min_wait = w
                                continue
                            h.timestamps.append(now)

                    if conn is not None:
                        conn.execute("COMMIT;")
                    return m, 0.0

                if conn is not None:
                    conn.execute("COMMIT;")
            except sqlite3.Error:
                if conn is not None:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
            finally:
                if conn is not None:
                    conn.close()

        if min_wait is None:
            return None, -1.0
        return None, max(0.1, min_wait)

    def snapshot(self, pool: list[str] | None = None) -> dict[str, dict[str, Any]]:
        """Return a diagnostic snapshot of per-model health/latency stats."""
        now = time.time()
        with self._lock:
            keys = [normalize_model_name(m) for m in pool] if pool else list(self._health.keys())
            out: dict[str, dict[str, Any]] = {}
            for m in keys:
                h = self._health.get(m)
                if h is None:
                    continue
                out[m] = {
                    "success": h.success_count,
                    "failures": h.failure_count,
                    "consecutive_failures": h.consecutive_failures,
                    "ewma_latency_ms": round(h.ewma_latency_ms, 1),
                    "cooldown_remaining_s": round(max(0.0, h.cooldown_until - now), 1),
                    "exhausted": now < h.exhausted_until,
                }
            return out

    def reset(self) -> None:
        """Clear in-memory & SQLite state (intended for unit tests)."""
        with self._lock:
            self._health.clear()
        if self._use_sqlite:
            try:
                with closing(self._connect()) as conn:
                    conn.execute("DELETE FROM model_rate_events;")
                    conn.execute("DELETE FROM model_state;")
            except sqlite3.Error:
                pass


_GLOBAL_MODEL_ROUTER = ModelRouter()

