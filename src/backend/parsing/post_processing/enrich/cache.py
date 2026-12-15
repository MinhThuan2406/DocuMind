"""Content-addressed SHA256 cache for validated `post/enrich` results."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

# Bump when enrichment prompts or output schema semantics change.
CACHE_SCHEMA_VERSION = "v4-1pass"


def is_cache_enabled() -> bool:
    return os.getenv("ENRICH_CACHE_ENABLED", "1").strip().lower() not in ("0", "false", "off")


def get_cache_dir() -> Path:
    custom = os.getenv("ENRICH_CACHE_DIR", "").strip()
    if custom:
        return Path(custom).resolve()
    return Path(tempfile.gettempdir()) / "documind_enrich_cache"


def _hash_bytes(parts: list[bytes]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "big"))
        h.update(p)
    return h.hexdigest()


def make_text_cache_key(
    *,
    kind: str,
    model: str,
    body_text: str,
    context: str = "",
    thinking: str | None = None,
) -> str:
    return _hash_bytes([
        CACHE_SCHEMA_VERSION.encode("utf-8"),
        kind.encode("utf-8"),
        model.strip().encode("utf-8"),
        (thinking or "").encode("utf-8"),
        context.encode("utf-8"),
        body_text.encode("utf-8"),
    ])


def make_image_cache_key(
    *,
    model: str,
    pil_img: Image.Image,
    context: str = "",
    mode: str = "1pass",
    thinking: str | None = None,
) -> str:
    img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    return _hash_bytes([
        CACHE_SCHEMA_VERSION.encode("utf-8"),
        "figure".encode("utf-8"),
        mode.encode("utf-8"),
        model.strip().encode("utf-8"),
        (thinking or "").encode("utf-8"),
        context.encode("utf-8"),
        f"{img.mode}:{img.width}x{img.height}".encode("utf-8"),
        img.tobytes(),
    ])


def cache_get(key: str, *, cache_dir: Path | None = None) -> dict[str, Any] | None:
    if not is_cache_enabled():
        return None
    root = cache_dir or get_cache_dir()
    path = root / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def cache_put(key: str, value: dict[str, Any], *, cache_dir: Path | None = None) -> None:
    if not is_cache_enabled() or not isinstance(value, dict):
        return
    root = cache_dir or get_cache_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(value, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(root),
            prefix=f".{key[:12]}_",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tf.write(payload)
            tmp_path = Path(tf.name)
        tmp_path.replace(root / f"{key}.json")
    except OSError:
        return

