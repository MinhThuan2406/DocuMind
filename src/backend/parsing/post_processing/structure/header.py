"""Promote non-repeating single-page `header` blocks misclassified by layout OCR back to `heading`."""

from __future__ import annotations

import re
from typing import Any

_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—·•|(\[\s]*)(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?(?:[-–—·•|)\]\s]*)$",
    re.IGNORECASE,
)


def _norm_header_key(text: str) -> str:
    s = re.sub(r"\d+", "#", (text or "").strip().lower())
    return re.sub(r"\s+", " ", s).strip()


def promote_unique_headers(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep `header` excluded only if it is a page number or repeats on >= 2 distinct pages.

    Layout detectors (e.g. PaddleOCR-VL) often label top-of-page section headings (`2. Table`,
    `Case: ...`) as `header` (`include_in_markdown=False`). Any `header` whose normalized text
    appears on only a single page and is not a pure page number is promoted to `heading` (level 2).
    """
    pages_per_key: dict[str, set[int]] = {}
    for blk in blocks:
        if blk.get("type") != "header":
            continue
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        pno = (blk.get("provenance") or {}).get("page_no")
        if pno is None:
            continue
        pages_per_key.setdefault(_norm_header_key(txt), set()).add(int(pno))

    if not pages_per_key:
        return blocks

    for blk in blocks:
        if blk.get("type") != "header":
            continue
        txt = (blk.get("text") or "").strip()
        if not txt or _PAGE_NUM_RE.match(txt):
            continue
        key = _norm_header_key(txt)
        if len(pages_per_key.get(key, ())) < 2:
            blk["type"] = "heading"
            blk["payload"] = {"level": 2}
            blk["include_in_markdown"] = True
    return blocks
