"""Page furniture normalization: promote unique headers and keep first header / last footer per repeated group."""

from __future__ import annotations

import re
from typing import Any

_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—·•|(\[\s]*)(?:page\s*|p\.?\s*)?\d+(?:\s*(?:/|of)\s*\d+)?(?:[-–—·•|)\]\s]*)$",
    re.IGNORECASE,
)
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")


def _norm_furniture_key(text: str) -> str:
    s = re.sub(r"\d+", "#", (text or "").strip().lower())
    return re.sub(r"\s+", " ", s).strip()


def _is_noise_furniture(text: str) -> bool:
    txt = (text or "").strip()
    if len(txt) < 2:
        return True
    if _PAGE_NUM_RE.match(txt):
        return True
    return bool(_PUNCT_ONLY_RE.match(txt))


def reclassify_spurious_furniture(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Demote mid-page Paddle-mislabeled `header`/`footer` blocks back to `paragraph` (`include_in_markdown=True`).

    Keeps genuine headers/footers:
    - Pure page numbers (`source_label == "number"` or page-number regex).
    - Repeating headers/footers appearing on >= 2 distinct pages in multi-page documents (within top/bottom 15%).
    - Non-repeating blocks only if they sit inside the extreme margin strip (`header`: y2 <= 8%, `footer`: y1 >= 92%).
    Blocks outside the 15% top/bottom zone are always restored to `paragraph`.
    """
    page_heights: dict[int, float] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        ph = pm.get("height")
        if pno is not None and ph:
            page_heights[int(pno)] = float(ph)

    num_pages = len(page_heights) or len(
        {(b.get("provenance") or {}).get("page_no") for b in blocks if (b.get("provenance") or {}).get("page_no")}
    )

    pages_by_tmpl: dict[tuple[str, str], set[int]] = {}
    for blk in blocks:
        btype = blk.get("type")
        if btype not in ("header", "footer"):
            continue
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        pno = int((blk.get("provenance") or {}).get("page_no") or 1)
        pages_by_tmpl.setdefault((btype, _norm_furniture_key(txt)), set()).add(pno)

    for blk in blocks:
        btype = blk.get("type")
        if btype not in ("header", "footer"):
            continue
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        prov = blk.get("provenance") or {}
        if prov.get("source_label") == "number" or _PAGE_NUM_RE.match(txt):
            continue

        pno = int(prov.get("page_no") or 1)
        ph = page_heights.get(pno)
        bbox = prov.get("bbox")
        y1_ratio: float | None = None
        y2_ratio: float | None = None
        if ph and ph > 0 and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            y1_ratio = float(bbox[1]) / ph
            y2_ratio = float(bbox[3]) / ph

        demote = False
        if btype == "footer" and y1_ratio is not None and y1_ratio < 0.85:
            demote = True
        elif btype == "header" and y2_ratio is not None and y2_ratio > 0.15:
            demote = True
        elif num_pages >= 2:
            repeats = len(pages_by_tmpl.get((btype, _norm_furniture_key(txt)), set())) >= 2
            if not repeats and btype == "footer" and (y1_ratio is None or y1_ratio < 0.92):
                demote = True

        if demote:
            blk["type"] = "paragraph"
            blk["include_in_markdown"] = True

    return blocks


def promote_unique_headers(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Promote non-page-number `header` blocks appearing on only a single page to `heading` (level 2).

    Layout detectors (e.g. PaddleOCR-VL) often label top-of-page section headings (`2. Table`,
    `Case: ...`) as `header` (`include_in_markdown=False`). Any meaningful `header` whose
    normalized text appears on only 1 page is promoted to `heading`.
    """
    titles = {
        ((b.get("provenance") or {}).get("page_no"), "".join(b["text"].split()))
        for b in blocks if b.get("type") == "heading" and b.get("text")
    }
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
        pages_per_key.setdefault(_norm_furniture_key(txt), set()).add(int(pno))

    if not pages_per_key:
        return blocks

    for blk in blocks:
        if blk.get("type") != "header":
            continue
        txt = (blk.get("text") or "").strip()
        if _is_noise_furniture(txt):
            continue
        key = _norm_furniture_key(txt)
        page = (blk.get("provenance") or {}).get("page_no")
        if (page, "".join(txt.split())) in titles:
            blk.setdefault("provenance", {})["duplicate_header"] = True
        elif len(pages_per_key.get(key, ())) < 2:
            blk["type"] = "heading"
            blk["payload"] = {"level": 2}
            blk["include_in_markdown"] = True
    return blocks


def dedup_running_furniture(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first occurrence of each meaningful repeated `header` and the last occurrence of each `footer`.

    Pure page numbers and punctuation-only noise remain excluded (`include_in_markdown=False`).
    Repeated headers/footers carrying document metadata (company, doc ID, confidentiality, copyright)
    are included once so both `.preview.md` and `.index.md` preserve context without mid-document repetition.
    """
    header_first: dict[str, int] = {}
    footer_last: dict[str, int] = {}

    for idx, blk in enumerate(blocks):
        btype = blk.get("type")
        if btype not in ("header", "footer"):
            continue
        txt = (blk.get("text") or "").strip()
        if _is_noise_furniture(txt) or (blk.get("provenance") or {}).get("duplicate_header"):
            blk["include_in_markdown"] = False
            continue
        key = _norm_furniture_key(txt)
        if btype == "header":
            if key not in header_first:
                header_first[key] = idx
        else:
            footer_last[key] = idx

    keep_indices = set(header_first.values()) | set(footer_last.values())
    for idx, blk in enumerate(blocks):
        if blk.get("type") in ("header", "footer"):
            blk["include_in_markdown"] = idx in keep_indices

    return blocks
