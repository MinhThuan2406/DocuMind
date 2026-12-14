"""Non-destructive 2-way caption linking between `caption` blocks and adjacent `figure`/`table` blocks."""

from __future__ import annotations

import re
from typing import Any

_TABLE_CAPTION_RE = re.compile(r"^\s*(?:table|tbl\.?|bảng|表)\s*[\dA-Za-zIVX]", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^\s*(?:fig\.?|figure|chart|diagram|hình|biểu\s*đồ|図)\s*[\dA-Za-zIVX]", re.IGNORECASE)


def _vertical_gap(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    ba = (a.get("provenance") or {}).get("bbox")
    bb = (b.get("provenance") or {}).get("bbox")
    if not ba or not bb or len(ba) < 4 or len(bb) < 4:
        return None
    ay1, ay2 = float(ba[1]), float(ba[3])
    by1, by2 = float(bb[1]), float(bb[3])
    if ay2 <= by1:
        return by1 - ay2
    if by2 <= ay1:
        return ay1 - by2
    return 0.0


def _horizontally_compatible(a: dict[str, Any], b: dict[str, Any], page_w: float | None) -> bool:
    """Reject cross-column caption links when two boxes sit in separate horizontal columns."""
    ba = (a.get("provenance") or {}).get("bbox")
    bb = (b.get("provenance") or {}).get("bbox")
    if not ba or not bb or len(ba) < 4 or len(bb) < 4:
        return True
    ax1, ax2 = float(ba[0]), float(ba[2])
    bx1, bx2 = float(bb[0]), float(bb[2])
    if min(ax2, bx2) >= max(ax1, bx1):
        return True
    h_gap = max(ax1 - bx2, bx1 - ax2)
    max_h_gap = 0.08 * page_w if page_w and page_w > 0 else 48.0
    return h_gap <= max_h_gap


def link_captions(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Link `caption` blocks to adjacent `figure`/`table` blocks by ID without removing any block.

    - Preserves original `caption` blocks (keeping their `id`, `order`, and PDF `bbox` intact).
    - Sets `payload["caption"]` and `payload["caption_block_id"]` on the target `figure`/`table`.
    - Sets `payload["target_block_id"]` on the linked `caption` block.
    """
    if not blocks or not any(b.get("type") == "caption" for b in blocks):
        return blocks

    page_dims: dict[int, tuple[float, float]] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        pw = pm.get("width")
        ph = pm.get("height")
        if pno is not None and pw and ph:
            page_dims[int(pno)] = (float(pw), float(ph))

    n = len(blocks)
    for idx, blk in enumerate(blocks):
        if blk.get("type") != "caption":
            continue
        cap_text = (blk.get("text") or "").strip()
        if not cap_text:
            continue

        prov = blk.get("provenance") or {}
        page_no = prov.get("page_no")
        src_lbl = (prov.get("source_label") or "").strip().lower()
        pw, ph = page_dims.get(int(page_no), (None, None)) if page_no is not None else (None, None)
        max_gap = 0.14 * ph if ph else None

        if src_lbl == "table_title" or _TABLE_CAPTION_RE.match(cap_text):
            preferred_types = ("table",)
            neighbor_order = (idx + 1, idx - 1)
        elif src_lbl in ("figure_title", "chart_title") or _FIGURE_CAPTION_RE.match(cap_text):
            preferred_types = ("figure",)
            neighbor_order = (idx - 1, idx + 1)
        else:
            preferred_types = ("figure", "table")
            neighbor_order = (idx - 1, idx + 1)

        candidates: list[tuple[int, float, int]] = []
        for rank, n_idx in enumerate(neighbor_order):
            if n_idx < 0 or n_idx >= n:
                continue
            nb = blocks[n_idx]
            nb_type = nb.get("type")
            if nb_type not in ("figure", "table"):
                continue
            nb_prov = nb.get("provenance") or {}
            nb_page = nb_prov.get("page_no")
            nb_page_end = nb_prov.get("page_end") or nb_page
            if page_no is not None and nb_page is not None and not (nb_page <= page_no <= nb_page_end):
                continue
            nb_payload = nb.get("payload") or {}
            if (nb_payload.get("caption") or "").strip() or nb_payload.get("caption_block_id"):
                continue
            if not _horizontally_compatible(blk, nb, pw):
                continue

            gap = _vertical_gap(blk, nb)
            if max_gap is not None and gap is not None and gap > max_gap:
                continue

            type_penalty = 0 if nb_type in preferred_types else 1
            dist_score = gap if gap is not None else float(rank)
            candidates.append((type_penalty, dist_score, n_idx))

        if candidates:
            candidates.sort()
            target = blocks[candidates[0][2]]
            target_payload = target.setdefault("payload", {})
            target_payload["caption"] = cap_text
            target_payload["caption_block_id"] = blk.get("id")
            cap_payload = blk.setdefault("payload", {})
            cap_payload["target_block_id"] = target.get("id")

    return blocks
