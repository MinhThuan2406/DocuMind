"""Merge standalone `formula_number` blocks (e.g. `(1)`, `(2.3)`) into their adjacent `formula` block."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

_FORMULA_NUM_RE = re.compile(r"^\s*(?:[（(\[]\s*([A-Za-z]?\d+(?:\.\d+)*[a-z]?)\s*[）)\]])\s*$")


def _extract_tag(blk: dict[str, Any]) -> str | None:
    src_lbl = ((blk.get("provenance") or {}).get("source_label") or "").strip().lower()
    raw = (blk.get("text") or "").strip().strip("$").strip()
    if not raw:
        return None
    m = _FORMULA_NUM_RE.match(raw)
    if m:
        return m.group(1).strip()
    if src_lbl == "formula_number" and len(raw) <= 16:
        return raw.strip("()（）[]［］").strip() or None
    return None


def merge_formula_numbers(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach same-row `formula_number` blocks as `\\tag{...}` on the matching `formula` block."""
    formulas_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for blk in blocks:
        if blk.get("type") == "formula":
            pno = (blk.get("provenance") or {}).get("page_no")
            if pno is not None:
                formulas_by_page[int(pno)].append(blk)

    if not formulas_by_page:
        return blocks

    absorbed: set[int] = set()
    used_formulas: set[int] = set()

    for idx, blk in enumerate(blocks):
        prov = blk.get("provenance") or {}
        src_lbl = (prov.get("source_label") or "").strip().lower()
        if src_lbl != "formula_number":
            continue
        tag = _extract_tag(blk)
        if not tag:
            continue

        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not bbox or len(bbox) < 4:
            continue
        nx0, ny0, nx1, ny1 = (float(v) for v in bbox[:4])
        ny = 0.5 * (ny0 + ny1)

        best: tuple[float, float, dict[str, Any]] | None = None
        for fblk in formulas_by_page.get(int(pno), []):
            if id(fblk) in used_formulas:
                continue
            fb = (fblk.get("provenance") or {}).get("bbox")
            if not fb or len(fb) < 4:
                continue
            fx0, fy0, fx1, fy1 = (float(v) for v in fb[:4])
            fy = 0.5 * (fy0 + fy1)
            v_overlap = min(ny1, fy1) - max(ny0, fy0)
            v_dist = abs(ny - fy)
            if v_overlap <= 0 and v_dist > max(0.5 * (fy1 - fy0), 12.0):
                continue
            h_gap = max(nx0 - fx1, fx0 - nx1, 0.0)
            cand = (v_dist, h_gap, fblk)
            if best is None or cand[:2] < best[:2]:
                best = cand

        if best is None:
            continue

        fblk = best[2]
        fpayload = fblk.setdefault("payload", {})
        latex = (fpayload.get("latex") or fblk.get("text") or "").strip().strip("$").strip()
        if latex and r"\tag{" not in latex:
            fpayload["latex"] = f"{latex} \\tag{{{tag}}}"
        fpayload["formula_number"] = (blk.get("text") or "").strip()
        fb = (fblk.get("provenance") or {}).get("bbox")
        if fb and len(fb) >= 4:
            fblk["provenance"]["bbox"] = [
                min(float(fb[0]), nx0),
                min(float(fb[1]), ny0),
                max(float(fb[2]), nx1),
                max(float(fb[3]), ny1),
            ]
        absorbed.add(idx)
        used_formulas.add(id(fblk))

    if not absorbed:
        return blocks
    return [b for i, b in enumerate(blocks) if i not in absorbed]
