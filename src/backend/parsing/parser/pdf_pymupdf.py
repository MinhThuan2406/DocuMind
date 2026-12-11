"""PyMuPDF text-layer recovery for vector PDF lines missed by layout detection (`pdf_pymupdf`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _unrotate_rect(
    bbox: list[float] | tuple[float, ...],
    angle: int,
    orig_w: float,
    orig_h: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    a = angle % 360
    if a == 90:
        return (y1, orig_h - x2, y2, orig_h - x1)
    if a == 180:
        return (orig_w - x2, orig_h - y2, orig_w - x1, orig_h - y1)
    if a == 270:
        return (orig_w - y2, x1, orig_w - y1, x2)
    return (x1, y1, x2, y2)


def _rotate_rect_back(
    bbox: tuple[float, float, float, float],
    angle: int,
    orig_w: float,
    orig_h: float,
) -> list[float]:
    """Inverse of `_unrotate_rect` so synthetic blocks match `raw_bbox` space before `from_paddle` unrotates."""
    x1, y1, x2, y2 = bbox
    a = angle % 360
    if a == 90:
        return [round(orig_h - y2, 1), round(x1, 1), round(orig_h - y1, 1), round(x2, 1)]
    if a == 180:
        return [round(orig_w - x2, 1), round(orig_h - y2, 1), round(orig_w - x1, 1), round(orig_h - y1, 1)]
    if a == 270:
        return [round(y1, 1), round(orig_w - x2, 1), round(y2, 1), round(orig_w - x1, 1)]
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def _norm_alnum(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def recover_uncovered_text_lines(
    pdf_path: str | Path,
    page_no: int,
    paddle_blocks: list[dict[str, Any]],
    *,
    page_w: float | None,
    page_h: float | None,
    angle: int = 0,
) -> list[dict[str, Any]]:
    """Return synthetic Paddle-shaped text blocks for vector PDF lines missed by layout detection.

    Only recovers lines whose center lies outside ALL existing Paddle block bboxes (tables,
    figures, formulas, headings, paragraphs) and whose normalized text is not already present
    on the page — so scanned PDFs and existing table/figure contents are never duplicated.
    """
    import pymupdf

    if not page_w or not page_h or float(page_w) <= 0 or float(page_h) <= 0:
        return []

    a = angle % 360
    orig_w = float(page_h if a in (90, 270) else page_w)
    orig_h = float(page_w if a in (90, 270) else page_h)

    doc = pymupdf.open(str(pdf_path))
    try:
        p_idx = page_no - 1
        if p_idx < 0 or p_idx >= len(doc):
            return []
        pdf_page = doc[p_idx]
        pdf_w = float(pdf_page.rect.width)
        pdf_h = float(pdf_page.rect.height)
        if pdf_w <= 0 or pdf_h <= 0:
            return []

        sx = orig_w / pdf_w
        sy = orig_h / pdf_h

        # Existing Paddle bboxes mapped to unrotated image coordinates
        covered_rects: list[tuple[tuple[float, float, float, float], str]] = []
        existing_texts: list[str] = []
        for blk in paddle_blocks:
            bb = blk.get("block_bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                lbl = (blk.get("block_label") or "").strip().lower()
                covered_rects.append((_unrotate_rect(bb, a, orig_w, orig_h), lbl))
            c = blk.get("block_content") or ""
            if c:
                existing_texts.append(_norm_alnum(c))
        existing_blob = " ".join(existing_texts)

        tdict = pdf_page.get_text("dict")
    finally:
        doc.close()

    recovered: list[dict[str, Any]] = []
    for tblk in tdict.get("blocks") or []:
        if tblk.get("type") != 0:
            continue
        for ln in tblk.get("lines") or []:
            spans = ln.get("spans") or []
            line_text = "".join((sp.get("text") or "") for sp in spans).strip()
            if not line_text or len(line_text) < 2:
                continue
            lbb = ln.get("bbox")
            if not lbb or len(lbb) != 4:
                continue

            ux1, uy1, ux2, uy2 = float(lbb[0]) * sx, float(lbb[1]) * sy, float(lbb[2]) * sx, float(lbb[3]) * sy
            cx, cy = 0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2)
            line_area = max(1.0, (ux2 - ux1) * (uy2 - uy1))

            # Skip if line is covered by an existing Paddle block:
            # - For non-visual blocks (tables/text/headings), check center containment with small margin.
            # - For visual blocks (image/chart/figure), require >= 55% area overlap so text sitting on the
            #   outer edge/border of a figure bbox is still recovered while inner figure text is skipped.
            is_covered = False
            for (rx1, ry1, rx2, ry2), rlbl in covered_rects:
                if rlbl in ("image", "chart", "seal", "figure", ""):
                    ov_w = max(0.0, min(ux2, rx2) - max(ux1, rx1))
                    ov_h = max(0.0, min(uy2, ry2) - max(uy1, ry1))
                    if (ov_w * ov_h) / line_area >= 0.55:
                        is_covered = True
                        break
                elif (rx1 - 6.0) <= cx <= (rx2 + 6.0) and (ry1 - 4.0) <= cy <= (ry2 + 4.0):
                    is_covered = True
                    break
            if is_covered:
                continue

            norm_line = _norm_alnum(line_text)
            if norm_line and len(norm_line) >= 4 and norm_line in existing_blob:
                continue

            recovered.append(
                {
                    "block_label": "text",
                    "block_content": line_text,
                    "block_bbox": _rotate_rect_back((ux1, uy1, ux2, uy2), a, orig_w, orig_h),
                    "block_id": f"pymupdf_{page_no}_{len(recovered) + 1}",
                    "block_order": None,
                }
            )
    return recovered
