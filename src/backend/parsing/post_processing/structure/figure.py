"""Filter decorative/tiny/repeated-logo noise `figure` blocks before VLM enrichment."""

from __future__ import annotations

from typing import Any


def _norm_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def filter_figure_noise(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Drop tiny icons, thin decorative dividers, and small logos repeated at the same spot on >= 5 pages."""
    if not blocks or not pages_meta:
        return blocks

    page_dims: dict[int, tuple[float, float]] = {}
    for pm in pages_meta:
        pno = pm.get("page_no")
        pw, ph = pm.get("width"), pm.get("height")
        if pno is not None and pw and ph and float(pw) > 0 and float(ph) > 0:
            page_dims[int(pno)] = (float(pw), float(ph))

    if not page_dims:
        return blocks

    dropped: set[int] = set()
    logo_candidates: list[tuple[int, int, tuple[float, float, float, float]]] = []

    for idx, blk in enumerate(blocks):
        if blk.get("type") != "figure":
            continue
        payload = blk.get("payload") or {}
        if (payload.get("ocr_text") or "").strip():
            continue
        prov = blk.get("provenance") or {}
        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not bbox or len(bbox) < 4:
            continue
        dims = page_dims.get(int(pno))
        if not dims:
            continue
        pw, ph = dims
        x0, y0, x1, y1 = (float(v) for v in bbox[:4])
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        area_ratio = (w * h) / (pw * ph)
        aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))

        if area_ratio < 0.0004 or aspect > 15.0:
            dropped.add(idx)
            continue
        if area_ratio < 0.0025:
            logo_candidates.append((idx, int(pno), (x0 / pw, y0 / ph, x1 / pw, y1 / ph)))

    for idx, _, norm_box in logo_candidates:
        matched_pages = {
            other_pno
            for _, other_pno, other_box in logo_candidates
            if _norm_iou(norm_box, other_box) >= 0.7
        }
        if len(matched_pages) >= 5:
            dropped.add(idx)

    if not dropped:
        return blocks
    return [b for i, b in enumerate(blocks) if i not in dropped]
