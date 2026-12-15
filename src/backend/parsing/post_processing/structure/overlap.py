"""Deduplicate layout blocks whose bbox is geometrically contained inside a parent `figure` or `table`."""

from __future__ import annotations

from typing import Any

_CONTENT_IN_CONTAINER_TYPES = {"paragraph", "heading", "list", "caption", "formula", "code", "footnote"}


def _bbox_area(b: list[Any] | tuple[Any, ...]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _intersection_area(a: list[Any] | tuple[Any, ...], b: list[Any] | tuple[Any, ...]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def dedup_figure_overlaps(
    blocks: list[dict[str, Any]],
    *,
    min_containment: float = 0.70,
    min_nested_container_containment: float = 0.85,
) -> list[dict[str, Any]]:
    """Remove duplicate child blocks geometrically nested inside `figure` or `table` blocks on the same page.

    Rules (2D IoA on the same page):
      1. Text/formula/code/caption/footnote blocks >= `min_containment` inside a `figure` -> drop child.
      2. `table` block >= `min_nested_container_containment` inside a `figure` (e.g. composite panel) -> drop child.
      3. Smaller `figure` >= `min_nested_container_containment` inside a strictly larger `figure` -> drop child.
      4. Text/formula/code/caption/footnote blocks >= `min_containment` inside a `table` -> drop child.
    """
    figs_by_page: dict[int, list[tuple[int, list[Any] | tuple[Any, ...], float]]] = {}
    tables_by_page: dict[int, list[tuple[int, list[Any] | tuple[Any, ...], float]]] = {}

    for idx, blk in enumerate(blocks):
        btype = blk.get("type")
        if btype not in ("figure", "table"):
            continue
        prov = blk.get("provenance") or {}
        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        area = _bbox_area(bbox)
        if area <= 0:
            continue
        if btype == "figure":
            figs_by_page.setdefault(int(pno), []).append((idx, bbox, area))
        else:
            tables_by_page.setdefault(int(pno), []).append((idx, bbox, area))

    if not figs_by_page and not tables_by_page:
        return blocks

    drop_indices: set[int] = set()

    # Pass 1: drop smaller nested figures inside larger figures on the same page
    for p_figs in figs_by_page.values():
        for i_idx, i_box, i_area in p_figs:
            for j_idx, j_box, j_area in p_figs:
                if i_idx == j_idx:
                    continue
                if i_area < 0.90 * j_area and _intersection_area(i_box, j_box) / i_area >= min_nested_container_containment:
                    drop_indices.add(i_idx)
                    break

    active_figs_by_page = {
        pno: [(i, b, a) for i, b, a in items if i not in drop_indices]
        for pno, items in figs_by_page.items()
    }

    # Pass 2: drop tables nested inside figures, and text/formula blocks nested inside figures or tables
    for idx, blk in enumerate(blocks):
        if idx in drop_indices:
            continue
        btype = blk.get("type")
        if btype not in _CONTENT_IN_CONTAINER_TYPES and btype != "table":
            continue
        prov = blk.get("provenance") or {}
        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        area = _bbox_area(bbox)
        if area <= 0:
            continue
        p_int = int(pno)

        if btype == "table":
            if any(
                _intersection_area(bbox, fbox) / area >= min_nested_container_containment
                for _, fbox, _ in active_figs_by_page.get(p_int, ())
            ):
                drop_indices.add(idx)
            continue

        # Text/formula/caption/etc. inside a figure or a surviving table
        if any(
            _intersection_area(bbox, fbox) / area >= min_containment
            for _, fbox, _ in active_figs_by_page.get(p_int, ())
        ) or any(
            t_idx not in drop_indices and _intersection_area(bbox, tbox) / area >= min_containment
            for t_idx, tbox, _ in tables_by_page.get(p_int, ())
        ):
            drop_indices.add(idx)

    return [blk for idx, blk in enumerate(blocks) if idx not in drop_indices]


def dedup_paragraph_overlaps(
    blocks: list[dict[str, Any]],
    *,
    min_overlap: float = 0.50,
) -> list[dict[str, Any]]:
    """Drop single-line `paragraph` blocks that duplicate the first line of an overlapping multi-line `paragraph`."""
    multi_by_page: dict[int, list[tuple[int, str, list[Any] | tuple[Any, ...]]]] = {}
    for idx, blk in enumerate(blocks):
        if blk.get("type") != "paragraph":
            continue
        lines = (blk.get("text") or "").splitlines()
        if len(lines) < 2:
            continue
        prov = blk.get("provenance") or {}
        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        multi_by_page.setdefault(int(pno), []).append((idx, lines[0], bbox))

    if not multi_by_page:
        return blocks

    drop_indices: set[int] = set()
    for idx, blk in enumerate(blocks):
        if blk.get("type") != "paragraph":
            continue
        text = blk.get("text") or ""
        if not text or "\n" in text:
            continue
        prov = blk.get("provenance") or {}
        pno = prov.get("page_no")
        bbox = prov.get("bbox")
        if pno is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        area = _bbox_area(bbox)
        if area <= 0:
            continue
        for m_idx, first_line, m_box in multi_by_page.get(int(pno), ()):
            if m_idx == idx or first_line != text:
                continue
            if _intersection_area(bbox, m_box) / area >= min_overlap:
                drop_indices.add(idx)
                break

    if not drop_indices:
        return blocks
    return [blk for idx, blk in enumerate(blocks) if idx not in drop_indices]
