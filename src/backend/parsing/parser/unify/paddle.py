"""PaddleOCR-VL JSON -> Unified Schema v1.0.0 converter (2D reading order + figure cropping)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.parsing.parser.unify.text_recovery import recover_uncovered_text_lines
from backend.parsing.parser.unify.utils import (
    _PADDLE_CAPTION_LABELS,
    _PADDLE_FIGURE_LABELS,
    _PADDLE_FOOTNOTE_LABELS,
    _PADDLE_HEADING_MAP,
    _PADDLE_LIST_LABELS,
    SCHEMA_VERSION,
    _make_block,
    _normalize_text,
    _update_heading_path,
)
from backend.parsing.post_processing.render.formula import sanitize_latex

def _unrotate_bbox(
    bbox: list[float] | tuple[float, ...] | None,
    angle: int,
    orig_w: float | None,
    orig_h: float | None,
) -> list[float] | None:
    """Map a bbox from Paddle's upright-rotated page coordinates back to the unrotated PDF page."""
    if not bbox or len(bbox) != 4:
        return list(bbox) if isinstance(bbox, tuple) else bbox
    a = angle % 360
    if a == 0 or not orig_w or not orig_h:
        return [float(v) for v in bbox]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    ow, oh = float(orig_w), float(orig_h)
    if a == 90:
        return [round(ow - y2, 2), round(x1, 2), round(ow - y1, 2), round(x2, 2)]
    if a == 180:
        return [round(ow - x2, 2), round(oh - y2, 2), round(ow - x1, 2), round(oh - y1, 2)]
    if a == 270:
        return [round(y1, 2), round(oh - x2, 2), round(y2, 2), round(oh - x1, 2)]
    return [x1, y1, x2, y2]


def _render_figure_page(page: Any) -> Any:
    from pypdfium2 import raw

    hidden = []
    try:
        for i in range(raw.FPDFPage_GetAnnotCount(page)):
            annot = raw.FPDFPage_GetAnnot(page, i)
            if not annot:
                continue
            if raw.FPDFAnnot_GetSubtype(annot) == raw.FPDF_ANNOT_TEXT:
                flags = raw.FPDFAnnot_GetFlags(annot)
                hidden.append((annot, flags))
                raw.FPDFAnnot_SetFlags(annot, flags | raw.FPDF_ANNOT_FLAG_HIDDEN)
            else:
                raw.FPDFPage_CloseAnnot(annot)
        return page.render(scale=2.0).to_pil().convert("RGB")
    finally:
        for annot, flags in hidden:
            raw.FPDFAnnot_SetFlags(annot, flags)
            raw.FPDFPage_CloseAnnot(annot)


def _crop_pdf_figure(
    pdf_doc: Any,
    page_cache: dict[int, Any],
    page_no: int,
    bbox: list[float] | tuple[float, ...] | None,
    page_w: float | None,
    page_h: float | None,
    out_dir: Path,
    stem: str,
    angle: int = 0,
) -> str:
    """Crop a figure bbox from a PDF page via pypdfium2 + Pillow and save to `out_dir/imgs/`."""
    from PIL import Image

    if not bbox or len(bbox) != 4:
        return ""
    page_idx = page_no - 1
    if page_idx < 0 or page_idx >= len(pdf_doc):
        return ""
    if page_idx not in page_cache:
        page_cache[page_idx] = _render_figure_page(pdf_doc[page_idx])
    pil_img = page_cache[page_idx]
    a = angle % 360
    if a == 90:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_90)
    elif a == 180:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_180)
    elif a == 270:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_270)
    iw, ih = pil_img.size
    sx = iw / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = ih / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x1, y1, x2, y2 = [float(v) for v in bbox]
    left = max(0, int(x1 * sx) - 4)
    top = max(0, int(y1 * sy) - 4)
    right = min(iw, int(x2 * sx) + 4)
    bottom = min(ih, int(y2 * sy) + 4)
    if right <= left or bottom <= top:
        return ""
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{stem}.png"
    pil_img.crop((left, top, right, bottom)).save(imgs_dir / fname)
    return f"imgs/{fname}"


_HEADING_LABELS = {"doc_title", "paragraph_title", "title", "section_title"}


def _valid_bbox(blk: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bb = blk.get("block_bbox")
    if isinstance(bb, (list, tuple)) and len(bb) == 4:
        return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    return None


def _x_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    aw = max(1.0, a[2] - a[0])
    bw = max(1.0, b[2] - b[0])
    ov = min(a[2], b[2]) - max(a[0], b[0])
    return ov / min(aw, bw)


def _merge_paddle_reading_order(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order PaddleOCR-VL blocks by horizontal page-wide bands first (top-to-bottom), then by
    `block_order` + 2D geometric precedence within each band.

    Splitting into non-overlapping horizontal bands guarantees that a mispredicted `block_order`
    can never invert a lower band above an upper band while preserving multi-column order inside
    each band.
    """
    if len(res_list) <= 1:
        return list(res_list)

    with_bb: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
    no_bb: list[dict[str, Any]] = []
    for blk in res_list:
        bb = _valid_bbox(blk)
        if bb is not None:
            with_bb.append((bb, blk))
        else:
            no_bb.append(blk)

    if len(with_bb) > 1:
        with_bb.sort(key=lambda t: (t[0][1], t[0][0]))
        bands: list[list[dict[str, Any]]] = []
        cur_band: list[dict[str, Any]] = [with_bb[0][1]]
        cur_max_y = with_bb[0][0][3]
        for bb, blk in with_bb[1:]:
            if bb[1] >= cur_max_y - 4.0:
                bands.append(cur_band)
                cur_band = [blk]
                cur_max_y = bb[3]
            else:
                cur_band.append(blk)
                cur_max_y = max(cur_max_y, bb[3])
        bands.append(cur_band)
        if len(bands) > 1:
            merged_bands: list[dict[str, Any]] = []
            for band in bands:
                merged_bands.extend(_merge_paddle_reading_order_band(band))
            merged_bands.extend(no_bb)
            return merged_bands

    return _merge_paddle_reading_order_band(res_list)


def _merge_paddle_reading_order_band(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order PaddleOCR-VL blocks within a single horizontal band by `block_order` + 2D geometry."""
    ordered = sorted(
        (b for b in res_list if b.get("block_order") is not None),
        key=lambda b: (b["block_order"], b.get("block_id", 0)),
    )
    unordered = sorted(
        (b for b in res_list if b.get("block_order") is None),
        key=lambda b: (
            b.get("block_id", 0),
            float(b["block_bbox"][1]) if isinstance(b.get("block_bbox"), (list, tuple)) and len(b["block_bbox"]) == 4 else 10**9,
        ),
    )
    if not unordered:
        return ordered
    if not ordered:
        return unordered

    all_bboxes = [bb for bb in (_valid_bbox(b) for b in res_list) if bb is not None]

    def _is_band_y_cut(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        """True if `a` sits cleanly above `b` across a page-wide horizontal band boundary
        (not merely a coincident paragraph gap inside a multi-column region).
        """
        if a[3] > b[1] + 4.0:
            return False
        cut_y = 0.5 * (a[3] + b[1])
        # No block may vertically bridge the cut
        if any(bb[1] < cut_y - 2.0 and bb[3] > cut_y + 2.0 for bb in all_bboxes):
            return False
        # If `a` and `b` are horizontally disjoint, guard against coincident gaps inside
        # multi-column regions: if `b`'s column already exists above `cut_y` AND `a`'s column
        # continues below `cut_y` (both disjoint from the opposite column), this is a multi-column
        # band rather than a page-wide horizontal cut.
        if _x_overlap_ratio(a, b) <= 0.0:
            b_col_above = any(
                bb[3] <= cut_y + 4.0 and _x_overlap_ratio(bb, b) >= 0.20 and _x_overlap_ratio(bb, a) <= 0.0
                for bb in all_bboxes
            )
            a_col_below = any(
                bb[1] >= cut_y - 4.0 and _x_overlap_ratio(bb, a) >= 0.20 and _x_overlap_ratio(bb, b) <= 0.0
                for bb in all_bboxes
            )
            if b_col_above and a_col_below:
                return False
        return True

    def _geom_relation(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> int:
        """Return -1 if `a` geometrically precedes `b`, +1 if `b` precedes `a`, 0 if unconstrained."""
        # 1. Clean horizontal band separation across the page (works regardless of X alignment)
        if _is_band_y_cut(a, b):
            return -1
        if _is_band_y_cut(b, a):
            return 1

        # 2. Same-column / horizontally overlapping vertical precedence
        if _x_overlap_ratio(a, b) >= 0.20:
            ay_mid = 0.5 * (a[1] + a[3])
            by_mid = 0.5 * (b[1] + b[3])
            if a[1] < b[1] and ay_mid < by_mid:
                return -1
            if b[1] < a[1] and by_mid < ay_mid:
                return 1

        # 3. Side-by-side column left-to-right precedence (strictly disjoint X, overlapping Y)
        y_ov = min(a[3], b[3]) - max(a[1], b[1])
        if y_ov > 0.0:
            if a[2] <= b[0] + 12.0:
                return -1
            if b[2] <= a[0] + 12.0:
                return 1

        return 0

    result = list(ordered)
    for u in unordered:
        ub = _valid_bbox(u)
        uid = u.get("block_id")
        n = len(result)

        if ub is not None:
            # Compute pairwise relation between each existing block `cur` and `u`:
            # rel[i] == -1 means `cur` must precede `u` (violated if inserted at pos <= i)
            # rel[i] == +1 means `u` must precede `cur` (violated if inserted at pos > i)
            rels: list[int] = []
            for cur in result:
                cb = _valid_bbox(cur)
                rels.append(_geom_relation(cb, ub) if cb is not None else 0)

            best_pos = n
            best_key: tuple[int, int, int] | None = None
            for pos in range(n + 1):
                geom_viol = 0
                id_viol = 0
                for idx, r in enumerate(rels):
                    if idx < pos:
                        if r == 1:
                            geom_viol += 1
                    else:
                        if r == -1:
                            geom_viol += 1
                    if isinstance(uid, int):
                        cid = result[idx].get("block_id")
                        if isinstance(cid, int):
                            if idx < pos and cid > uid:
                                id_viol += 1
                            elif idx >= pos and cid < uid:
                                id_viol += 1
                key = (geom_viol, id_viol, pos)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pos = pos
            result.insert(best_pos, u)
        else:
            insert_at = n
            if isinstance(uid, int):
                for idx, cur in enumerate(result):
                    cid = cur.get("block_id")
                    if isinstance(cid, int) and cid > uid:
                        insert_at = idx
                        break
            result.insert(insert_at, u)

    return result


def _restore_section_titles(items: list[dict[str, Any]]) -> None:
    numerals = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
    sections = []
    for idx, item in enumerate(items):
        if item.get("block_label") not in {"paragraph_title", "figure_title"}:
            continue
        match = re.match(r"^([IVX]+)[.)]\s+", (item.get("block_content") or "").strip())
        if match and match[1] in numerals:
            sections.append((idx, numerals.index(match[1])))
    for (prev, a), (idx, b), (nxt, c) in zip(sections, sections[1:], sections[2:]):
        if (a + 1 == b == c - 1 and items[idx]["block_label"] == "figure_title"
                and items[prev]["block_label"] == items[nxt]["block_label"] == "paragraph_title"):
            items[idx] = {**items[idx], "block_label": "paragraph_title"}


def _fix_multicolumn_zigzag(
    res_list: list[dict[str, Any]],
    page_w: float | None = None,
    page_h: float | None = None,
) -> list[dict[str, Any]]:
    """Repair fragmented multi-column reading order (e.g. `L1, L2, R1, R2, L3, R3` -> `L1, L2, L3, R1, R2, R3`).

    Operates generally across arbitrary N-column regions separated by clean vertical gutters:
    - Splits the page into macro horizontal bands across large vertical whitespace gaps.
    - Within each band, splits around blocks that horizontally bridge side-by-side column gutters.
    - Only reorders a contiguous sub-slice when columns are genuinely interleaved (`transitions > K - 1`)
      AND vertical column flow is already established (`max_run >= 2`), preserving row-by-row
      borderless key-value tables (`[0, 1, 0, 1, ...]`).
    """
    n = len(res_list)
    if n < 4:
        return list(res_list)

    bboxes = [_valid_bbox(b) for b in res_list]
    valid = [bb for bb in bboxes if bb is not None]
    if len(valid) < 4:
        return list(res_list)

    pw = float(page_w) if page_w and float(page_w) > 0 else max(bb[2] for bb in valid)
    ph = float(page_h) if page_h and float(page_h) > 0 else max(bb[3] for bb in valid)
    heights = sorted(max(1.0, bb[3] - bb[1]) for bb in valid)
    median_h = heights[len(heights) // 2]

    min_gutter = max(20.0, 0.025 * pw)
    # A narrow gutter needs repeated paragraph evidence on both sides.
    prose = [
        bb for block, bb in zip(res_list, bboxes)
        if bb and block.get("block_label") == "text" and bb[2] - bb[0] >= 0.30 * pw
    ]
    left = [bb for bb in prose if bb[2] <= pw / 2]
    right = [bb for bb in prose if bb[0] >= pw / 2]
    two_columns = len(left) >= 2 and len(right) >= 2
    if two_columns:
        min_gutter = max(5.0, 0.01 * pw)
    macro_y_gap = max(2.5 * median_h, 0.04 * ph)

    # 1. Partition into macro horizontal bands across large clean vertical whitespace gaps
    band_starts = [0]
    for i in range(1, n):
        left_bbs = [bboxes[k] for k in range(band_starts[-1], i) if bboxes[k] is not None]
        right_bbs = [bboxes[k] for k in range(i, n) if bboxes[k] is not None]
        if left_bbs and right_bbs:
            max_top_y2 = max(bb[3] for bb in left_bbs)
            min_bot_y1 = min(bb[1] for bb in right_bbs)
            if min_bot_y1 - max_top_y2 >= macro_y_gap:
                band_starts.append(i)
    band_starts.append(n)

    items = list(res_list)

    def _reorder_subslice(s: int, e: int) -> None:
        if e - s < 4:
            return
        sub_bbs = [bboxes[k] for k in range(s, e)]
        if any(bb is None for bb in sub_bbs):
            return
        typed_bbs = [bb for bb in sub_bbs if bb is not None]

        # Project X-intervals and merge clusters separated by < min_gutter
        intervals = sorted((bb[0], bb[2]) for bb in typed_bbs)
        clusters: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
        for x1, x2 in intervals[1:]:
            if x1 <= clusters[-1][1] + min_gutter:
                clusters[-1][1] = max(clusters[-1][1], x2)
            else:
                clusters.append([x1, x2])
        if len(clusters) < 2:
            return

        def _col_of(bb: tuple[float, float, float, float]) -> int:
            cx = 0.5 * (bb[0] + bb[2])
            for c_idx, (cx1, cx2) in enumerate(clusters):
                if cx1 - 1.0 <= cx <= cx2 + 1.0:
                    return c_idx
            return min(range(len(clusters)), key=lambda idx: abs(cx - 0.5 * (clusters[idx][0] + clusters[idx][1])))

        cols = [_col_of(bb) for bb in typed_bbs]

        # Trim leading/trailing blocks that sit completely above or below all other columns
        a, b = 0, len(cols)
        while a < b:
            c0 = cols[a]
            other_y1 = [typed_bbs[k][1] for k in range(a + 1, b) if cols[k] != c0]
            if other_y1 and typed_bbs[a][3] < min(other_y1):
                a += 1
            else:
                break
        while b > a:
            cl = cols[b - 1]
            other_y2 = [typed_bbs[k][3] for k in range(a, b - 1) if cols[k] != cl]
            if other_y2 and typed_bbs[b - 1][1] > max(other_y2):
                b -= 1
            else:
                break

        if b - a < 4:
            return

        active_cols = cols[a:b]
        distinct_cols = set(active_cols)
        if len(distinct_cols) < 2:
            return

        transitions = sum(1 for k in range(1, len(active_cols)) if active_cols[k] != active_cols[k - 1])
        if transitions <= len(distinct_cols) - 1:
            return

        # Require at least one consecutive vertical run >= 2 so strict [0, 1, 0, 1] key-value rows stay row-by-row
        max_run = 1
        cur_run = 1
        for k in range(1, len(active_cols)):
            if active_cols[k] == active_cols[k - 1]:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 1
        if max_run < 2:
            return

        # Stable group by column index (left-to-right), preserving within-column order
        abs_a, abs_b = s + a, s + b
        grouped = sorted(range(abs_a, abs_b), key=lambda idx: (cols[idx - s], idx))
        items[abs_a:abs_b] = [items[idx] for idx in grouped]
        bboxes[abs_a:abs_b] = [bboxes[idx] for idx in grouped]

    # 2. Within each macro band, find side-by-side gutters and split around bridging blocks
    for b_idx in range(len(band_starts) - 1):
        bs, be = band_starts[b_idx], band_starts[b_idx + 1]
        if be - bs < 4:
            continue

        gutters: list[tuple[float, float]] = []
        for i in range(bs, be):
            bi = bboxes[i]
            if bi is None:
                continue
            for j in range(i + 1, be):
                bj = bboxes[j]
                if bj is None:
                    continue
                if min(bi[3], bj[3]) - max(bi[1], bj[1]) <= 0.0:
                    continue
                if bi[2] + min_gutter <= bj[0]:
                    gutters.append((bi[2], bj[0]))
                elif bj[2] + min_gutter <= bi[0]:
                    gutters.append((bj[2], bi[0]))

        if two_columns:
            gutters = [(x, y) for x, y in gutters if x <= pw / 2 <= y]
        if not gutters:
            continue

        # Identify blocks in this band that horizontally bridge any side-by-side gutter
        seg_start = bs
        for k in range(bs, be):
            bk = bboxes[k]
            is_bridge = bk is None or any(bk[0] < gx1 - 2.0 and bk[2] > gx2 + 2.0 for gx1, gx2 in gutters)
            if is_bridge or (two_columns and items[k].get("block_label") in {"header", "footer"}):
                _reorder_subslice(seg_start, k)
                seg_start = k + 1
        _reorder_subslice(seg_start, be)

    return items


def _fix_local_heading_order(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bubble inverted headings above immediately preceding overlapping blocks that sit geometrically below them.

    Fixes local reading-order inversions (e.g. `paragraph -> subheading -> heading` within the same column)
    without disturbing multi-column left-to-right flow.
    """
    items = list(res_list)
    for i in range(1, len(items)):
        cur = items[i]
        lbl = (cur.get("block_label") or "").strip().lower()
        cb = cur.get("block_bbox")
        if lbl not in _HEADING_LABELS or not isinstance(cb, (list, tuple)) or len(cb) != 4:
            continue
        cx1, cy1, cx2, cy2 = (float(v) for v in cb)
        cw = max(1.0, cx2 - cx1)
        ch = max(1.0, cy2 - cy1)
        max_gap = max(180.0, 4.0 * ch)

        j = i
        while j > 0:
            prev = items[j - 1]
            pb = prev.get("block_bbox")
            if not isinstance(pb, (list, tuple)) or len(pb) != 4:
                break
            px1, py1, px2, py2 = (float(v) for v in pb)
            pw = max(1.0, px2 - px1)
            overlap_x = min(cx2, px2) - max(cx1, px1)
            overlap_ratio = overlap_x / min(cw, pw)
            # Only bubble if horizontally overlapping in same column/span AND strictly above prev within local gap
            if overlap_ratio >= 0.30 and cy2 <= py1 + 8.0 and (py1 - cy2) <= max_gap:
                items[j - 1], items[j] = items[j], items[j - 1]
                j -= 1
            else:
                break
    return items


def from_paddle(
    pages_raw: list[dict[str, Any]] | str | Path,
    *,
    source_file: str = "",
    source_format: str = "pdf",
    sheet_name: str | None = None,
    red_flags: list[str] | tuple[str, ...] = (),
    pdf_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    synthetic_pages: bool = False,
) -> dict[str, Any]:
    """Convert PaddleOCR-VL-1.6 per-page JSON list into Unified Schema v1.0.0."""
    pages_data = json.loads(Path(pages_raw).read_text(encoding="utf-8")) if isinstance(pages_raw, (str, Path)) else pages_raw
    if isinstance(pages_data, dict):
        pages_data = [pages_data]

    out_dir = Path(output_dir).resolve() if output_dir is not None else None
    pdf_doc = None
    page_cache: dict[int, Any] = {}
    if pdf_path is not None and out_dir is not None and Path(pdf_path).exists():
        import pypdfium2 as pdfium

        pdf_doc = pdfium.PdfDocument(str(pdf_path))

    blocks: list[dict[str, Any]] = []
    pages_meta: list[dict[str, Any]] = []
    heading_path: list[str] = [_normalize_text(sheet_name)] if sheet_name else []
    order = 0
    sheet_prefix = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', sheet_name)}_" if sheet_name else ""

    try:
        for p_idx, raw_page in enumerate(pages_data, start=1):
            page = raw_page["res"] if isinstance(raw_page, dict) and isinstance(raw_page.get("res"), dict) else raw_page
            page_no = (page.get("page_index") or 0) + 1 if page.get("page_index") is not None else p_idx
            page_w = page.get("width")
            page_h = page.get("height")
            angle = int(((page.get("doc_preprocessor_res") or {}).get("angle")) or 0) % 360
            orig_w, orig_h = (page_h, page_w) if angle in (90, 270) else (page_w, page_h)
            pages_meta.append({"page_no": page_no, "width": orig_w, "height": orig_h})
            raw_res_list = list(page.get("parsing_res_list") or [])
            if pdf_path is not None and Path(pdf_path).exists():
                raw_res_list.extend(
                    recover_uncovered_text_lines(
                        pdf_path,
                        page_no,
                        raw_res_list,
                        page_w=page_w,
                        page_h=page_h,
                        angle=angle,
                    )
                )
            res_list = _fix_local_heading_order(
                _fix_multicolumn_zigzag(
                    _merge_paddle_reading_order(raw_res_list),
                    page_w=page_w,
                    page_h=page_h,
                )
            )
            _restore_section_titles(res_list)
            for blk in res_list:
                lbl = (blk.get("block_label") or "text").strip()
                content = _normalize_text((blk.get("block_content") or "").strip())
                raw_bbox = blk.get("block_bbox")
                prov = {
                    "page_no": page_no,
                    "page_end": None,
                    "bbox": _unrotate_bbox(raw_bbox, angle, orig_w, orig_h),
                    "source_backend": "pdf_paddle",
                    "source_label": lbl,
                    "source_id": str(blk.get("block_id", "")),
                }

                if lbl in _PADDLE_HEADING_MAP:
                    lvl = _PADDLE_HEADING_MAP[lbl]
                    heading_path = _update_heading_path(heading_path, lvl, content)
                    order += 1
                    blocks.append(_make_block(order, "heading", heading_path, content, {"level": lvl}, prov))
                elif lbl in _PADDLE_LIST_LABELS:
                    items = [
                        {"text": ln.strip(), "level": 0}
                        for ln in content.splitlines()
                        if ln.strip()
                    ]
                    if items:
                        order += 1
                        blocks.append(_make_block(order, "list", heading_path, "", {"ordered": None, "items": items}, prov))
                elif lbl == "table":
                    is_html = "<table" in content.lower()
                    has_merged = "colspan" in content.lower() or "rowspan" in content.lower()
                    order += 1
                    blocks.append(_make_block(order, "table", heading_path, "", {
                        "caption": "",
                        "html": content if is_html else "",
                        "markdown": "" if is_html else content,
                        "has_merged_cells": has_merged,
                        "image_path": None,
                    }, prov))
                elif lbl in ("display_formula", "inline_formula"):
                    latex = sanitize_latex(content)
                    order += 1
                    blocks.append(_make_block(order, "formula", heading_path, "", {"latex": latex, "display": lbl == "display_formula"}, prov))
                elif lbl == "algorithm":
                    order += 1
                    has_inline_math = bool(re.search(r"\$[^$]+\$|\\(?:frac|int|sum|sqrt|prod|lim)\b", content))
                    if has_inline_math:
                        blocks.append(_make_block(order, "paragraph", heading_path, content, {}, prov))
                    else:
                        blocks.append(_make_block(order, "code", heading_path, content, {"language": ""}, prov))
                elif lbl in _PADDLE_FIGURE_LABELS or (synthetic_pages and lbl in ("header_image", "footer_image")):
                    order += 1
                    img_path = ""
                    if pdf_doc is not None and out_dir is not None:
                        img_path = _crop_pdf_figure(
                            pdf_doc, page_cache, page_no, raw_bbox,
                            page_w, page_h, out_dir, f"{sheet_prefix}p{page_no:02d}_fig_{order:04d}",
                            angle=angle,
                        )
                    blocks.append(_make_block(order, "figure", heading_path, "", {"caption": "", "image_path": img_path, "ocr_text": content}, prov))
                elif lbl in _PADDLE_FOOTNOTE_LABELS:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "footnote", heading_path, content, {"detection_source": "native"}, prov))
                elif lbl in _PADDLE_CAPTION_LABELS:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "caption", heading_path, content, {}, prov))
                elif lbl in ("header", "footer", "number"):
                    if synthetic_pages:
                        if content:
                            order += 1
                            blocks.append(_make_block(order, "paragraph", heading_path, content, {}, prov))
                    else:
                        btype = "header" if lbl == "header" else "footer"
                        order += 1
                        blocks.append(_make_block(order, btype, heading_path, content, {}, prov, include_in_markdown=False))
                else:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "paragraph", heading_path, content, {}, prov))
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    doc_name = source_file or "document.pdf"
    return {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": Path(doc_name).stem,
            "source_file": doc_name,
            "source_format": source_format,
            "parser_backend": "pdf_paddle",
            "sheet_name": sheet_name,
            "num_pages": len(pages_data),
            "languages": [],
            "red_flags": list(red_flags),
        },
        "pages": pages_meta,
        "blocks": blocks,
    }
