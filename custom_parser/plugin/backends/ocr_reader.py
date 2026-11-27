from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

from ..core.io import (
    bbox_area,
    bbox_inter_area,
    page_box_to_pdfium_box,
    pdfium_box_to_page_box,
    pdfium_page_box,
    round_bbox,
)
from ..core.layout_postprocess import Cluster, postprocess_layout
from ..core.models import BBox, FigureBox, OcrLine, RasterPage, TextBlock, TextSource
from ..core.rss import peak_rss_mb
from ..stages.text import cluster_by_overlap, xy_cut_order
from .base import LayoutDetector, RunStats, TextRecognizer

DEFAULT_RASTER_DPI = 150
DEFAULT_HIGH_DPI = 275
_DYNAMIC_TARGET_SHORT_PX = 1800
_DYNAMIC_MAX_LONG_PX = 3200
_DYNAMIC_MAX_SCALE = 5.0
_PASS1_MAX_PIXELS = 8_000_000
_PASS2_MAX_PIXELS = 16_000_000
_PASS2_BATCH_MIN_CLUSTERS = 4
_PASS2_CONF_THRESHOLD = 0.75
_PASS2_PAD_PT = 4.0
_TILE_MIN_CLUSTERS = 25
_TILE_DENSE_MIN_CLUSTERS = 12
_TILE_SMALL_LINE_RATIO = 0.009
_TILE_SQUARE_MIN_CLUSTERS = 40
_TILE_ASPECT_RATIO = 1.15
_TILE_SEAM_1D_IOU = 0.75
_TILE_NMS_IOU = 0.40
_TILE_NMS_IOA = 0.70
_TILE_NEW_MAX_IOU = 0.30
_TILE_NEW_MAX_IOA = 0.50
_TILE_NEW_MIN_SCORE = 0.55
_TILE_NEW_MIN_AREA_FRAC = 0.005
_LIST_OR_HEADING_RE = re.compile(
    r"^(?:[•●○◦▪▫‣⁃]|[-–—*+]\s|\(\d{1,3}\)\s|\d{1,3}(?:\.\d+)*[.)]?\s+\S|[a-zA-Z]\)\s|\[[A-Za-z0-9_.:-]{1,40}\]\s|"
    r"(?:chapter|section|appendix|part)\s+(?:\d+|[A-Z]|[IVXLCDM]+)\b)",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:\d{1,3}(?:\.\d+)+\.?\s+\S|(?:chapter|section|appendix|part)\s+(?:\d+|[A-Z]|[IVXLCDM]+)\b)",
    re.IGNORECASE,
)


def _capped_render_scale(page_w_pt: float, page_h_pt: float, dpi: int, max_pixels: int) -> float:
    scale = dpi / 72.0
    if max_pixels > 0 and page_w_pt > 0.0 and page_h_pt > 0.0:
        est_pixels = (page_w_pt * scale) * (page_h_pt * scale)
        if est_pixels > max_pixels:
            scale *= math.sqrt(max_pixels / est_pixels)
    return scale


def _dynamic_pass1_scale(
    page_w_pt: float,
    page_h_pt: float,
    base_dpi: int,
    max_pixels: int,
    target_short_px: int = _DYNAMIC_TARGET_SHORT_PX,
    max_long_px: int = _DYNAMIC_MAX_LONG_PX,
) -> float:
    short_pt = max(min(page_w_pt, page_h_pt), 1.0)
    long_pt = max(page_w_pt, page_h_pt, 1.0)
    min_scale = max(1.5, base_dpi / 72.0)
    raw_scale = min(target_short_px / short_pt, max_long_px / long_pt)
    scale = max(min_scale, min(_DYNAMIC_MAX_SCALE, raw_scale))
    if max_pixels > 0 and page_w_pt > 0.0 and page_h_pt > 0.0:
        est_pixels = (page_w_pt * scale) * (page_h_pt * scale)
        if est_pixels > max_pixels:
            scale *= math.sqrt(max_pixels / est_pixels)
    return scale


def _scale_box(box: BBox, sx: float, sy: float) -> BBox:
    return round_bbox((box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy))


def _join_ocr_lines(lines: Sequence[OcrLine]) -> str:
    non_empty = [ln for ln in lines if ln.text and ln.text.strip()]
    if not non_empty:
        return ""
    rows = cluster_by_overlap(
        non_empty,
        lambda ln: (ln.bbox[1], ln.bbox[3]),
        lambda ln: ln.bbox[0],
    )
    ordered: list[OcrLine] = []
    for row in sorted(rows, key=lambda r: min(item.bbox[1] for item in r)):
        row.sort(key=lambda item: item.bbox[0])
        ordered.extend(row)
    return " ".join(ln.text.strip() for ln in ordered).strip()


def _estimate_font_size(lines: Sequence[OcrLine], sy: float) -> float:
    heights = [(ln.bbox[3] - ln.bbox[1]) * sy for ln in lines if ln.bbox[3] > ln.bbox[1] and sy > 0.0]
    if not heights:
        return 0.0
    raw = (sum(heights) / len(heights)) * 0.85
    est = round(raw, 2)
    return est if est > 0.0 else max(0.01, round(raw, 4))


def _lines_to_block(
    lines: Sequence[OcrLine],
    sx: float,
    sy: float,
    *,
    label: str,
    source: TextSource = "ocr",
) -> TextBlock | None:
    if not lines:
        return None
    text = _join_ocr_lines(lines)
    if not text:
        return None
    mean_conf = round(sum(ln.confidence for ln in lines) / len(lines), 4)
    ux0 = min(ln.bbox[0] for ln in lines)
    uy0 = min(ln.bbox[1] for ln in lines)
    ux1 = max(ln.bbox[2] for ln in lines)
    uy1 = max(ln.bbox[3] for ln in lines)
    return TextBlock(
        text=text,
        bbox=_scale_box((ux0, uy0, ux1, uy1), sx, sy),
        font_size=_estimate_font_size(lines, sy),
        bold=False,
        source=source,
        confidence=mean_conf,
        words=(),
        label=label,
    )


def _is_heading_or_list_line(text: str) -> bool:
    return bool(_LIST_OR_HEADING_RE.match(text.strip()))


def _overlaps_excluded(box: BBox, excluded_boxes_pt: Sequence[BBox]) -> bool:
    if not excluded_boxes_pt:
        return False
    cand_area = bbox_area(box)
    for ex in excluded_boxes_pt:
        ex_area = bbox_area(ex)
        if ex_area > 0.0 and bbox_inter_area(box, ex) > 0.25 * min(ex_area, cand_area):
            return True
    return False


def _inline_pair_connected(a: tuple[OcrLine, BBox], b: tuple[OcrLine, BBox]) -> bool:
    la, ba = a
    lb, bb = b
    if _SECTION_HEADING_RE.match(la.text.strip()) or _SECTION_HEADING_RE.match(lb.text.strip()):
        return False
    ah = max(1.0, ba[3] - ba[1])
    bh = max(1.0, bb[3] - bb[1])
    ratio = max(ah, bh) / min(ah, bh)
    x_ov = min(ba[2], bb[2]) - max(ba[0], bb[0])
    y_ov = min(ba[3], bb[3]) - max(ba[1], bb[1])
    same_row = y_ov >= 0.40 * min(ah, bh)
    if not same_row and (_is_heading_or_list_line(la.text) or _is_heading_or_list_line(lb.text)):
        return False
    if x_ov > -2.0 and y_ov > -2.0 and ratio <= 3.0:
        return True
    x_gap = max(ba[0] - bb[2], bb[0] - ba[2])
    return same_row and ratio <= 2.2 and x_gap <= min(0.65 * max(ah, bh), 18.0)


def _merge_inline_orphan_items(
    items: list[tuple[OcrLine, BBox]],
    excluded_boxes_pt: Sequence[BBox],
) -> list[tuple[list[tuple[OcrLine, BBox]], BBox]]:
    n = len(items)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comp_boxes = [it[1] for it in items]
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = _find(i), _find(j)
            if ri == rj or not _inline_pair_connected(items[i], items[j]):
                continue
            bi, bj = comp_boxes[ri], comp_boxes[rj]
            merged_box = (min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3]))
            if _overlaps_excluded(merged_box, excluded_boxes_pt):
                continue
            parent[rj] = ri
            comp_boxes[ri] = merged_box

    grouped: dict[int, list[tuple[OcrLine, BBox]]] = defaultdict(list)
    for i, it in enumerate(items):
        grouped[_find(i)].append(it)
    return [(members, comp_boxes[root]) for root, members in grouped.items()]


def _can_merge_orphan(
    group: list[tuple[OcrLine, BBox]],
    grp_box: BBox,
    cur_line: OcrLine,
    cur_box: BBox,
    excluded_boxes_pt: Sequence[BBox],
    *,
    last_unit: tuple[OcrLine, BBox] | None = None,
    is_single_unit: bool | None = None,
) -> bool:
    last_line, last_box = last_unit if last_unit is not None else group[-1]
    single_unit = is_single_unit if is_single_unit is not None else (len(group) == 1)
    lh = max(1.0, cur_box[3] - cur_box[1])
    last_lh = max(1.0, last_box[3] - last_box[1])
    if max(lh, last_lh) / min(lh, last_lh) > 1.25:
        return False
    if _is_heading_or_list_line(cur_line.text):
        return False

    y_overlap = min(cur_box[3], last_box[3]) - max(cur_box[1], last_box[1])
    if y_overlap >= 0.45 * min(lh, last_lh):
        if cur_box[0] < last_box[0] - 0.5 * lh:
            return False
        if cur_box[0] - last_box[2] > min(1.2 * min(lh, last_lh), 12.0):
            return False
    else:
        last_text = last_line.text.strip()
        cur_text = cur_line.text.strip()
        if _SECTION_HEADING_RE.match(last_text) and (last_lh > lh * 1.1 or cur_text.endswith((".", "!", "?"))):
            return False
        if single_unit and last_lh > lh * 1.15 and not last_text.endswith((",", ";", "-")):
            return False
        gap_y = cur_box[1] - grp_box[3]
        max_gap = max(0.95 * max(lh, last_lh), 6.0)
        if not (-0.35 * min(lh, last_lh) <= gap_y <= max_gap):
            return False
        if min(cur_box[2], grp_box[2]) <= max(cur_box[0], grp_box[0]):
            return False

    cand_box = (
        min(grp_box[0], cur_box[0]),
        min(grp_box[1], cur_box[1]),
        max(grp_box[2], cur_box[2]),
        max(grp_box[3], cur_box[3]),
    )
    return not _overlaps_excluded(cand_box, excluded_boxes_pt)


def _unit_repr(members: list[tuple[OcrLine, BBox]], ubox: BBox) -> tuple[OcrLine, BBox]:
    if len(members) == 1:
        return members[0]
    ordered = sorted(members, key=lambda m: (m[1][1], m[1][0]))
    text = _join_ocr_lines([ln for ln, _ in ordered])
    avg_conf = sum(ln.confidence for ln, _ in ordered) / len(ordered)
    return OcrLine(text, ubox, avg_conf), ubox


def _cluster_orphan_lines(
    orphans: Sequence[OcrLine],
    sx: float,
    sy: float,
    *,
    excluded_boxes_pt: Sequence[BBox] = (),
    source: TextSource = "ocr",
) -> list[TextBlock]:
    items = [(ln, _scale_box(ln.bbox, sx, sy)) for ln in orphans if ln.text and ln.text.strip()]
    if not items:
        return []
    units = _merge_inline_orphan_items(items, excluded_boxes_pt)
    ordered_units = xy_cut_order(units, lambda unit: unit[1])
    groups: list[list[tuple[OcrLine, BBox]]] = []
    group_boxes: list[BBox] = []
    group_last_units: list[tuple[OcrLine, BBox]] = []
    group_unit_counts: list[int] = []
    for members, ubox in ordered_units:
        cur_unit = _unit_repr(members, ubox)
        merged_idx: int | None = None
        for gi in range(len(groups) - 1, -1, -1):
            if not _can_merge_orphan(
                groups[gi],
                group_boxes[gi],
                cur_unit[0],
                ubox,
                excluded_boxes_pt,
                last_unit=group_last_units[gi],
                is_single_unit=(group_unit_counts[gi] == 1),
            ):
                continue
            gb = group_boxes[gi]
            cand_box = (min(gb[0], ubox[0]), min(gb[1], ubox[1]), max(gb[2], ubox[2]), max(gb[3], ubox[3]))
            other_boxes = [group_boxes[k] for k in range(len(groups)) if k != gi]
            if other_boxes and _overlaps_excluded(cand_box, other_boxes):
                continue
            merged_idx = gi
            break

        if merged_idx is not None:
            groups[merged_idx].extend(members)
            gb = group_boxes[merged_idx]
            group_boxes[merged_idx] = (
                min(gb[0], ubox[0]),
                min(gb[1], ubox[1]),
                max(gb[2], ubox[2]),
                max(gb[3], ubox[3]),
            )
            group_last_units[merged_idx] = cur_unit
            group_unit_counts[merged_idx] += 1
        else:
            groups.append(list(members))
            group_boxes.append(ubox)
            group_last_units.append(cur_unit)
            group_unit_counts.append(1)

    blocks: list[TextBlock] = []
    for grp in groups:
        blk = _lines_to_block([ln for ln, _ in grp], sx, sy, label="text", source=source)
        if blk is not None:
            blocks.append(blk)
    return blocks


def _assign_lines_to_clusters(
    lines: list[OcrLine],
    clusters: list[Cluster],
) -> tuple[dict[int, list[OcrLine]], list[OcrLine]]:
    picture_boxes = [c.bbox for c in clusters if c.label == "picture"]
    text_targets = [c for c in clusters if c.label != "picture"]
    by_cluster: dict[int, list[OcrLine]] = defaultdict(list)
    orphans: list[OcrLine] = []

    for line in lines:
        l_area = bbox_area(line.bbox)
        best_cid: int | None = None
        best_frac = 0.2
        if l_area > 0:
            for c in text_targets:
                frac = bbox_inter_area(line.bbox, c.bbox) / l_area
                if frac > best_frac:
                    best_frac = frac
                    best_cid = c.id
            if best_cid is None:
                for c in text_targets:
                    padded = (c.bbox[0] - 2.0, c.bbox[1] - 2.0, c.bbox[2] + 2.0, c.bbox[3] + 2.0)
                    frac = bbox_inter_area(line.bbox, padded) / l_area
                    if frac > best_frac:
                        best_frac = frac
                        best_cid = c.id
        if best_cid is not None:
            by_cluster[best_cid].append(line)
            continue

        cx = (line.bbox[0] + line.bbox[2]) * 0.5
        cy = (line.bbox[1] + line.bbox[3]) * 0.5
        in_picture = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in picture_boxes)
        if not in_picture:
            orphans.append(line)

    return by_cluster, orphans


def _line_matches_cluster_pt(line_pt: BBox, cluster_pt: BBox) -> bool:
    l_area = bbox_area(line_pt)
    if l_area > 0.0 and bbox_inter_area(line_pt, cluster_pt) / l_area > 0.2:
        return True
    cx = (line_pt[0] + line_pt[2]) * 0.5
    cy = (line_pt[1] + line_pt[3]) * 0.5
    return (
        cluster_pt[0] - 2.0 <= cx <= cluster_pt[2] + 2.0
        and cluster_pt[1] - 2.0 <= cy <= cluster_pt[3] + 2.0
    )


def _iou_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a1 - a0) + max(0.0, b1 - b0) - inter
    return inter / union if union > 0.0 else 0.0


def _box_iou_ioa(a: BBox, b: BBox) -> tuple[float, float]:
    inter = bbox_inter_area(a, b)
    if inter <= 0.0:
        return 0.0, 0.0
    aa = bbox_area(a)
    ab = bbox_area(b)
    union = aa + ab - inter
    min_a = min(aa, ab)
    return (inter / union if union > 0.0 else 0.0), (inter / min_a if min_a > 0.0 else 0.0)


def _should_tile_for_tables(clusters: Sequence[Cluster], ocr_lines: Sequence[OcrLine], ih: int) -> bool:
    if len(clusters) >= _TILE_MIN_CLUSTERS:
        return True
    if len(clusters) < _TILE_DENSE_MIN_CLUSTERS or ih <= 0:
        return False
    heights = sorted(
        ln.bbox[3] - ln.bbox[1]
        for ln in ocr_lines
        if ln.text and ln.text.strip() and ln.bbox[3] > ln.bbox[1]
    )
    if not heights:
        return False
    mid = len(heights) // 2
    med_h = heights[mid] if len(heights) % 2 == 1 else 0.5 * (heights[mid - 1] + heights[mid])
    return (med_h / ih) < _TILE_SMALL_LINE_RATIO


def _build_table_tiles(iw: int, ih: int, cluster_count: int) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    if iw < 2 or ih < 2:
        return []
    x_lo = max(0, min(iw - 1, int(round(0.45 * iw))))
    x_hi = min(iw, max(1, int(round(0.55 * iw))))
    y_lo = max(0, min(ih - 1, int(round(0.45 * ih))))
    y_hi = min(ih, max(1, int(round(0.55 * ih))))
    if ih >= _TILE_ASPECT_RATIO * iw:
        return [(0, 0, (0, 0, iw, y_hi)), (1, 0, (0, y_lo, iw, ih))]
    if iw >= _TILE_ASPECT_RATIO * ih:
        return [(0, 0, (0, 0, x_hi, ih)), (0, 1, (x_lo, 0, iw, ih))]
    if cluster_count >= _TILE_SQUARE_MIN_CLUSTERS:
        return [
            (0, 0, (0, 0, x_hi, y_hi)),
            (0, 1, (x_lo, 0, iw, y_hi)),
            (1, 0, (0, y_lo, x_hi, ih)),
            (1, 1, (x_lo, y_lo, iw, ih)),
        ]
    return []


def _seam_merge_tile_tables(
    detections: Sequence[tuple[int, int, BBox, float]],
    tiles_by_rc: Mapping[tuple[int, int], tuple[int, int, int, int]],
) -> list[tuple[BBox, float]]:
    n = len(detections)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        ri, ci, bi, _ = detections[i]
        for j in range(i + 1, n):
            rj, cj, bj, _ = detections[j]
            merge = False
            if ri == rj and abs(ci - cj) == 1:
                left_col = min(ci, cj)
                left_b, right_b = (bi, bj) if ci < cj else (bj, bi)
                seam_x0 = float(tiles_by_rc[(ri, left_col + 1)][0])
                seam_x1 = float(tiles_by_rc[(ri, left_col)][2])
                seam_w = max(0.0, seam_x1 - seam_x0)
                merge = (
                    left_b[2] >= seam_x0
                    and right_b[0] <= seam_x1
                    and left_b[2] >= right_b[0] - 0.25 * seam_w
                    and _iou_1d(left_b[1], left_b[3], right_b[1], right_b[3]) >= _TILE_SEAM_1D_IOU
                )
            elif ci == cj and abs(ri - rj) == 1:
                top_row = min(ri, rj)
                top_b, bot_b = (bi, bj) if ri < rj else (bj, bi)
                seam_y0 = float(tiles_by_rc[(top_row + 1, ci)][1])
                seam_y1 = float(tiles_by_rc[(top_row, ci)][3])
                seam_h = max(0.0, seam_y1 - seam_y0)
                merge = (
                    top_b[3] >= seam_y0
                    and bot_b[1] <= seam_y1
                    and top_b[3] >= bot_b[1] - 0.25 * seam_h
                    and _iou_1d(top_b[0], top_b[2], bot_b[0], bot_b[2]) >= _TILE_SEAM_1D_IOU
                )
            if merge:
                ri_root, rj_root = _find(i), _find(j)
                if ri_root != rj_root:
                    parent[rj_root] = ri_root

    grouped: dict[int, list[tuple[BBox, float]]] = defaultdict(list)
    for idx, (_, _, box, score) in enumerate(detections):
        grouped[_find(idx)].append((box, score))

    merged_out: list[tuple[BBox, float]] = []
    for members in grouped.values():
        ux0 = min(b[0] for b, _ in members)
        uy0 = min(b[1] for b, _ in members)
        ux1 = max(b[2] for b, _ in members)
        uy1 = max(b[3] for b, _ in members)
        merged_out.append(((ux0, uy0, ux1, uy1), max(s for _, s in members)))
    return merged_out


def _nms_table_candidates(candidates: Sequence[tuple[BBox, float]]) -> list[tuple[BBox, float]]:
    ordered = sorted(candidates, key=lambda item: (-item[1], -bbox_area(item[0])))
    kept: list[tuple[BBox, float]] = []
    for box, score in ordered:
        if any(
            iou >= _TILE_NMS_IOU or ioa >= _TILE_NMS_IOA
            for kbox, _ in kept
            for iou, ioa in (_box_iou_ioa(box, kbox),)
        ):
            continue
        kept.append((box, score))
    return kept


class ComposedReader:
    name = "composed"
    isolated = False

    def __init__(
        self,
        detector: LayoutDetector,
        ocr: TextRecognizer,
        *,
        dpi: int = DEFAULT_RASTER_DPI,
        high_dpi: int = DEFAULT_HIGH_DPI,
        enable_table_tiling: bool = False,
        dynamic_scale: bool = False,
        target_ocr_short_px: int = _DYNAMIC_TARGET_SHORT_PX,
        max_ocr_long_px: int = _DYNAMIC_MAX_LONG_PX,
    ) -> None:
        self.detector = detector
        self.ocr = ocr
        self.dpi = dpi
        self.high_dpi = high_dpi
        self.enable_table_tiling = bool(enable_table_tiling)
        self.dynamic_scale = bool(dynamic_scale)
        self.target_ocr_short_px = int(target_ocr_short_px)
        self.max_ocr_long_px = int(max_ocr_long_px)
        self.last_stats: RunStats | None = None

    def _discover_tiled_tables(
        self,
        image: Image.Image,
        pass1_clusters: Sequence[Cluster],
    ) -> list[Cluster]:
        iw, ih = image.size
        tiles = _build_table_tiles(iw, ih, len(pass1_clusters))
        if not tiles:
            return []

        tiles_by_rc = {(r, c): rect for r, c, rect in tiles}
        detections: list[tuple[int, int, BBox, float]] = []
        for row, col, (tx0, ty0, tx1, ty1) in tiles:
            tile_img = image.crop((tx0, ty0, tx1, ty1))
            tile_raw = self.detector.detect(tile_img)
            tile_clusters = postprocess_layout(
                tile_raw,
                (float(tx1 - tx0), float(ty1 - ty0)),
                keep_empty_clusters=True,
            )
            for tc in tile_clusters:
                if tc.label != "table":
                    continue
                page_box = (
                    max(0.0, min(float(iw), tc.bbox[0] + tx0)),
                    max(0.0, min(float(ih), tc.bbox[1] + ty0)),
                    max(0.0, min(float(iw), tc.bbox[2] + tx0)),
                    max(0.0, min(float(ih), tc.bbox[3] + ty0)),
                )
                detections.append((row, col, page_box, float(tc.confidence)))

        if not detections:
            return []

        merged = _seam_merge_tile_tables(detections, tiles_by_rc)
        candidates = _nms_table_candidates(merged)
        pass1_tables = [c.bbox for c in pass1_clusters if c.label == "table"]
        page_area = float(iw * ih)
        next_id = max((c.id for c in pass1_clusters), default=-1) + 1
        added: list[Cluster] = []

        for box, score in candidates:
            if score < _TILE_NEW_MIN_SCORE or page_area <= 0.0:
                continue
            if bbox_area(box) < _TILE_NEW_MIN_AREA_FRAC * page_area:
                continue
            if any(
                iou >= _TILE_NEW_MAX_IOU or ioa >= _TILE_NEW_MAX_IOA
                for tbox in pass1_tables
                for iou, ioa in (_box_iou_ioa(box, tbox),)
            ):
                continue
            added.append(Cluster(id=next_id, label="table", bbox=box, confidence=score))
            next_id += 1
        return added

    def _ensure_hi_image(
        self,
        pdf_page: pdfium.PdfPage,
        hi_state: dict[str, Any],
        page_w_pt: float,
        page_h_pt: float,
    ) -> None:
        if hi_state.get("image") is not None:
            return
        hi_zoom = _capped_render_scale(page_w_pt, page_h_pt, self.high_dpi, _PASS2_MAX_PIXELS)
        hi_image = pdf_page.render(scale=hi_zoom).to_pil().convert("RGB")
        hi_w, hi_h = hi_image.size
        hi_state["image"] = hi_image
        hi_state["w"] = hi_w
        hi_state["h"] = hi_h
        hi_state["sx"] = page_w_pt / hi_w
        hi_state["sy"] = page_h_pt / hi_h

    def _refine_cluster_pass2(
        self,
        pdf_page: pdfium.PdfPage,
        hi_state: dict[str, Any],
        cluster_pt: BBox,
        pass1_lines: list[OcrLine],
        pass1_text: str,
        pass1_conf: float,
        page_w_pt: float,
        page_h_pt: float,
    ) -> list[OcrLine] | None:
        self._ensure_hi_image(pdf_page, hi_state, page_w_pt, page_h_pt)
        hi_image: Image.Image = hi_state["image"]
        hi_w = int(hi_state["w"])
        hi_h = int(hi_state["h"])
        hi_sx = float(hi_state["sx"])
        hi_sy = float(hi_state["sy"])

        px0 = max(0.0, cluster_pt[0] - _PASS2_PAD_PT)
        py0 = max(0.0, cluster_pt[1] - _PASS2_PAD_PT)
        px1 = min(page_w_pt, cluster_pt[2] + _PASS2_PAD_PT)
        py1 = min(page_h_pt, cluster_pt[3] + _PASS2_PAD_PT)

        hx0 = max(0, min(hi_w, int(round(px0 / hi_sx))))
        hy0 = max(0, min(hi_h, int(round(py0 / hi_sy))))
        hx1 = max(0, min(hi_w, int(round(px1 / hi_sx))))
        hy1 = max(0, min(hi_h, int(round(py1 / hi_sy))))
        if hx1 <= hx0 or hy1 <= hy0:
            return None

        crop = hi_image.crop((hx0, hy0, hx1, hy1))
        crop_lines = self.ocr.recognize(crop)
        if not crop_lines:
            return None

        pass2_lines_pt: list[OcrLine] = []
        for ln in crop_lines:
            if not ln.text or not ln.text.strip():
                continue
            line_pt = (
                round((ln.bbox[0] + hx0) * hi_sx, 3),
                round((ln.bbox[1] + hy0) * hi_sy, 3),
                round((ln.bbox[2] + hx0) * hi_sx, 3),
                round((ln.bbox[3] + hy0) * hi_sy, 3),
            )
            if _line_matches_cluster_pt(line_pt, cluster_pt):
                pass2_lines_pt.append(OcrLine(ln.text, line_pt, ln.confidence))

        if not pass2_lines_pt:
            return None
        pass2_text = _join_ocr_lines(pass2_lines_pt)
        if not pass2_text:
            return None
        pass2_conf = sum(ln.confidence for ln in pass2_lines_pt) / len(pass2_lines_pt)
        if not pass1_text or pass2_conf > pass1_conf:
            return pass2_lines_pt
        return None

    def _refine_clusters_pass2_batch(
        self,
        pdf_page: pdfium.PdfPage,
        hi_state: dict[str, Any],
        candidates: Sequence[tuple[int, BBox, str, float]],
        page_w_pt: float,
        page_h_pt: float,
    ) -> dict[int, list[OcrLine]]:
        if not candidates:
            return {}
        self._ensure_hi_image(pdf_page, hi_state, page_w_pt, page_h_pt)
        hi_image: Image.Image = hi_state["image"]
        hi_w = int(hi_state["w"])
        hi_h = int(hi_state["h"])
        hi_sx = float(hi_state["sx"])
        hi_sy = float(hi_state["sy"])

        px0 = max(0.0, min(cbox[0] for _, cbox, _, _ in candidates) - _PASS2_PAD_PT)
        py0 = max(0.0, min(cbox[1] for _, cbox, _, _ in candidates) - _PASS2_PAD_PT)
        px1 = min(page_w_pt, max(cbox[2] for _, cbox, _, _ in candidates) + _PASS2_PAD_PT)
        py1 = min(page_h_pt, max(cbox[3] for _, cbox, _, _ in candidates) + _PASS2_PAD_PT)

        hx0 = max(0, min(hi_w, int(round(px0 / hi_sx))))
        hy0 = max(0, min(hi_h, int(round(py0 / hi_sy))))
        hx1 = max(0, min(hi_w, int(round(px1 / hi_sx))))
        hy1 = max(0, min(hi_h, int(round(py1 / hi_sy))))
        if hx1 <= hx0 or hy1 <= hy0:
            return {}

        crop = hi_image.crop((hx0, hy0, hx1, hy1))
        crop_lines = self.ocr.recognize(crop)
        if not crop_lines:
            return {}

        page_lines_pt: list[OcrLine] = []
        for ln in crop_lines:
            if not ln.text or not ln.text.strip():
                continue
            line_pt = (
                round((ln.bbox[0] + hx0) * hi_sx, 3),
                round((ln.bbox[1] + hy0) * hi_sy, 3),
                round((ln.bbox[2] + hx0) * hi_sx, 3),
                round((ln.bbox[3] + hy0) * hi_sy, 3),
            )
            page_lines_pt.append(OcrLine(ln.text, line_pt, ln.confidence))

        refined_by_idx: dict[int, list[OcrLine]] = {}
        for idx, cluster_pt, pass1_text, pass1_conf in candidates:
            matched = [ln for ln in page_lines_pt if _line_matches_cluster_pt(ln.bbox, cluster_pt)]
            if not matched:
                continue
            pass2_text = _join_ocr_lines(matched)
            if not pass2_text:
                continue
            pass2_conf = sum(ln.confidence for ln in matched) / len(matched)
            if not pass1_text or pass2_conf > pass1_conf:
                refined_by_idx[idx] = matched
        return refined_by_idx

    def _read_single_page(
        self,
        pdf_page: pdfium.PdfPage,
        pno: int = 1,
        page_box: BBox | None = None,
        *,
        enable_table_tiling: bool = False,
    ) -> tuple[RasterPage, list[dict[str, Any]]]:
        target_box = page_box if page_box is not None else pdfium_page_box(pdf_page)
        page_w_pt, page_h_pt = pdf_page.get_size()
        page_w_pt, page_h_pt = float(page_w_pt), float(page_h_pt)
        if self.dynamic_scale:
            zoom = _dynamic_pass1_scale(
                page_w_pt,
                page_h_pt,
                self.dpi,
                _PASS1_MAX_PIXELS,
                target_short_px=self.target_ocr_short_px,
                max_long_px=self.max_ocr_long_px,
            )
        else:
            zoom = _capped_render_scale(page_w_pt, page_h_pt, self.dpi, _PASS1_MAX_PIXELS)
        effective_pass1_dpi = zoom * 72.0
        image = pdf_page.render(scale=zoom).to_pil().convert("RGB")

        iw, ih = image.size
        sx = page_w_pt / iw
        sy = page_h_pt / ih

        raw_items = self.detector.detect(image)
        clusters = postprocess_layout(raw_items, (float(iw), float(ih)), keep_empty_clusters=True)
        ocr_lines = self.ocr.recognize(image)

        if (
            enable_table_tiling
            and not getattr(self.detector, "full_page_table_coverage", False)
            and _should_tile_for_tables(clusters, ocr_lines, ih)
        ):
            tiled_tables = self._discover_tiled_tables(image, clusters)
            if tiled_tables:
                special_labels = ("picture", "table", "document_index", "form", "key_value_region")
                kept_clusters = [
                    c
                    for c in clusters
                    if c.label in special_labels
                    or bbox_area(c.bbox) <= 0.0
                    or not any(bbox_inter_area(c.bbox, t.bbox) / bbox_area(c.bbox) > 0.8 for t in tiled_tables)
                ]
                clusters = sorted([*kept_clusters, *tiled_tables], key=lambda c: (c.bbox[1], c.bbox[0]))

        by_cluster, orphans = _assign_lines_to_clusters(ocr_lines, clusters)
        blocks: list[TextBlock] = []
        figures: list[FigureBox] = []
        hi_state: dict[str, Any] = {}
        cluster_entries: list[tuple[Cluster, list[OcrLine], BBox, str, float, bool]] = []
        pass2_candidates: list[tuple[int, BBox, str, float]] = []

        for c in clusters:
            if c.label == "picture":
                figures.append(
                    FigureBox(
                        bbox=_scale_box(c.bbox, sx, sy),
                        kind="figure",
                        source="layout_picture",
                        confidence=round(float(c.confidence), 4),
                    )
                )
                continue
            cluster_pt = _scale_box(c.bbox, sx, sy)
            if c.label == "table":
                figures.append(
                    FigureBox(
                        bbox=cluster_pt,
                        kind="table",
                        source="layout_table",
                        confidence=round(float(c.confidence), 4),
                    )
                )
            cluster_lines = by_cluster.get(c.id, [])
            pass1_text = _join_ocr_lines(cluster_lines) if cluster_lines else ""
            pass1_conf = (sum(ln.confidence for ln in cluster_lines) / len(cluster_lines)) if cluster_lines else 0.0
            needs_pass2 = (
                self.high_dpi > effective_pass1_dpi + 1.0
                and (not pass1_text or pass1_conf < _PASS2_CONF_THRESHOLD)
                and not (enable_table_tiling and c.label == "table")
            )
            entry_idx = len(cluster_entries)
            cluster_entries.append((c, cluster_lines, cluster_pt, pass1_text, pass1_conf, needs_pass2))
            if needs_pass2:
                pass2_candidates.append((entry_idx, cluster_pt, pass1_text, pass1_conf))

        refined_by_idx: dict[int, list[OcrLine]] = {}
        if len(pass2_candidates) >= _PASS2_BATCH_MIN_CLUSTERS:
            refined_by_idx = self._refine_clusters_pass2_batch(
                pdf_page, hi_state, pass2_candidates, page_w_pt, page_h_pt
            )
        else:
            for entry_idx, cluster_pt, pass1_text, pass1_conf in pass2_candidates:
                c, cluster_lines, _, _, _, _ = cluster_entries[entry_idx]
                refined = self._refine_cluster_pass2(
                    pdf_page, hi_state, cluster_pt, cluster_lines, pass1_text, pass1_conf, page_w_pt, page_h_pt
                )
                if refined is not None:
                    refined_by_idx[entry_idx] = refined

        for entry_idx, (c, cluster_lines, _, _, _, _) in enumerate(cluster_entries):
            refined = refined_by_idx.get(entry_idx)
            if refined is not None:
                blk = _lines_to_block(refined, 1.0, 1.0, label=c.label, source="ocr_high_dpi")
                if blk is not None:
                    blocks.append(blk)
            elif cluster_lines:
                blk = _lines_to_block(cluster_lines, sx, sy, label=c.label, source="ocr")
                if blk is not None:
                    blocks.append(blk)

        excluded_boxes_pt = [
            *(_scale_box(c.bbox, sx, sy) for c in clusters if c.label in ("picture", "table")),
            *(b.bbox for b in blocks),
        ]
        blocks.extend(_cluster_orphan_lines(orphans, sx, sy, excluded_boxes_pt=excluded_boxes_pt, source="ocr"))

        if target_box[0] != 0.0 or target_box[1] != 0.0:
            blocks = [replace(b, bbox=round_bbox(pdfium_box_to_page_box(b.bbox, target_box))) for b in blocks]
            figures = [replace(f, bbox=round_bbox(pdfium_box_to_page_box(f.bbox, target_box))) for f in figures]

        page_warnings: list[dict[str, Any]] = []
        if not blocks and any(c.label not in ("picture", "table") for c in clusters):
            page_warnings.append({
                "page": pno,
                "code": "ocr_empty",
                "severity": "warning",
                "reason": "ocr_returned_no_text_for_detected_clusters",
                "fallback": None,
            })

        sizes = sorted(b.font_size for b in blocks if b.font_size > 0.0)
        med_fs = sizes[len(sizes) // 2] if sizes else 0.0
        ordered_blocks = tuple(xy_cut_order(blocks, lambda b: b.bbox, page_rect=target_box, font_size=med_fs))
        return (
            RasterPage(
                blocks=ordered_blocks,
                figures=tuple(figures),
                reading_order=tuple(range(len(ordered_blocks))),
            ),
            page_warnings,
        )

    def read(
        self,
        pdf_path: str | Path,
        pages: Sequence[int],
        *,
        pdfium_doc: Any = None,
        page_boxes: Mapping[int, BBox] | None = None,
        enable_table_tiling: bool | None = None,
    ) -> dict[int, RasterPage]:
        page_list = list(pages)
        if not page_list:
            return {}
        table_tiling = self.enable_table_tiling if enable_table_tiling is None else bool(enable_table_tiling)
        load_sec = 0.0
        for comp in (self.detector, self.ocr):
            ensure = getattr(comp, "ensure_loaded", None)
            if callable(ensure):
                t_load0 = time.perf_counter()
                if ensure():
                    load_sec += time.perf_counter() - t_load0

        t0 = time.perf_counter()
        owns_doc = pdfium_doc is None
        doc_pdf = pdfium.PdfDocument(str(pdf_path)) if owns_doc else pdfium_doc
        out: dict[int, RasterPage] = {}
        warnings: list[dict[str, Any]] = []
        try:
            for pno in page_list:
                if not (1 <= pno <= len(doc_pdf)):
                    raise ValueError(f"page {pno} out of range 1..{len(doc_pdf)}")
                rp, page_warns = self._read_single_page(
                    doc_pdf[pno - 1],
                    pno=pno,
                    page_box=page_boxes.get(pno) if page_boxes else None,
                    enable_table_tiling=table_tiling,
                )
                out[pno] = rp
                warnings.extend(page_warns)
        finally:
            if owns_doc:
                doc_pdf.close()
        self.last_stats = RunStats(
            load_sec=round(load_sec, 4),
            infer_sec=round(time.perf_counter() - t0, 4),
            pages=len(page_list),
            peak_rss_mb=peak_rss_mb(),
            in_process=True,
            warnings=tuple(warnings),
        )
        return out

    def read_raster_regions(
        self,
        pdf_path: str | Path,
        regions_by_page: Mapping[int, Sequence[BBox]],
        *,
        pdfium_doc: Any = None,
        dpi: int = DEFAULT_HIGH_DPI,
        page_boxes: Mapping[int, BBox] | None = None,
    ) -> dict[int, list[TextBlock]]:
        if not regions_by_page:
            return {}
        load_sec = 0.0
        ensure = getattr(self.ocr, "ensure_loaded", None)
        if callable(ensure):
            t_load0 = time.perf_counter()
            if ensure():
                load_sec += time.perf_counter() - t_load0

        t0 = time.perf_counter()
        owns_doc = pdfium_doc is None
        doc_pdf = pdfium.PdfDocument(str(pdf_path)) if owns_doc else pdfium_doc
        out: dict[int, list[TextBlock]] = {}
        region_source: TextSource = "ocr_high_dpi" if dpi > DEFAULT_RASTER_DPI else "ocr"
        try:
            for pno, regions in regions_by_page.items():
                if not (1 <= pno <= len(doc_pdf)):
                    raise ValueError(f"page {pno} out of range 1..{len(doc_pdf)}")
                region_list = list(regions)
                if not region_list:
                    out[pno] = []
                    continue

                pdf_page = doc_pdf[pno - 1]
                target_box = page_boxes[pno] if (page_boxes and pno in page_boxes) else pdfium_page_box(pdf_page)
                page_w_pt, page_h_pt = pdf_page.get_size()
                page_w_pt, page_h_pt = float(page_w_pt), float(page_h_pt)
                zoom = _capped_render_scale(page_w_pt, page_h_pt, dpi, _PASS2_MAX_PIXELS)
                image = pdf_page.render(scale=zoom).to_pil().convert("RGB")
                iw, ih = image.size
                sx = page_w_pt / iw
                sy = page_h_pt / ih

                page_blocks: list[TextBlock] = []
                for region in region_list:
                    fx0, fy0, fx1, fy1 = page_box_to_pdfium_box(region, target_box)
                    rx0 = max(0.0, min(page_w_pt, fx0))
                    ry0 = max(0.0, min(page_h_pt, fy0))
                    rx1 = max(0.0, min(page_w_pt, fx1))
                    ry1 = max(0.0, min(page_h_pt, fy1))
                    if rx1 <= rx0 or ry1 <= ry0:
                        continue
                    hx0 = max(0, min(iw, int(round(rx0 / sx))))
                    hy0 = max(0, min(ih, int(round(ry0 / sy))))
                    hx1 = max(0, min(iw, int(round(rx1 / sx))))
                    hy1 = max(0, min(ih, int(round(ry1 / sy))))
                    if hx1 <= hx0 or hy1 <= hy0:
                        continue

                    crop = image.crop((hx0, hy0, hx1, hy1))
                    crop_lines = self.ocr.recognize(crop)
                    pt_lines = [
                        OcrLine(
                            ln.text,
                            round_bbox(
                                pdfium_box_to_page_box(
                                    (
                                        (ln.bbox[0] + hx0) * sx,
                                        (ln.bbox[1] + hy0) * sy,
                                        (ln.bbox[2] + hx0) * sx,
                                        (ln.bbox[3] + hy0) * sy,
                                    ),
                                    target_box,
                                )
                            ),
                            ln.confidence,
                        )
                        for ln in crop_lines
                        if ln.text and ln.text.strip()
                    ]
                    page_blocks.extend(_cluster_orphan_lines(pt_lines, 1.0, 1.0, source=region_source))

                out[pno] = list(xy_cut_order(page_blocks, lambda b: b.bbox))
        finally:
            if owns_doc:
                doc_pdf.close()

        self.last_stats = RunStats(
            load_sec=round(load_sec, 4),
            infer_sec=round(time.perf_counter() - t0, 4),
            pages=len(regions_by_page),
            peak_rss_mb=peak_rss_mb(),
            in_process=True,
        )
        return out
