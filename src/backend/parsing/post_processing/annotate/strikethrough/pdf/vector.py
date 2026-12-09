"""PyMuPDF vector & annotation strikethrough detector for Digital PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import pymupdf

RouteDecision = Literal["clean", "direct_wrap", "needs_vision", "vision_scan"]


@dataclass
class PageVectorData:
    pdf_w: float
    pdf_h: float
    words: list[tuple[float, float, float, float, str]]
    h_lines: list[tuple[float, float, float]]  # (x0, y_mid, x1)
    diag_lines: list[tuple[float, float, float, float]]  # (x0, y0, x1, y1)
    strike_annots: list[tuple[float, float, float, float]]
    ink_annots: list[tuple[float, float, float, float]]
    image_rects: list[tuple[float, float, float, float]]


@dataclass
class VectorCheckResult:
    route: RouteDecision
    struck_phrases: list[str]


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _rects_intersect_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _seg_intersects_rect(
    seg: tuple[float, float, float, float],
    r: tuple[float, float, float, float],
) -> bool:
    sx0, sy0, sx1, sy1 = seg
    if max(sx0, sx1) < r[0] or min(sx0, sx1) > r[2] or max(sy0, sy1) < r[1] or min(sy0, sy1) > r[3]:
        return False
    # Check midpoint or endpoints inside rect (fast & sufficient for crossing lines)
    mx, my = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
    for px, py in ((sx0, sy0), (mx, my), (sx1, sy1)):
        if r[0] <= px <= r[2] and r[1] <= py <= r[3]:
            return True
    return True


def _classify_segment(
    p1x: float,
    p1y: float,
    p2x: float,
    p2y: float,
    h_lines: list[tuple[float, float, float]],
    diag_lines: list[tuple[float, float, float, float]],
) -> None:
    dx, dy = abs(p2x - p1x), abs(p2y - p1y)
    if dy <= 2.5 and dx >= 4.0:
        h_lines.append((min(p1x, p2x), 0.5 * (p1y + p2y), max(p1x, p2x)))
    elif dx >= 8.0 and dy >= 5.0:
        diag_lines.append((p1x, p1y, p2x, p2y))


def extract_page_vector_data(page: pymupdf.Page) -> PageVectorData:
    """Extract words, vector strokes, annotations, and embedded image rects once per PDF page."""
    rect = page.rect
    words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]

    h_lines: list[tuple[float, float, float]] = []
    diag_lines: list[tuple[float, float, float, float]] = []
    for d in page.get_drawings():
        for item in d.get("items") or ():
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                _classify_segment(p1.x, p1.y, p2.x, p2.y, h_lines, diag_lines)
            elif kind == "c":
                # Cubic Bezier curve (p1, p2, p3, p4): flatten via endpoints if thin/straight enough
                pts = item[1:5]
                xs = [p.x for p in pts]
                ys = [p.y for p in pts]
                min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
                if max_y - min_y <= 3.5 and max_x - min_x >= 4.0:
                    h_lines.append((min_x, 0.5 * (min_y + max_y), max_x))
                elif max_x - min_x >= 8.0 and max_y - min_y >= 5.0:
                    diag_lines.append((pts[0].x, pts[0].y, pts[-1].x, pts[-1].y))
            elif kind == "qu":
                qr = item[1].rect
                if 0.1 <= qr.height <= 3.5 and qr.width >= 4.0:
                    h_lines.append((qr.x0, 0.5 * (qr.y0 + qr.y1), qr.x1))
                elif qr.width >= 8.0 and qr.height >= 5.0:
                    diag_lines.append((qr.x0, qr.y0, qr.x1, qr.y1))
            elif kind == "re":
                rr = item[1]
                if 0.1 <= rr.height <= 3.5 and rr.width >= 4.0:
                    h_lines.append((rr.x0, 0.5 * (rr.y0 + rr.y1), rr.x1))

    strike_annots: list[tuple[float, float, float, float]] = []
    ink_annots: list[tuple[float, float, float, float]] = []
    annots = page.annots()
    if annots:
        for ann in annots:
            atype = ann.type[1] if ann.type and len(ann.type) > 1 else ""
            ar = ann.rect
            tup = (ar.x0, ar.y0, ar.x1, ar.y1)
            if atype == "StrikeOut":
                strike_annots.append(tup)
            elif atype == "Ink":
                ink_annots.append(tup)
            elif atype == "Line":
                if ar.height <= 4.0 and ar.width >= 4.0:
                    h_lines.append((ar.x0, 0.5 * (ar.y0 + ar.y1), ar.x1))
                elif ar.width >= 8.0 and ar.height >= 5.0:
                    diag_lines.append((ar.x0, ar.y0, ar.x1, ar.y1))

    image_rects: list[tuple[float, float, float, float]] = []
    for img in page.get_images(full=False):
        xref = img[0]
        for ir in page.get_image_rects(xref):
            image_rects.append((ir.x0, ir.y0, ir.x1, ir.y1))

    return PageVectorData(
        pdf_w=float(rect.width),
        pdf_h=float(rect.height),
        words=words,
        h_lines=h_lines,
        diag_lines=diag_lines,
        strike_annots=strike_annots,
        ink_annots=ink_annots,
        image_rects=image_rects,
    )


def paddle_bbox_to_pdf_rect(
    bbox: list[float] | tuple[float, ...] | None,
    page_w: float | None,
    page_h: float | None,
    pdf_w: float,
    pdf_h: float,
) -> tuple[float, float, float, float] | None:
    """Convert Paddle pixel bbox `[x0, y0, x1, y1]` to PyMuPDF point coordinates."""
    if not bbox or len(bbox) != 4:
        return None
    sx = pdf_w / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = pdf_h / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


def inspect_block_vector(
    pdata: PageVectorData,
    pdf_rect: tuple[float, float, float, float],
    btype: str,
) -> VectorCheckResult:
    """Route a block (`clean`, `direct_wrap`, `needs_vision`, or `vision_scan`) using PyMuPDF data."""
    if btype == "formula":
        return VectorCheckResult(route="vision_scan", struck_phrases=[])

    box_area = max(1.0, _rect_area(pdf_rect))
    for ir in pdata.image_rects:
        if _rects_intersect_area(pdf_rect, ir) / box_area >= 0.80:
            return VectorCheckResult(route="vision_scan", struck_phrases=[])

    words_in_box = [
        w for w in pdata.words
        if pdf_rect[0] - 2.0 <= 0.5 * (w[0] + w[2]) <= pdf_rect[2] + 2.0
        and pdf_rect[1] - 2.0 <= 0.5 * (w[1] + w[3]) <= pdf_rect[3] + 2.0
    ]
    if not words_in_box:
        return VectorCheckResult(route="vision_scan", struck_phrases=[])

    has_complex = any(_rects_intersect_area(pdf_rect, ia) > 0.0 for ia in pdata.ink_annots) or any(
        _seg_intersects_rect(dl, pdf_rect) for dl in pdata.diag_lines
    )

    struck_phrases: list[str] = []
    cur_run: list[str] = []
    for wx0, wy0, wx1, wy1, wtxt in words_in_box:
        ww = max(1.0, wx1 - wx0)
        wh = max(1.0, wy1 - wy0)
        is_struck = any(_rects_intersect_area((wx0, wy0, wx1, wy1), sa) / (ww * wh) >= 0.3 for sa in pdata.strike_annots)
        if not is_struck:
            for lx0, ly, lx1 in pdata.h_lines:
                rel_y = (ly - wy0) / wh
                if 0.25 <= rel_y <= 0.75:
                    x_ov = min(wx1, lx1) - max(wx0, lx0)
                    ratio = x_ov / ww
                    if ratio >= 0.40:
                        # Long CJK / unspaced token partially struck -> let Gemini wrap exact characters
                        if ratio < 0.70 and len(wtxt) >= 6:
                            has_complex = True
                        is_struck = True
                        break
                    if x_ov >= 8.0:
                        # Partial strike inside a long unspaced CJK phrase (< 40% of phrase width)
                        has_complex = True
                        break
        if is_struck:
            cur_run.append(wtxt)
        elif cur_run:
            struck_phrases.append(" ".join(cur_run))
            cur_run = []
    if cur_run:
        struck_phrases.append(" ".join(cur_run))

    if btype == "table":
        if has_complex or struck_phrases:
            return VectorCheckResult(route="needs_vision", struck_phrases=struck_phrases)
        return VectorCheckResult(route="clean", struck_phrases=[])

    if has_complex:
        return VectorCheckResult(route="needs_vision", struck_phrases=struck_phrases)
    if struck_phrases:
        return VectorCheckResult(route="direct_wrap", struck_phrases=struck_phrases)
    return VectorCheckResult(route="clean", struck_phrases=[])


def wrap_struck_spans_in_text(text: str, struck_phrases: list[str]) -> str:
    """Wrap matched struck phrases in `~~...~~` without double-wrapping existing `~~...~~`."""
    if not text or not struck_phrases:
        return text
    out = text
    for phrase in sorted(set(struck_phrases), key=len, reverse=True):
        tokens = [re.escape(t) for t in phrase.split() if t]
        if not tokens:
            continue
        body = r"\s+".join(tokens)
        pat = re.compile(r"(?<!~)(?:^|(?<=[\s(\[\"'/]))(" + body + r")(?=$|[\s)\].,;:!?\"'/])(?!~)")
        out = pat.sub(r"~~\1~~", out)
    return out
