"""OpenCV ($0) strikethrough pre-filter and Gemini VLM annotator for Scanned PDFs & complex blocks."""

from __future__ import annotations

import os
import re
import logging
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.parsing.post_processing.enrich.cache import (
    cache_get,
    cache_put,
    make_image_cache_key,
)
from backend.parsing.post_processing.utils import (
    _UsageTracker,
    _generate_with_retry_async,
    _resolve_model,
    build_generate_config,
)

_LOG = logging.getLogger(__name__)
_STRIKE_TAGS = {"del", "s", "strike"}


class _TableContent(HTMLParser):
    """Record markup and text with strikethrough wrappers removed."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.parts: list[tuple] = []
        self.depth = 0
        self.valid = True
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in _STRIKE_TAGS:
            self.valid &= not attrs
            self.depth += 1
        else:
            self.parts.append(("start", tag, sorted(dict(attrs).items())))

    def handle_endtag(self, tag):
        if tag in _STRIKE_TAGS:
            self.depth -= 1
            self.valid &= self.depth >= 0
        else:
            self.parts.append(("end", tag))

    def handle_data(self, data):
        if self.parts and self.parts[-1][0] == "text":
            self.parts[-1] = ("text", self.parts[-1][1] + data)
        else:
            self.parts.append(("text", data))

    def signature(self):
        return [part for part in self.parts if part[0] != "text" or part[1].strip()]


class StrikeBlockResult(BaseModel):
    has_strikethrough: bool = Field(
        description="True if any text, number, or table cell is visually struck through/crossed out, OR if a table's diagonal split header cell needs normalizing to `Row / Col`"
    )
    annotated_text: str = Field(default="", description="For text/heading/code/footnote/formula: exact text with struck parts wrapped in `~~...~~`")
    annotated_items: list[str] = Field(default_factory=list, description="For list blocks: each item text with struck parts wrapped in `~~...~~`")
    annotated_table_html: str = Field(
        default="",
        description="For table blocks: HTML `<table>...</table>` with struck text wrapped in `<del>...</del>` and any diagonal split header corner cell normalized as `RowLabel / ColLabel`",
    )


_VISION_STRIKE_PROMPT = (
    "You are a precision document auditor. Inspect the cropped document region and compare it with the extracted content.\n"
    "- Detect ANY visual strikethrough (single line, double line, diagonal cross-out, colored/black ink strike) over text, numbers, or table cells.\n"
    "- IMPORTANT for tables with a diagonal split header (a corner header cell divided by a diagonal line separating row and column titles): "
    "do NOT wrap it in `<del>`; instead normalize that cell's text to `RowLabel / ColLabel` (if not already separated by `/`) and set `has_strikethrough=true`.\n"
    "- If NO text/cell is struck through and no split header needs normalizing, set `has_strikethrough=false`.\n"
    "- Otherwise, set `has_strikethrough=true` and preserve ALL original text/structure verbatim while applying ONLY the required annotations:\n"
    "  * For text/heading/footnote/code/formula: wrap struck spans in `~~...~~` in `annotated_text`.\n"
    "  * For list: return each item in `annotated_items` with struck spans wrapped in `~~...~~`.\n"
    "  * For table: return `annotated_table_html` preserving `<table>`, `<tr>`, `<th>`, `<td>`, `rowspan`, `colspan`, wrapping struck text in `<del>...</del>`."
)


def crop_block_image(
    pdf_doc: Any,
    page_cache: dict[int, Image.Image],
    page_no: int,
    bbox: list[float] | tuple[float, ...] | None,
    page_w: float | None,
    page_h: float | None,
) -> Image.Image | None:
    """Crop a block bbox from a PDF page via pypdfium2 + Pillow."""
    if not bbox or len(bbox) != 4:
        return None
    page_idx = page_no - 1
    if page_idx < 0 or page_idx >= len(pdf_doc):
        return None
    if page_idx not in page_cache:
        page_cache[page_idx] = pdf_doc[page_idx].render(scale=2.0).to_pil().convert("RGB")
    pil_img = page_cache[page_idx]
    iw, ih = pil_img.size
    sx = iw / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = ih / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x1, y1, x2, y2 = (float(v) for v in bbox)
    left = max(0, int(x1 * sx) - 4)
    top = max(0, int(y1 * sy) - 4)
    right = min(iw, int(x2 * sx) + 4)
    bottom = min(ih, int(y2 * sy) + 4)
    if right <= left or bottom <= top:
        return None
    return pil_img.crop((left, top, right, bottom))


def _has_thin_stroke(
    mask: np.ndarray,
    *,
    min_h_len: int = 12,
    min_diag_len: int = 24,
    vertical_only: bool = False,
) -> bool:
    """Return True if `mask` contains a thin horizontal/vertical or diagonal stroke (not a text/highlight blob)."""
    h, w = mask.shape[:2]
    if vertical_only:
        min_v_len = max(30, int(h * 0.20))
        bridged_v = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min(30, min_v_len)))
        v_only = cv2.morphologyEx(bridged_v, cv2.MORPH_OPEN, v_kernel)
        contours, _ = cv2.findContours(v_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cx, _, cw, ch = cv2.boundingRect(cnt)
            if cw <= 10 and ch >= min_v_len and 0.12 * w <= cx <= 0.88 * w:
                return True
    else:
        bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, min_h_len), 1))
        h_only = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, h_kernel)
        contours, _ = cv2.findContours(h_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            _, cy, cw, ch = cv2.boundingRect(cnt)
            if ch <= 6 and cw >= min_h_len and 0.08 * h <= cy <= 0.92 * h:
                return True

    color_edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(color_edges, 1, np.pi / 180, threshold=30, minLineLength=min_diag_len, maxLineGap=8)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 12.0 <= angle <= 75.0 or 105.0 <= angle <= 168.0:
                return True
    return False


def has_strike_cv(pil_img: Image.Image, *, btype: str = "paragraph") -> bool:
    """Fast $0 OpenCV pre-filter detecting colored strike strokes, diagonal cross-outs, or horizontal/vertical lines."""
    rgb = np.array(pil_img)
    if rgb.ndim != 3 or rgb.shape[0] < 10 or rgb.shape[1] < 12:
        return False
    h, w = rgb.shape[:2]
    is_vertical_text = btype != "table" and h > 2.0 * w
    min_diag_len = max(24, int(max(w, h) * 0.25))

    # 1. Colored pen strike lines only (ignores colored hyperlinks/headings and tall highlight blocks)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    color_mask = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([180, 255, 255]))
    if int(np.count_nonzero(color_mask)) >= 18 and _has_thin_stroke(
        color_mask,
        min_h_len=max(16, int(w * 0.12)) if btype != "table" else 12,
        min_diag_len=min_diag_len,
        vertical_only=is_vertical_text,
    ):
        return True

    # 2. Binary dark-ink image
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Diagonal cross-out detection (works for both text & table X-crosses; avoids short letter strokes)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=min_diag_len, maxLineGap=10)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 12.0 <= angle <= 75.0 or 105.0 <= angle <= 168.0:
                return True

    if btype == "table":
        bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
        kernel_w = max(12, min(28, w // 14))
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
        h_only = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, h_kernel)
        contours, _ = cv2.findContours(h_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if ch <= 5 and 12 <= cw <= w * 0.45 and 0.08 * h <= cy <= 0.92 * h:
                band_above = binary[max(0, cy - 8) : max(0, cy - 2), cx : cx + cw]
                band_below = binary[min(h, cy + ch + 2) : min(h, cy + ch + 8), cx : cx + cw]
                if np.count_nonzero(band_above) >= cw * 0.45 and np.count_nonzero(band_below) >= cw * 0.45:
                    return True
        return False

    # 4a. Vertical text (e.g. Japanese tategaki): look for thin vertical strike through column center
    if is_vertical_text:
        kernel_h = max(24, min(60, h // 8))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_h))
        v_only = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        contours, _ = cv2.findContours(v_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if cw <= 4 and ch >= kernel_h and 0.15 * w <= cx <= 0.85 * w:
                band_left = binary[cy : cy + ch, max(0, cx - 8) : max(0, cx - 2)]
                band_right = binary[cy : cy + ch, min(w, cx + cw + 2) : min(w, cx + cw + 8)]
                if np.count_nonzero(band_left) >= ch * 0.30 and np.count_nonzero(band_right) >= ch * 0.30:
                    return True
        return False

    # 4b. Formula blocks: skip black-ink horizontal line check (fraction bars `\frac` and `=` trigger false positives);
    # colored strikes (step 1) and diagonal cross-outs (step 3) are already checked above.
    if btype == "formula":
        return False

    # 4c. Horizontal text blocks: use raw binary (no 5px horizontal closing that bridges normal glyphs)
    # and require a continuous thin strike line spanning at least 24px / 12% of block width.
    min_line_w = max(24, min(64, int(w * 0.12)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line_w, 1))
    h_only = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    contours, _ = cv2.findContours(h_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        if ch <= 3 and cw >= min_line_w and 0.12 * h <= cy <= 0.88 * h:
            band_above = binary[max(0, cy - 8) : max(0, cy - 2), cx : cx + cw]
            band_below = binary[min(h, cy + ch + 2) : min(h, cy + ch + 8), cx : cx + cw]
            if np.count_nonzero(band_above) >= cw * 0.35 and np.count_nonzero(band_below) >= cw * 0.35:
                return True

    return False


_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _is_entire_table_struck(table_html: str) -> bool:
    """Return True if nearly all (>=90%) non-empty cells in `table_html` contain `<del>...</del>`."""
    cells = _CELL_RE.findall(table_html or "")
    total = 0
    struck = 0
    for cell in cells:
        plain = _TAG_RE.sub("", cell).strip()
        if not plain:
            continue
        total += 1
        if "<del" in cell.lower():
            struck += 1
    return total >= 2 and (struck / total) >= 0.9


async def annotate_block_with_gemini_async(
    cli: genai.Client,
    *,
    pil_img: Image.Image,
    block: dict[str, Any],
    model: str | None = None,
    max_retries: int | None = None,
    timeout_sec: float | None = None,
    tracker: _UsageTracker | None = None,
    use_cache: bool = True,
    cache_stats: dict[str, int] | None = None,
    on_retry: Callable[[int, int, Exception, float], None] | None = None,
) -> bool:
    """Ask Gemini to wrap struck-through text/cells in `block`. Returns True if block was updated."""
    btype = block.get("type", "paragraph")
    payload = block.get("payload") or {}

    if btype == "table":
        src_desc = f"Block type: table\nCurrent HTML:\n{payload.get('html') or payload.get('markdown') or ''}"
    elif btype == "list":
        items = [it.get("text", "") if isinstance(it, dict) else str(it) for it in (payload.get("items") or [])]
        src_desc = "Block type: list\nCurrent items:\n" + "\n".join(f"- {it}" for it in items)
    elif btype == "formula":
        src_desc = f"Block type: formula\nCurrent LaTeX:\n{payload.get('latex') or block.get('text') or ''}"
    else:
        src_desc = f"Block type: {btype}\nCurrent text:\n{block.get('text') or ''}"

    target_model = _resolve_model(model)
    thinking_lvl = os.getenv("ENRICH_STRIKE_THINKING", "low")
    ckey = make_image_cache_key(
        model=target_model,
        pil_img=pil_img,
        context=src_desc,
        mode="strikethrough",
        thinking=thinking_lvl,
    )

    res: StrikeBlockResult | None = None
    if use_cache:
        cached = cache_get(ckey)
        if cached is not None:
            try:
                res = StrikeBlockResult.model_validate(cached)
                if cache_stats is not None:
                    cache_stats["hits"] = cache_stats.get("hits", 0) + 1
            except Exception:
                res = None

    if res is None:
        resp = await _generate_with_retry_async(
            cli,
            model=target_model,
            contents=[_VISION_STRIKE_PROMPT, src_desc, pil_img],
            config=build_generate_config(
                target_model,
                response_mime_type="application/json",
                response_schema=StrikeBlockResult,
                temperature=0.0,
                thinking=thinking_lvl,
            ),
            max_retries=max_retries,
            timeout_sec=timeout_sec,
            tracker=tracker,
            on_retry=on_retry,
        )
        res = StrikeBlockResult.model_validate_json(resp.text)
        if use_cache:
            cache_put(ckey, res.model_dump())

    if not res.has_strikethrough:
        return False

    if btype == "table" and res.annotated_table_html.strip():
        annotated_html = res.annotated_table_html.strip()
        original = _TableContent(payload.get("html") or "")
        candidate = _TableContent(annotated_html)
        if not candidate.valid or candidate.depth or original.signature() != candidate.signature():
            _LOG.warning("Rejected strikethrough rewrite of table %s: content or structure changed", block.get("id"))
            return False
        if annotated_html == payload.get("html"):
            return False
        payload["html"] = annotated_html
        cap = (payload.get("caption") or "").strip()
        if cap and not (cap.startswith("~~") and cap.endswith("~~")) and "<del" not in cap.lower():
            if _is_entire_table_struck(annotated_html):
                payload["caption"] = f"~~{cap}~~"
        block["payload"] = payload
        return True
    if btype == "list" and res.annotated_items:
        old_items = payload.get("items") or []
        new_items = []
        for idx, txt in enumerate(res.annotated_items):
            lvl = old_items[idx].get("level", 0) if idx < len(old_items) and isinstance(old_items[idx], dict) else 0
            new_items.append({"text": txt, "level": lvl})
        payload["items"] = new_items
        block["payload"] = payload
        return True
    if btype == "formula" and res.annotated_text.strip():
        payload["latex"] = res.annotated_text.strip()
        block["payload"] = payload
        return True
    if res.annotated_text.strip():
        block["text"] = res.annotated_text.strip()
        return True
    return False
