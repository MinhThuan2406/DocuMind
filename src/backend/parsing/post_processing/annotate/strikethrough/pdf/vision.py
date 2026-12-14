"""OpenCV ($0) strikethrough pre-filter and VLM annotator for Scanned PDFs & complex blocks."""

from __future__ import annotations

import os
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from backend.parsing.post_processing.utils import (
    LLMConfig,
    OpenRouterClient,
    _UsageTracker,
    _generate_with_retry_async,
    _resolve_model,
)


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
    "- Detect ANY visual strikethrough or deletion mark over text, numbers, or table cells — including single/double horizontal lines, "
    "diagonal slashes, large X cross-outs, and handwritten pen scribbles/zigzags/multi-stroke cancellation marks in any ink color (black, red, blue, purple, etc.).\n"
    "- Distinguish inline vs block-level deletion:\n"
    "  * Local/horizontal strike over specific words, numbers, or a single line -> wrap ONLY those struck spans in `~~...~~`.\n"
    "  * Large cross-out mark (X, diagonal slash, or handwritten scribble) spanning multiple lines of a paragraph/block -> it cancels the whole block, so wrap the entire paragraph (or each line if multiline) in `~~...~~`.\n"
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


def _has_thin_stroke(mask: np.ndarray, *, min_h_len: int = 12, min_diag_len: int = 24) -> bool:
    """Return True if `mask` contains a thin horizontal or diagonal stroke (not a text/highlight blob)."""
    h, w = mask.shape[:2]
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
    """Fast $0 OpenCV pre-filter detecting colored strike strokes, diagonal cross-outs, or horizontal lines."""
    rgb = np.array(pil_img)
    if rgb.ndim != 3 or rgb.shape[0] < 10 or rgb.shape[1] < 12:
        return False
    h, w = rgb.shape[:2]
    min_diag_len = max(24, int(max(w, h) * 0.25))

    # 1. Colored pen strike lines only (ignores colored hyperlinks/headings and tall highlight blocks)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    color_mask = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([180, 255, 255]))
    if int(np.count_nonzero(color_mask)) >= 18 and _has_thin_stroke(color_mask, min_h_len=12, min_diag_len=min_diag_len):
        return True

    # 2. Binary dark-ink image + tiny horizontal closing to bridge faint/broken scan strokes
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))

    # 3. Diagonal cross-out detection (works for both text & table X-crosses; avoids short letter strokes)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=min_diag_len, maxLineGap=10)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 12.0 <= angle <= 75.0 or 105.0 <= angle <= 168.0:
                return True

    if btype == "table":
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

    # 4. Text / formula thin horizontal strike line (handles short 1-char strikes down to ~8px)
    kernel_w = max(8, min(28, w // 18))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    h_only = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, h_kernel)
    contours, _ = cv2.findContours(h_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        if ch <= 5 and cw >= 8 and 0.08 * h <= cy <= 0.92 * h:
            band_above = binary[max(0, cy - 8) : max(0, cy - 2), cx : cx + cw]
            band_below = binary[min(h, cy + ch + 2) : min(h, cy + ch + 8), cx : cx + cw]
            if np.count_nonzero(band_above) >= cw * 0.35 and np.count_nonzero(band_below) >= cw * 0.35:
                return True

    return False


_DUP_TD_OPEN_RE = re.compile(r"<td\b[^>]*>\s*(<td\b[^>]*>)", re.IGNORECASE)
_DUP_TH_OPEN_RE = re.compile(r"<th\b[^>]*>\s*(<th\b[^>]*>)", re.IGNORECASE)
_DUP_TD_CLOSE_RE = re.compile(r"</td>\s*</td>", re.IGNORECASE)
_DUP_TH_CLOSE_RE = re.compile(r"</th>\s*</th>", re.IGNORECASE)


_FORMULA_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)


def _normalize_formula_strike(latex: str) -> str:
    """Convert Markdown `~~...~~` markers in LaTeX to KaTeX-valid `\\xcancel{...}`."""
    return _FORMULA_STRIKE_RE.sub(lambda m: r"\xcancel{" + m.group(1).strip() + "}", latex).strip()


def _sanitize_annotated_table_html(html_s: str) -> str:
    """Fix malformed nested/duplicated `<td><td>` or `</td></td>` tags emitted by VLM."""
    out = html_s.strip()
    prev = None
    while out != prev:
        prev = out
        out = _DUP_TD_OPEN_RE.sub(r"\1", out)
        out = _DUP_TH_OPEN_RE.sub(r"\1", out)
        out = _DUP_TD_CLOSE_RE.sub("</td>", out)
        out = _DUP_TH_CLOSE_RE.sub("</th>", out)
    return out


async def annotate_block_with_vlm_async(
    cli: OpenRouterClient,
    *,
    pil_img: Image.Image,
    block: dict[str, Any],
    model: str | None = None,
    max_retries: int = 2,
    tracker: _UsageTracker | None = None,
) -> bool:
    """Ask the VLM to wrap struck-through text/cells in `block`. Returns True if block was updated."""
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
    resp = await _generate_with_retry_async(
        cli,
        model=target_model,
        contents=[_VISION_STRIKE_PROMPT, src_desc, pil_img],
        config=LLMConfig(
            response_mime_type="application/json",
            response_schema=StrikeBlockResult,
            temperature=0.0,
            reasoning_effort=os.getenv("ENRICH_STRIKE_THINKING", "low"),
        ),
        max_retries=max_retries,
        tracker=tracker,
    )
    res = StrikeBlockResult.model_validate_json(resp.text)
    if not res.has_strikethrough:
        return False

    if btype == "table" and res.annotated_table_html.strip():
        payload["html"] = _sanitize_annotated_table_html(res.annotated_table_html)
        block["payload"] = payload
        return True
    if btype == "list" and res.annotated_items:
        old_items = payload.get("items") or []
        new_items = []
        for idx, txt in enumerate(res.annotated_items):
            old = old_items[idx] if idx < len(old_items) and isinstance(old_items[idx], dict) else {}
            entry: dict[str, Any] = {"text": txt, "level": old.get("level", 0)}
            if "ordered" in old:
                entry["ordered"] = old["ordered"]
            new_items.append(entry)
        payload["items"] = new_items
        block["payload"] = payload
        return True
    if btype == "formula" and res.annotated_text.strip():
        payload["latex"] = _normalize_formula_strike(res.annotated_text)
        block["payload"] = payload
        return True
    if res.annotated_text.strip():
        block["text"] = res.annotated_text.strip()
        return True
    return False
