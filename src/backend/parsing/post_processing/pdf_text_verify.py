"""Read back high-risk short PaddleOCR labels from their source PDF crops."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from pydantic import BaseModel

from backend.parsing.post_processing.annotate.strikethrough.pdf.vision import crop_block_image
from backend.parsing.post_processing.utils import (
    _UsageTracker,
    _create_gemini_client,
    _generate_with_retry_async,
    _resolve_model,
    _run_coro,
    build_generate_config,
)

_BULLET = re.compile(r"^[-*•◦▪‣]\s+")
_NUMBERED_HEADING = re.compile(r"^\d+[.．、]\s*[\u3040-\u30ff\u3400-\u9fff]")
_PROMPT = (
    "Transcribe the visible text in each crop, in image order, into readings. "
    "Copy the original script, punctuation, and leading bullets exactly. A solid round list "
    "bullet is •, not a hyphen. Do not infer missing characters, translate, describe, or correct "
    "the source. Return an empty string for a crop you cannot read."
)


class _Readbacks(BaseModel):
    readings: list[str]


def _accept_readback(original: str, readback: str, block_type: str) -> str | None:
    readback = readback.strip()
    if not readback or "\n" in readback or readback == original:
        return None
    if block_type == "paragraph":
        if _BULLET.match(readback) and _BULLET.sub("", readback) == _BULLET.sub("", original):
            return readback
        return None
    if _NUMBERED_HEADING.match(readback) and re.findall(r"\d+", original) == re.findall(r"\d+", readback):
        if abs(len(readback) - len(original)) <= 4:
            return readback
    return None


def _near_bullet(block: dict[str, Any], neighbors: list[dict[str, Any]]) -> bool:
    p = block["provenance"]
    x, y, _, bottom = p["bbox"]
    height = bottom - y
    anchors = 0
    for other in neighbors:
        q = other["provenance"]
        if q["page_no"] == p["page_no"] and q["bbox"] and other["type"] == "paragraph":
            if re.match(r"^[•◦▪‣]\s+", other["text"] or ""):
                nx, ny, _, _ = q["bbox"]
                anchors += abs(nx - x) <= height and abs(ny - y) <= 4 * height
    return anchors >= 2


def verify_scan_text(
    unified: dict[str, Any], pdf_path: Path, progress: Callable[[str], None],
) -> dict[str, Any]:
    """Check numbered CJK headings and ambiguous markers in nearby bullet runs on raster pages."""
    blocks = unified["blocks"]
    pages = {p["page_no"]: p for p in unified["pages"]}
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        scanned = set()
        for pno, page in enumerate(doc, 1):
            textpage = page.get_textpage()
            try:
                if not textpage.get_text_bounded().strip():
                    scanned.add(pno)
            finally:
                textpage.close()

        crops = []
        page_cache = {}
        for i, block in enumerate(blocks):
            prov, text = block["provenance"], block["text"]
            pno, bbox = prov["page_no"], prov["bbox"]
            if pno not in scanned or not bbox or not text or "\n" in text or len(text) > 32:
                continue
            heading = block["type"] == "heading" and _NUMBERED_HEADING.match(text)
            bullet = (
                block["type"] == "paragraph"
                and not re.match(r"^[•◦▪‣]\s+", text)
                and _near_bullet(block, blocks[max(0, i-3):i+4])
            )
            if not heading and not bullet:
                continue
            page = pages[pno]
            x1, y1, x2, y2 = bbox
            pad = (y2-y1) * 0.25
            image = crop_block_image(doc, page_cache, pno, [x1-pad, y1, x2+pad, y2],
                                     page["width"], page["height"])
            if image is not None:
                crops.append((block, image))
    finally:
        doc.close()

    if not crops:
        return {}
    progress(f"Checking {len(crops)} scanned PDF headings/list markers against source crops...")
    model = _resolve_model()
    tracker = _UsageTracker(default_model=model)

    async def _verify() -> None:
        changed = {}
        try:
            cli = _create_gemini_client()
        except ValueError as exc:
            progress(f"Warning: PDF crop verification unavailable ({exc})")
            return
        try:
            for start in range(0, len(crops), 8):
                batch = crops[start:start + 8]
                try:
                    response = await _generate_with_retry_async(
                        cli, model=model, contents=[_PROMPT, *(image for _, image in batch)],
                        config=build_generate_config(model, thinking="low", response_mime_type="application/json",
                                                     response_schema=_Readbacks),
                        tracker=tracker,
                        on_retry=lambda attempt, total, exc, delay: progress(
                            f"Retrying PDF crop verification ({attempt}/{total}, {type(exc).__name__}, {delay:.1f}s)"
                        ),
                    )
                    readings = _Readbacks.model_validate_json(response.text).readings
                    if len(readings) != len(batch):
                        raise ValueError("crop/readback counts differ")
                except Exception as exc:
                    progress(f"Warning: PDF crop verification batch failed ({type(exc).__name__})")
                    continue
                for (block, _), readback in zip(batch, readings):
                    old = block["text"]
                    corrected = _accept_readback(old, readback, block["type"])
                    if corrected is None:
                        continue
                    if block["type"] == "heading":
                        changed[old] = corrected
                    block["text"] = corrected
                    progress(f"Corrected PDF OCR on page {block['provenance']['page_no']} ({block['id']})")
        finally:
            await cli.aio.aclose()
        if changed:
            for block in blocks:
                block["heading_path"] = [changed.get(text, text) for text in block["heading_path"]]

    _run_coro(_verify())
    return tracker.to_dict()
