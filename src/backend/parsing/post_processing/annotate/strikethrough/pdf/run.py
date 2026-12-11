"""Orchestrator for PDF strikethrough detection & annotation (PyMuPDF -> OpenCV -> Gemini)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf
import pypdfium2 as pdfium
from google import genai
from PIL import Image

from backend.parsing.post_processing.annotate.strikethrough.pdf.vector import (
    PageVectorData,
    extract_page_vector_data,
    inspect_block_vector,
    paddle_bbox_to_pdf_rect,
    wrap_struck_spans_in_text,
)
from backend.parsing.post_processing.annotate.strikethrough.pdf.vision import (
    annotate_block_with_gemini_async,
    crop_block_image,
    has_strike_cv,
)
from backend.parsing.post_processing.utils import _UsageTracker, _resolve_api_key, _run_coro

STRIKE_TARGET_TYPES = {"heading", "paragraph", "list", "table", "caption", "footnote", "code", "formula"}


def _apply_direct_wrap(block: dict[str, Any], struck_phrases: list[str]) -> bool:
    btype = block.get("type", "paragraph")
    if btype == "list":
        payload = block.get("payload") or {}
        changed = False
        for it in payload.get("items") or []:
            if isinstance(it, dict) and it.get("text"):
                new_t = wrap_struck_spans_in_text(it["text"], struck_phrases)
                if new_t != it["text"]:
                    it["text"] = new_t
                    changed = True
        return changed
    old_t = block.get("text") or ""
    new_t = wrap_struck_spans_in_text(old_t, struck_phrases)
    if new_t != old_t:
        block["text"] = new_t
        return True
    return False


async def annotate_pdf_strikethrough_async(
    doc: dict[str, Any],
    pdf_path: str | Path,
    *,
    blocks_override: list[dict[str, Any]] | None = None,
    pages_override: list[dict[str, Any]] | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_concurrency: int = 8,
    max_retries: int = 2,
    on_progress: Callable[[str, str, str], None] | None = None,
    usage_out: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Detect and annotate struck-through blocks in `doc` backed by `pdf_path`."""
    pdf_p = Path(pdf_path).resolve()
    if not pdf_p.exists():
        return {"scanned": 0, "direct_wrapped": 0, "vision_annotated": 0}

    pages_src = pages_override if pages_override is not None else (doc.get("pages") or [])
    pages_by_no = {
        p["page_no"]: (p.get("width"), p.get("height"))
        for p in pages_src
        if isinstance(p, dict) and p.get("page_no") is not None
    }

    fitz_doc = pymupdf.open(str(pdf_p))
    pdfium_doc = pdfium.PdfDocument(str(pdf_p))
    vector_cache: dict[int, PageVectorData] = {}
    img_cache: dict[int, Image.Image] = {}

    scanned = 0
    direct_wrapped = 0
    vision_queue: list[tuple[dict[str, Any], Image.Image]] = []

    target_blocks = blocks_override if blocks_override is not None else (doc.get("blocks") or [])
    try:
        for blk in target_blocks:
            if not blk.get("include_in_markdown", True):
                continue
            btype = blk.get("type", "")
            if btype not in STRIKE_TARGET_TYPES:
                continue
            prov = blk.get("provenance") or {}
            page_no = prov.get("page_no")
            bbox = prov.get("bbox")
            if not page_no or not bbox or len(bbox) != 4:
                continue
            if page_no < 1 or page_no > len(fitz_doc):
                continue

            scanned += 1
            if page_no not in vector_cache:
                vector_cache[page_no] = extract_page_vector_data(fitz_doc[page_no - 1])
            pdata = vector_cache[page_no]
            page_w, page_h = pages_by_no.get(page_no, (pdata.pdf_w, pdata.pdf_h))
            pdf_rect = paddle_bbox_to_pdf_rect(bbox, page_w, page_h, pdata.pdf_w, pdata.pdf_h)
            if pdf_rect is None:
                continue

            res = inspect_block_vector(pdata, pdf_rect, btype)
            if res.route == "clean":
                continue
            if res.route == "direct_wrap":
                if _apply_direct_wrap(blk, res.struck_phrases):
                    direct_wrapped += 1
                    continue
                # Vector detector confirmed strike line(s) on PDF, but PyMuPDF text differed
                # from OCR text (e.g. Unicode math italics / inline formula) -> escalate to Gemini vision.

            crop = crop_block_image(pdfium_doc, img_cache, page_no, bbox, page_w, page_h)
            if crop is None:
                continue
            if res.route == "vision_scan" and not has_strike_cv(crop, btype=btype):
                continue
            vision_queue.append((blk, crop))
    finally:
        fitz_doc.close()
        pdfium_doc.close()

    vision_annotated = 0
    if vision_queue:
        if on_progress is not None:
            on_progress("post", "annotate", f"Annotating {len(vision_queue)} struck block(s) via Gemini...")
        tracker = _UsageTracker(default_model=model or "")
        sem = asyncio.Semaphore(max(1, max_concurrency))
        cli = genai.Client(api_key=_resolve_api_key(api_key), http_options={"api_version": "v1beta"})

        async def _run_one(blk: dict[str, Any], crop_img: Image.Image) -> bool:
            async with sem:
                return await annotate_block_with_gemini_async(
                    cli,
                    pil_img=crop_img,
                    block=blk,
                    model=model,
                    max_retries=max_retries,
                    tracker=tracker,
                )

        try:
            outcomes = await asyncio.gather(*(_run_one(b, im) for b, im in vision_queue))
            vision_annotated = sum(1 for ok in outcomes if ok)
        finally:
            await cli.aio.aclose()

        if usage_out is not None:
            usage_out.update(tracker.to_dict())

    return {
        "scanned": scanned,
        "direct_wrapped": direct_wrapped,
        "vision_annotated": vision_annotated,
    }


def annotate_pdf_strikethrough(doc: dict[str, Any], pdf_path: str | Path, **kwargs: Any) -> dict[str, int]:
    """Sync wrapper for `annotate_pdf_strikethrough_async`."""
    return _run_coro(annotate_pdf_strikethrough_async(doc, pdf_path, **kwargs))
