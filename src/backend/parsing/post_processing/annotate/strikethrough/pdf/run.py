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
from backend.parsing.post_processing.utils import (
    _UsageTracker,
    _create_gemini_client,
    _env_float,
    _env_int,
    _run_coro,
)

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
    max_concurrency: int | None = None,
    max_retries: int | None = None,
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
    vision_failed = 0
    if vision_queue:
        eff_timeout = _env_float("ENRICH_STRIKE_TIMEOUT_SEC", 45.0, minimum=5.0)
        eff_retries = (
            _env_int("ENRICH_STRIKE_MAX_RETRIES", 2, minimum=0)
            if max_retries is None
            else max(0, max_retries)
        )
        if on_progress is not None:
            on_progress(
                "post",
                "annotate",
                f"Checking {len(vision_queue)} strikethrough candidate(s) via Gemini (timeout={eff_timeout:.0f}s, retries={eff_retries})...",
            )
        tracker = _UsageTracker(default_model=model or "")
        cache_stats = {"hits": 0}
        eff_concurrency = (
            _env_int("ENRICH_MAX_CONCURRENCY", 2, minimum=1)
            if max_concurrency is None
            else max(1, max_concurrency)
        )
        sem = asyncio.Semaphore(eff_concurrency)
        cli = _create_gemini_client(api_key)

        async def _run_one(blk: dict[str, Any], crop_img: Image.Image) -> tuple[bool, bool]:
            bid = blk.get("id") or "block"

            def _on_retry(attempt: int, total: int, exc: Exception, delay: float) -> None:
                if on_progress is not None:
                    on_progress(
                        "post",
                        "annotate",
                        f"Retrying strikethrough {bid} ({attempt}/{total}: {type(exc).__name__}, wait {delay:.1f}s)...",
                    )

            async with sem:
                try:
                    ok = await annotate_block_with_gemini_async(
                        cli,
                        pil_img=crop_img,
                        block=blk,
                        model=model,
                        max_retries=eff_retries,
                        timeout_sec=eff_timeout,
                        tracker=tracker,
                        cache_stats=cache_stats,
                        on_retry=_on_retry,
                    )
                    return (ok, False)
                except Exception as exc:
                    if on_progress is not None:
                        on_progress(
                            "post",
                            "annotate",
                            f"Warning: strikethrough check failed for {bid} ({type(exc).__name__}: {str(exc)[:120]})",
                        )
                    return (False, True)

        try:
            outcomes = await asyncio.gather(*(_run_one(b, im) for b, im in vision_queue))
            vision_annotated = sum(1 for ok, _ in outcomes if ok)
            vision_failed = sum(1 for _, err in outcomes if err)
        finally:
            await cli.aio.aclose()

        if on_progress is not None and vision_annotated == 0:
            fail_note = f", {vision_failed} failed" if vision_failed else ""
            cache_note = f", {cache_stats['hits']} cached" if cache_stats["hits"] else ""
            on_progress(
                "post",
                "annotate",
                f"Checked {len(vision_queue)} candidate block(s) via Gemini (0 struck{fail_note}{cache_note})",
            )

        if usage_out is not None:
            usage_out.update(tracker.to_dict())
            usage_out["cache_hits"] = cache_stats["hits"]

    return {
        "scanned": scanned,
        "direct_wrapped": direct_wrapped,
        "vision_annotated": vision_annotated,
    }


def annotate_pdf_strikethrough(doc: dict[str, Any], pdf_path: str | Path, **kwargs: Any) -> dict[str, int]:
    """Sync wrapper for `annotate_pdf_strikethrough_async`."""
    return _run_coro(annotate_pdf_strikethrough_async(doc, pdf_path, **kwargs))
