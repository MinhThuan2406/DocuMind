"""Read back high-risk PaddleOCR labels and degraded raster CJK text from source PDF crops."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel

from backend.parsing.post_processing.annotate.strikethrough.pdf.vision import crop_block_image
from backend.parsing.post_processing.router import resolve_model_pool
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
_CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_PROMPT = (
    "Transcribe the visible text in each crop, in image order, into readings. "
    "Copy the original script, punctuation, and leading bullets exactly. A solid round list "
    "bullet is •, not a hyphen. Do not infer missing characters, translate, describe, or correct "
    "the source. Return an empty string for a crop you cannot read."
)
_RASTER_CJK_PROMPT = (
    "Transcribe the visible text in each scanned crop, in image order, into readings. "
    "Copy the exact original Japanese/Chinese script, punctuation, numbers, and units verbatim "
    "(pay close attention to visually similar kanji/units such as 件 vs 円 and 持続 vs 特別). "
    "Join wrapped lines of the same crop with no invented text, and do not translate or summarize. "
    "Return an empty string for a crop you cannot read."
)


class _Readbacks(BaseModel):
    readings: list[str]


def _resolve_digit_verify_model() -> str:
    """Prefer a non-lite Flash model from the configured pool for isolated degraded-digit checks."""
    for m in resolve_model_pool():
        ml = m.lower()
        if "flash" in ml and "lite" not in ml:
            return m
    return _resolve_model()


def _compact_cjk(text: str) -> str:
    return re.sub(r"[\s\u3000]+", "", unicodedata.normalize("NFKC", (text or "").strip()))


def _accept_readback(original: str, readback: str, block_type: str, *, confirmation: str = "") -> str | None:
    readback = readback.strip()
    if not readback or "\n" in readback or readback == original:
        return None
    if block_type == "paragraph":
        if _BULLET.match(readback) and _BULLET.sub("", readback) == _BULLET.sub("", original):
            return readback
        return None
    if readback == confirmation.strip() and _NUMBERED_HEADING.match(readback) and re.findall(r"\d+", original) == re.findall(r"\d+", readback):
        if abs(len(readback) - len(original)) <= 4:
            return readback
    return None


def _accept_raster_cjk_readback(original: str, readback: str, *, confirmation: str = "") -> str | None:
    """Accept a confirmed VLM readback for a degraded raster CJK paragraph/heading block."""
    r1 = re.sub(r"\s+", " ", (readback or "").replace("\r\n", "\n")).strip()
    r2 = re.sub(r"\s+", " ", (confirmation or "").replace("\r\n", "\n")).strip()
    orig_clean = re.sub(r"\s+", " ", (original or "").replace("\r\n", "\n")).strip()
    if not r1 or not r2 or r2 == orig_clean:
        return None
    c1, c2, co = _compact_cjk(r1), _compact_cjk(r2), _compact_cjk(orig_clean)
    if not c1 or not c2 or c2 == co:
        return None
    if re.findall(r"\d[\d,.]*", c1) != re.findall(r"\d[\d,.]*", c2):
        return None
    if c1 != c2 and SequenceMatcher(None, c1, c2).ratio() < 0.88:
        return None
    if not (0.5 <= len(c2) / max(1, len(co)) <= 1.85):
        return None
    sim = SequenceMatcher(None, co, c2).ratio()
    if sim < 0.35:
        return None
    return r2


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


def _crop_high_res_fitz(
    fitz_doc: Any,
    page_no: int,
    bbox: list[float] | tuple[float, ...],
    page_w: float | None,
    page_h: float | None,
    *,
    scale: float = 4.0,
    pad_x_frac: float = 0.25,
    pad_y_frac: float = 0.15,
) -> Image.Image | None:
    """Render just the padded block region directly at high DPI via PyMuPDF."""
    if fitz_doc is None or not bbox or len(bbox) != 4:
        return None
    page_idx = page_no - 1
    if page_idx < 0 or page_idx >= len(fitz_doc):
        return None
    import pymupdf

    page = fitz_doc[page_idx]
    rect = page.rect
    sx = float(rect.width) / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = float(rect.height) / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bh = max(4.0, y2 - y1)
    pad_x = max(4.0, bh * pad_x_frac)
    pad_y = max(3.0, bh * pad_y_frac)
    clip = pymupdf.Rect(
        max(0.0, (x1 - pad_x) * sx),
        max(0.0, (y1 - pad_y) * sy),
        min(float(rect.width), (x2 + pad_x) * sx),
        min(float(rect.height), (y2 + pad_y) * sy),
    )
    if clip.is_empty or clip.width <= 1 or clip.height <= 1:
        return None
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _median_luma(gray: Image.Image) -> int:
    hist = gray.histogram()
    half = sum(hist) // 2
    acc = 0
    for val, cnt in enumerate(hist):
        acc += cnt
        if acc >= half:
            return val
    return 128


def _enhance_crop(image: Image.Image, *, upscale: int = 2) -> Image.Image:
    """Produce a crisp high-resolution crop, auto-inverting light-text-on-dark banners."""
    gray = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=2)
    if _median_luma(gray) < 128:
        inv = ImageOps.autocontrast(ImageOps.invert(gray), cutoff=2)
        if upscale > 1 and inv.width * upscale <= 1400:
            inv = inv.resize((inv.width * upscale, inv.height * upscale), Image.Resampling.LANCZOS)
        return inv.filter(ImageFilter.SHARPEN).convert("RGB")
    rgb = image.convert("RGB")
    if upscale > 1 and rgb.width * upscale <= 800:
        rgb = rgb.resize((rgb.width * upscale, rgb.height * upscale), Image.Resampling.LANCZOS)
    return rgb


def _page_has_kana(blocks: list[dict[str, Any]], page_no: int) -> bool:
    for b in blocks:
        if b["provenance"]["page_no"] == page_no and re.search(r"[\u3040-\u30ff]", b.get("text") or ""):
            return True
    return False


def _heading_context_hint(
    block_idx: int,
    blocks: list[dict[str, Any]],
    *,
    exclude_ids: set[str] | None = None,
    include_peers: bool = True,
) -> str:
    """Collect safe page context (without leaking target OCR text) to aid script/kanji disambiguation."""
    pno = blocks[block_idx]["provenance"]["page_no"]
    excluded = exclude_ids or {blocks[block_idx]["id"]}
    parts: list[str] = []
    if _page_has_kana(blocks, pno):
        parts.append("Page script: Japanese")
    if include_peers:
        numbered_peers: list[str] = []
        other_peers: list[str] = []
        for j, b in enumerate(blocks):
            if b["id"] in excluded or b["provenance"]["page_no"] != pno or b["type"] != "heading":
                continue
            t = (b.get("text") or "").strip()
            if not t:
                continue
            if _NUMBERED_HEADING.match(t):
                numbered_peers.append(t)
            else:
                other_peers.append(t)
        peer_headings = (numbered_peers + other_peers)[:6]
        if peer_headings:
            parts.append("Other headings on same page: " + " | ".join(peer_headings))
    for b in blocks[block_idx + 1 : block_idx + 4]:
        if b["provenance"]["page_no"] != pno:
            break
        if b["type"] == "paragraph" and (b.get("text") or "").strip():
            parts.append(f"Following paragraph start: {b['text'].strip()[:80]}")
            break
    return "; ".join(parts)


def verify_scan_text(
    unified: dict[str, Any],
    pdf_path: Path,
    progress: Callable[[str], None],
    *,
    source_is_raster: bool = False,
) -> dict[str, Any]:
    """Check numbered CJK headings, nearby bullet markers, and (for raster images) noisy CJK text."""
    blocks = unified["blocks"]
    pages = {p["page_no"]: p for p in unified["pages"]}
    doc = pdfium.PdfDocument(str(pdf_path))
    fitz_doc = None
    try:
        import pymupdf

        fitz_doc = pymupdf.open(str(pdf_path))
    except Exception:
        fitz_doc = None

    crops: list[tuple[int, dict[str, Any], Image.Image]] = []
    raster_crops: list[tuple[dict[str, Any], Image.Image]] = []
    try:
        scanned = set()
        for pno, page in enumerate(doc, 1):
            textpage = page.get_textpage()
            try:
                if not textpage.get_text_bounded().strip():
                    scanned.add(pno)
            finally:
                textpage.close()

        page_cache: dict[int, Image.Image] = {}
        queued_ids: set[str] = set()
        for i, block in enumerate(blocks):
            prov, text = block["provenance"], block["text"]
            pno, bbox = prov["page_no"], prov["bbox"]
            if pno not in scanned or not bbox or not text:
                continue
            page = pages[pno]
            is_short_single = "\n" not in text and len(text) <= 32
            heading = is_short_single and block["type"] == "heading" and bool(_NUMBERED_HEADING.match(text))
            bullet = (
                is_short_single
                and block["type"] == "paragraph"
                and not re.match(r"^[•◦▪‣]\s+", text)
                and _near_bullet(block, blocks[max(0, i - 3) : i + 4])
            )
            if heading or bullet:
                image = _crop_high_res_fitz(
                    fitz_doc, pno, bbox, page["width"], page["height"],
                    scale=4.0 if heading else 3.0, pad_x_frac=0.35 if heading else 0.25, pad_y_frac=0.2,
                )
                if image is None:
                    x1, y1, x2, y2 = bbox
                    pad = (y2 - y1) * 0.25
                    image = crop_block_image(doc, page_cache, pno, [x1 - pad, y1, x2 + pad, y2],
                                             page["width"], page["height"])
                if image is not None:
                    crops.append((i, block, image))
                    queued_ids.add(block["id"])

        if source_is_raster:
            for block in blocks:
                if block["id"] in queued_ids or len(raster_crops) >= 32:
                    continue
                prov, text = block["provenance"], block.get("text") or ""
                pno, bbox = prov["page_no"], prov["bbox"]
                if pno not in scanned or not bbox or not text or "$" in text:
                    continue
                if block["type"] not in ("paragraph", "heading", "caption"):
                    continue
                if len(text) > 200 or len(_CJK_CHAR.findall(text)) < 4:
                    continue
                page = pages[pno]
                image = _crop_high_res_fitz(
                    fitz_doc, pno, bbox, page["width"], page["height"],
                    scale=4.0, pad_x_frac=0.22, pad_y_frac=0.12,
                )
                if image is None:
                    x1, y1, x2, y2 = bbox
                    pad = max(6.0, (y2 - y1) * 0.3)
                    image = crop_block_image(doc, page_cache, pno, [x1 - pad, y1 - pad * 0.5, x2 + pad, y2 + pad * 0.5],
                                             page["width"], page["height"])
                if image is not None:
                    raster_crops.append((block, image))
    finally:
        doc.close()
        if fitz_doc is not None:
            fitz_doc.close()

    if not crops and not raster_crops:
        return {}
    total_checks = len(crops) + len(raster_crops)
    progress(f"Checking {total_checks} scanned PDF headings/list markers/CJK crops against source...")
    model = _resolve_model()
    tracker = _UsageTracker(default_model=model)

    async def _verify() -> None:
        changed: dict[str, str] = {}
        try:
            cli = _create_gemini_client()
        except ValueError as exc:
            progress(f"Warning: PDF crop verification unavailable ({exc})")
            return
        try:
            async def read(
                images: list[Image.Image],
                prompt: str,
                *,
                thinking: str = "low",
                use_model: str | None = None,
            ) -> list[str]:
                m = use_model or model
                response = await _generate_with_retry_async(
                    cli, model=m, contents=[prompt, *images],
                    config=build_generate_config(
                        m,
                        thinking=thinking,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_Readbacks,
                    ),
                    tracker=tracker,
                    on_retry=lambda attempt, total, exc, delay: progress(
                        f"Retrying PDF crop verification ({attempt}/{total}, {type(exc).__name__}, {delay:.1f}s)"
                    ),
                )
                readings = _Readbacks.model_validate_json(response.text).readings
                if len(readings) != len(images):
                    if len(images) > 1:
                        out_single: list[str] = []
                        for img in images:
                            out_single.extend(await read([img], prompt, thinking=thinking, use_model=m))
                        return out_single
                    raise ValueError("crop/readback counts differ")
                return readings

            for start in range(0, len(crops), 8):
                batch = crops[start : start + 8]
                # Pre-enhance dark-background heading banners so light-on-dark kanji are legible on pass 1
                pass1_imgs = [
                    _enhance_crop(image, upscale=2) if block["type"] == "heading" else image
                    for _, block, image in batch
                ]
                # Pass 1 never leaks other batch headings (which may themselves be OCR-corrupted)
                hints = [
                    f"Crop {idx}: {_heading_context_hint(bidx, blocks, include_peers=False)}"
                    for idx, (bidx, block, _) in enumerate(batch, 1)
                    if block["type"] == "heading"
                ]
                pass1_prompt = _PROMPT
                if hints:
                    pass1_prompt += (
                        " Page context (use ONLY to confirm script/language, never invent text): "
                        + " || ".join(hints)
                    )
                try:
                    readings = await read(pass1_imgs, pass1_prompt)
                except Exception as exc:
                    progress(f"Warning: PDF crop verification batch failed ({type(exc).__name__})")
                    continue
                headings = [
                    (bidx, block, image)
                    for (bidx, block, image), reading in zip(batch, readings)
                    if block["type"] == "heading" and reading.strip() and reading.strip() != block["text"]
                ]
                confirmed: dict[str, str] = {}
                if headings:
                    try:
                        changed_ids = {block["id"] for _, block, _ in headings}
                        h_hints = [
                            f"Crop {idx}: {_heading_context_hint(bidx, blocks, exclude_ids=changed_ids, include_peers=True)}"
                            for idx, (bidx, _, _) in enumerate(headings, 1)
                        ]
                        h_prompt = (
                            _PROMPT
                            + " Page context (use ONLY to confirm Japanese vs Chinese script and academic section heading): "
                            + " || ".join(h_hints)
                        )
                        second = await read(
                            [_enhance_crop(image, upscale=2) for _, _, image in headings],
                            h_prompt,
                            thinking="medium",
                        )
                        confirmed = {block["id"]: value for (_, block, _), value in zip(headings, second)}
                        first_reads = {block["id"]: value for (_, block, _), value in zip(batch, readings)}
                        disputed = [
                            (bidx, block, image)
                            for bidx, block, image in headings
                            if confirmed[block["id"]].strip() != first_reads[block["id"]].strip()
                        ]
                        if disputed:
                            d_hints = [
                                f"Crop {idx}: {_heading_context_hint(bidx, blocks, exclude_ids=changed_ids, include_peers=True)}"
                                for idx, (bidx, _, _) in enumerate(disputed, 1)
                            ]
                            d_prompt = (
                                _PROMPT
                                + " Page context (use ONLY to confirm Japanese vs Chinese script and academic section heading): "
                                + " || ".join(d_hints)
                            )
                            third = await read(
                                [_enhance_crop(image, upscale=2) for _, _, image in disputed],
                                d_prompt,
                                thinking="low",
                            )
                            for (_, block, _), value in zip(disputed, third):
                                bid = block["id"]
                                if value.strip() == confirmed[bid].strip():
                                    first_reads[bid] = value
                                elif value.strip() == first_reads[bid].strip():
                                    confirmed[bid] = value
                            readings = [first_reads[block["id"]] for _, block, _ in batch]
                    except Exception as exc:
                        progress(f"Warning: independent PDF heading read failed ({type(exc).__name__})")
                for (_, block, _), readback in zip(batch, readings):
                    old = block["text"]
                    confirmation = confirmed.get(block["id"], "")
                    corrected = _accept_readback(old, readback, block["type"], confirmation=confirmation)
                    if corrected is None:
                        if block["type"] == "heading" and readback.strip() and readback.strip() != old:
                            progress(f"Warning: PDF heading readback not confirmed for {block['id']}")
                        continue
                    if block["type"] == "heading":
                        changed[old] = corrected
                    block["text"] = corrected
                    progress(f"Corrected PDF OCR on page {block['provenance']['page_no']} ({block['id']})")

            for start in range(0, len(raster_crops), 8):
                batch = raster_crops[start : start + 8]
                try:
                    readings = await read(
                        [_enhance_crop(image, upscale=2) for _, image in batch],
                        _RASTER_CJK_PROMPT,
                        thinking="low",
                    )
                except Exception as exc:
                    progress(f"Warning: raster CJK verification batch failed ({type(exc).__name__})")
                    continue
                candidates = [
                    (block, image, reading)
                    for (block, image), reading in zip(batch, readings)
                    if reading.strip() and _compact_cjk(reading) != _compact_cjk(block["text"])
                ]
                if not candidates:
                    continue
                try:
                    second: list[str] = []
                    # Verify candidates whose numbers changed in isolation to prevent cross-crop digit bleed
                    batched_idxs: list[int] = []
                    batched_imgs: list[Image.Image] = []
                    results_map: dict[int, str] = {}
                    for idx, (block, image, r1) in enumerate(candidates):
                        orig_nums = re.findall(r"\d[\d,.]*", _compact_cjk(block["text"]))
                        r1_nums = re.findall(r"\d[\d,.]*", _compact_cjk(r1))
                        if orig_nums != r1_nums:
                            digit_model = _resolve_digit_verify_model()
                            iso_prompt = _RASTER_CJK_PROMPT + " Inspect each digit carefully (e.g. 4 vs 1, 2 vs 5)."
                            iso_r1 = (await read(
                                [image],
                                iso_prompt,
                                thinking="low",
                                use_model=digit_model,
                            ))[0]
                            iso_r2 = (await read(
                                [image],
                                iso_prompt,
                                thinking="medium",
                                use_model=digit_model,
                            ))[0]
                            candidates[idx] = (block, image, iso_r1)
                            results_map[idx] = iso_r2
                        else:
                            batched_idxs.append(idx)
                            batched_imgs.append(_enhance_crop(image, upscale=2))
                    if batched_imgs:
                        batched_res = await read(
                            batched_imgs,
                            _RASTER_CJK_PROMPT + " Double-check every kanji, katakana, digit, and unit carefully.",
                            thinking="medium",
                        )
                        for b_i, val in zip(batched_idxs, batched_res):
                            results_map[b_i] = val
                    second = [results_map[i] for i in range(len(candidates))]
                except Exception as exc:
                    progress(f"Warning: raster CJK confirmation batch failed ({type(exc).__name__})")
                    continue
                disputed_r = [
                    (idx, block, image, r1, r2)
                    for idx, ((block, image, r1), r2) in enumerate(zip(candidates, second))
                    if _accept_raster_cjk_readback(block["text"], r1, confirmation=r2) is None
                ]
                resolved_pairs = [(r1, r2) for (_, _, r1), r2 in zip(candidates, second)]
                if disputed_r:
                    try:
                        third = await read(
                            [image for _, _, image, _, _ in disputed_r],
                            _RASTER_CJK_PROMPT + " Re-read carefully from the original color crop, checking every digit and unit.",
                            thinking="medium",
                        )
                        for (idx, block, _, r1, r2), r3 in zip(disputed_r, third):
                            if _accept_raster_cjk_readback(block["text"], r3, confirmation=r2) is not None:
                                resolved_pairs[idx] = (r3, r2)
                            elif _accept_raster_cjk_readback(block["text"], r1, confirmation=r3) is not None:
                                resolved_pairs[idx] = (r1, r3)
                    except Exception as exc:
                        progress(f"Warning: raster CJK tie-break batch failed ({type(exc).__name__})")
                for (block, _, _), (r1, r2) in zip(candidates, resolved_pairs):
                    old = block["text"]
                    corrected = _accept_raster_cjk_readback(old, r1, confirmation=r2)
                    if corrected is None:
                        continue
                    if block["type"] == "heading":
                        changed[old] = corrected
                    block["text"] = corrected
                    progress(f"Corrected raster OCR on page {block['provenance']['page_no']} ({block['id']})")
        finally:
            await cli.aio.aclose()
        if changed:
            for block in blocks:
                block["heading_path"] = [changed.get(text, text) for text in block["heading_path"]]

    _run_coro(_verify())
    return tracker.to_dict()
