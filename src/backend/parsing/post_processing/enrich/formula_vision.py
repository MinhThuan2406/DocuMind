"""[EXPERIMENTAL] Vision-grounded formula verification & OCR repair.

Crops each `formula` block from the rendered PDF page (via `provenance.page_no` and
`provenance.bbox`) and asks Gemini to verify/fix the draft LaTeX against the image
before generating the RAG description.

To disable without code changes: set `ENRICH_FORMULA_VISION=0` in `.env`.
To remove completely: delete this file and the `formula_vision` call in `run.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.parsing.post_processing.enrich.utils import _UsageTracker, _resolve_model, _thinking_cfg

FORMULA_VISION_PROMPT = (
    "You are a mathematical OCR verification and document understanding assistant.\n"
    "You are given:\n"
    "1) A cropped image of a mathematical/domain formula (visual ground truth).\n"
    "2) A draft LaTeX string produced by an upstream OCR engine (which may contain errors).\n"
    "3) Optional document context.\n\n"
    "Tasks:\n"
    "- Carefully compare the draft LaTeX against the formula image and output the exact, clean `latex` "
    "(pure LaTeX, NO surrounding `$` or `$$`).\n"
    "- Fix OCR mistakes such as split/garbled Greek letters or words (e.g. `\\lambda inbda` -> `\\lambda`, "
    "`\\operatorname{sig}ma` -> `\\sigma`, `t h e t a` -> `\\theta` or `theta` matching the visual style).\n"
    "- CRITICAL: If you see an empty dotted placeholder box (e.g. `⬚` in Word OMath above/left of a radical `√` "
    "or in an empty subscript/superscript slot), IGNORE that empty placeholder — do NOT hallucinate a digit or letter "
    "(e.g. do NOT turn an empty radical degree box into `\\sqrt[4]{...}`; use `\\sqrt{...}`).\n"
    "- Write `description`: a concise 1-2 sentence factual description explaining what the formula computes and its key variables/meaning "
    "in the EXACT same language as the document context (or English if no context language is evident)."
)


class FormulaVisionResult(BaseModel):
    latex: str = Field(description="Verified and corrected pure LaTeX expression without surrounding `$` or `$$`")
    description: str = Field(description="Concise 1-2 sentence explanation of the formula and its key variables")


def is_enabled() -> bool:
    return os.getenv("ENRICH_FORMULA_VISION", "1").strip().lower() not in ("0", "false", "no", "off")


def _find_pdf_path(doc_dir: Path, doc: dict[str, Any]) -> Path | None:
    doc_id = (doc.get("document") or {}).get("doc_id")
    if doc_id:
        candidate = doc_dir / f"{doc_id}.pdf"
        if candidate.is_file():
            return candidate
    pdfs = sorted(doc_dir.glob("*.pdf"))
    return pdfs[0] if pdfs else None


def _load_page_image(
    doc_dir: Path,
    doc: dict[str, Any],
    page_no: int,
    page_cache: dict[int, Image.Image],
) -> Image.Image | None:
    if page_no in page_cache:
        return page_cache[page_no]

    # Prefer pre-rendered page image in `_pages/` if present
    pages_dir = doc_dir / "_pages"
    if pages_dir.is_dir():
        matches = sorted(pages_dir.glob(f"p{page_no:04d}_*.png"))
        if matches:
            img = Image.open(matches[0]).convert("RGB")
            page_cache[page_no] = img
            return img

    # Otherwise render the page directly from the PDF in `doc_dir`
    pdf_path = _find_pdf_path(doc_dir, doc)
    if pdf_path is None:
        return None
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        idx = page_no - 1
        if idx < 0 or idx >= len(pdf):
            return None
        img = pdf[idx].render(scale=2.5).to_pil().convert("RGB")
        page_cache[page_no] = img
        return img
    finally:
        pdf.close()


def crop_formula_image(
    doc_dir: Path,
    doc: dict[str, Any],
    blk: dict[str, Any],
    page_cache: dict[int, Image.Image],
) -> Image.Image | None:
    """Crop the formula region from its source page image using `provenance.bbox`."""
    prov = blk.get("provenance") or {}
    page_no = prov.get("page_no")
    bbox = prov.get("bbox")
    if not isinstance(page_no, int) or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None

    page_img = _load_page_image(doc_dir, doc, page_no, page_cache)
    if page_img is None:
        return None

    page_w = page_h = None
    for p in doc.get("pages") or []:
        if p.get("page_no") == page_no:
            page_w, page_h = p.get("width"), p.get("height")
            break

    iw, ih = page_img.size
    sx = iw / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = ih / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x1, y1, x2, y2 = [float(v) for v in bbox]
    pad = 12
    left = max(0, int(x1 * sx) - pad)
    top = max(0, int(y1 * sy) - pad)
    right = min(iw, int(x2 * sx) + pad)
    bottom = min(ih, int(y2 * sy) + pad)
    if right <= left or bottom <= top:
        return None
    return page_img.crop((left, top, right, bottom))


async def verify_formula_with_vision_async(
    cli: genai.Client,
    *,
    pil_img: Image.Image,
    draft_latex: str,
    context: str = "",
    model: str | None = None,
    max_retries: int = 2,
    tracker: _UsageTracker | None = None,
) -> tuple[str, dict[str, Any]]:
    """Verify/repair `draft_latex` against `pil_img` and return `(fixed_latex, enrichment_dict)`."""
    from backend.parsing.post_processing.enrich.run import _generate_with_retry_async

    target_model = _resolve_model(model)
    contents: list[Any] = [FORMULA_VISION_PROMPT]
    if context:
        contents.append(f"Document context: {context}")
    contents.append(f"Draft OCR LaTeX:\n{draft_latex.strip()}")
    contents.append(pil_img)

    resp = await _generate_with_retry_async(
        cli,
        model=target_model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FormulaVisionResult,
            temperature=0.0,
            thinking_config=_thinking_cfg("low"),
        ),
        max_retries=max_retries,
        tracker=tracker,
    )
    parsed = FormulaVisionResult.model_validate_json(resp.text)
    fixed_latex = parsed.latex.strip().strip("$").strip()
    return fixed_latex, {"description": parsed.description.strip()}

