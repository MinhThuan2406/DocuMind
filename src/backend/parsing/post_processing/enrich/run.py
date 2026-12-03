"""Async Gemini 3 VLM enrichment runner for Unified Document JSON (`post/enrich`)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import types
from PIL import Image

from backend.parsing.post_processing.enrich.prompts import (
    IMAGE_STEP1_ANALYSIS_PROMPT,
    IMAGE_STEP2_JSON_PROMPT,
    IMAGE_STEP2_XML_PROMPT,
    IMAGE_STEP3_JSON_REPAIR_PROMPT,
    IMAGE_STEP3_XML_REPAIR_PROMPT,
    TEXT_TABLE_PROMPT,
)
from backend.parsing.post_processing.enrich.schema import Analysis, ImageEnrichment, TableEnrichment
from backend.parsing.post_processing.enrich.utils import json_to_mermaid, xml_to_json
from backend.parsing.post_processing.enrich.validate import extract_xml, validate_json, validate_xml

_T = TypeVar("_T")

# USD per 1M tokens: (input_per_1m, output_and_thinking_per_1m)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}


class _UsageTracker:
    def __init__(self, default_model: str = "") -> None:
        self.model = default_model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0
        self.cost_usd = 0.0

    def add(self, resp: Any, model: str) -> None:
        self.calls += 1
        if model:
            self.model = model
        um = getattr(resp, "usage_metadata", None)
        if um is None:
            return
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        thk_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.thinking_tokens += thk_tok
        in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
        self.cost_usd += (in_tok * in_rate + (out_tok + thk_tok) * out_rate) / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.input_tokens + self.output_tokens + self.thinking_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


def _resolve_model(model: str | None = None) -> str:
    target = (model or os.getenv("GEMINI_MODEL", "")).strip()
    if not target:
        raise ValueError("Missing `GEMINI_MODEL` in environment or `model` argument.")
    return target


def _resolve_api_key(api_key: str | None = None) -> str:
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Missing `GEMINI_API_KEY` in environment or `api_key` argument.")
    return key


def _thinking_cfg(level: str | None) -> types.ThinkingConfig | None:
    return types.ThinkingConfig(thinking_level=level) if level else None


def _run_coro(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine safely from sync code (works in CLI, FastAPI worker threads, and Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _generate_with_retry_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
    max_retries: int = 2,
    tracker: _UsageTracker | None = None,
):
    """Call `cli.aio.models.generate_content` with exponential backoff on transient API errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await cli.aio.models.generate_content(model=model, contents=contents, config=config)
            if tracker is not None:
                tracker.add(resp, model)
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(1.5 * (2**attempt))
    raise last_exc  # type: ignore[misc]


async def enrich_table_async(
    table_content: str,
    *,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int = 2,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Generate a concise factual description for a table (HTML or Markdown) asynchronously."""
    owns_client = client is None
    cli = client or genai.Client(api_key=_resolve_api_key(api_key))
    try:
        target_model = _resolve_model(model)
        contents = [TEXT_TABLE_PROMPT]
        if context:
            contents.append(f"Document context: {context}")
        contents.append(table_content)

        resp = await _generate_with_retry_async(
            cli,
            model=target_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TableEnrichment,
                temperature=0.0,
                thinking_config=_thinking_cfg(thinking),
            ),
            max_retries=max_retries,
            tracker=tracker,
        )
        return TableEnrichment.model_validate_json(resp.text).model_dump()
    finally:
        if owns_client:
            await cli.aio.aclose()


async def _run_step2_json_async(
    cli: genai.Client,
    model: str,
    thinking: str | None,
    step1_json: str,
    ctx_part: str,
    pil_img: Image.Image,
    max_repairs: int,
    max_retries: int,
    tracker: _UsageTracker | None = None,
) -> ImageEnrichment:
    s2_contents = [IMAGE_STEP2_JSON_PROMPT]
    if ctx_part:
        s2_contents.append(ctx_part)
    s2_contents.extend([f"Step 1 JSON description:\n{step1_json}", pil_img])
    s2_cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ImageEnrichment,
        temperature=0.0,
        thinking_config=_thinking_cfg(thinking),
    )
    r2 = await _generate_with_retry_async(cli, model=model, contents=s2_contents, config=s2_cfg, max_retries=max_retries, tracker=tracker)
    out = ImageEnrichment.model_validate_json(r2.text)

    for _ in range(max(0, max_repairs)):
        issues = validate_json(out)
        if not issues:
            break
        r3 = await _generate_with_retry_async(
            cli,
            model=model,
            contents=[
                IMAGE_STEP3_JSON_REPAIR_PROMPT,
                "Validation errors:\n- " + "\n- ".join(issues),
                f"Previous JSON:\n{out.model_dump_json(indent=2)}",
                pil_img,
            ],
            config=s2_cfg,
            max_retries=max_retries,
            tracker=tracker,
        )
        out = ImageEnrichment.model_validate_json(r3.text)
    return out


async def enrich_image_async(
    image: str | Path | Image.Image,
    *,
    context: str = "",
    model: str | None = None,
    step1_model: str | None = None,
    step2_model: str | None = None,
    step1_thinking: str | None = "medium",
    step2_thinking: str | None = "low",
    max_repairs: int = 1,
    max_retries: int = 2,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Run Step 1 Analysis & Routing, then dispatch to the matching branch asynchronously."""
    owns_client = client is None
    cli = client or genai.Client(api_key=_resolve_api_key(api_key))
    try:
        pil_img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        ctx_part = f"Document context (heading/caption/OCR): {context}" if context else ""
        m1 = _resolve_model(step1_model or model)
        m2 = _resolve_model(step2_model or model)

        # Step 1: Detailed structural analysis & routing
        s1_contents = [IMAGE_STEP1_ANALYSIS_PROMPT, ctx_part, pil_img] if ctx_part else [IMAGE_STEP1_ANALYSIS_PROMPT, pil_img]
        r1 = await _generate_with_retry_async(
            cli,
            model=m1,
            contents=s1_contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Analysis,
                temperature=0.0,
                thinking_config=_thinking_cfg(step1_thinking),
            ),
            max_retries=max_retries,
            tracker=tracker,
        )
        step1 = Analysis.model_validate_json(r1.text)
        step1_json = step1.model_dump_json(indent=2)

        # Branch 1 (picture): Step 1 only -> description + extracted_text (skip Step 2)
        if step1.image_type == "picture":
            out = ImageEnrichment(
                image_type="picture",
                description=step1.overview,
                extracted_text=step1.extracted_text,
            )
            data = out.model_dump()
            data["diagram_mermaid"] = None
            data["chart_mermaid"] = []
            return data

        # Branch 1b (table): Step 1 only -> description + semantic HTML table
        if step1.image_type == "table":
            out = ImageEnrichment(
                image_type="table",
                description=step1.overview,
                table_html=step1.table_html.strip(),
            )
            data = out.model_dump()
            data["diagram_mermaid"] = None
            data["chart_mermaid"] = []
            return data

        # Branch 1c (formula): Step 1 only -> description + pure LaTeX
        if step1.image_type == "formula":
            latex = step1.formula_latex.strip().strip("$").strip()
            out = ImageEnrichment(
                image_type="formula",
                description=step1.overview,
                formula_latex=latex,
            )
            data = out.model_dump()
            data["diagram_mermaid"] = None
            data["chart_mermaid"] = []
            return data

        # Branch 2 (chart): Step 2 Pydantic JSON -> validate_json -> repair -> chart_mermaid
        if step1.image_type == "chart":
            out = await _run_step2_json_async(cli, m2, step2_thinking, step1_json, ctx_part, pil_img, max_repairs, max_retries, tracker=tracker)
            data = out.model_dump()
            data["diagram_mermaid"] = None
            data["chart_mermaid"] = [json_to_mermaid(ch) for ch in out.charts]
            return data

        # Branch 3 (diagram_json): Step 2 Pydantic JSON -> validate_json -> repair -> diagram_mermaid
        if step1.image_type == "diagram_json":
            out = await _run_step2_json_async(cli, m2, step2_thinking, step1_json, ctx_part, pil_img, max_repairs, max_retries, tracker=tracker)
            data = out.model_dump()
            data["diagram_mermaid"] = json_to_mermaid(out.diagram_json) if out.diagram_json else None
            data["chart_mermaid"] = []
            return data

        # Branch 4 (diagram_xml): Step 2 mxGraph XML -> validate_xml -> repair -> xml_to_json
        if step1.image_type == "diagram_xml":
            s2_contents = [IMAGE_STEP2_XML_PROMPT]
            if ctx_part:
                s2_contents.append(ctx_part)
            s2_contents.extend([f"Step 1 JSON description:\n{step1_json}", pil_img])
            s2_cfg = types.GenerateContentConfig(temperature=0.0, thinking_config=_thinking_cfg(step2_thinking))
            r2 = await _generate_with_retry_async(cli, model=m2, contents=s2_contents, config=s2_cfg, max_retries=max_retries, tracker=tracker)
            xml_str = extract_xml(r2.text)

            xml_errors = validate_xml(xml_str)
            for _ in range(max(0, max_repairs)):
                if not xml_errors:
                    break
                r3 = await _generate_with_retry_async(
                    cli,
                    model=m2,
                    contents=[
                        IMAGE_STEP3_XML_REPAIR_PROMPT,
                        "Validation errors:\n- " + "\n- ".join(xml_errors),
                        f"Previous XML:\n{xml_str}",
                        pil_img,
                    ],
                    config=s2_cfg,
                    max_retries=max_retries,
                    tracker=tracker,
                )
                xml_str = extract_xml(r3.text)
                xml_errors = validate_xml(xml_str)

            parsed_diagram = xml_to_json(xml_str) if not xml_errors else None
            out = ImageEnrichment(
                image_type="diagram_xml",
                description=step1.overview,
                diagram_json=parsed_diagram,
                diagram_xml=xml_str,
            )
            data = out.model_dump()
            data["diagram_mermaid"] = None
            data["chart_mermaid"] = []
            return data

        raise ValueError(f"Unsupported image_type from Step 1: {step1.image_type!r}")
    finally:
        if owns_client:
            await cli.aio.aclose()


async def enrich_async(
    unified_json_path: str | Path,
    *,
    output_path: str | Path | None = None,
    model: str | None = None,
    step1_model: str | None = None,
    step2_model: str | None = None,
    step1_thinking: str | None = "medium",
    step2_thinking: str | None = "low",
    max_repairs: int = 1,
    max_retries: int = 2,
    max_concurrency: int = 12,
    api_key: str | None = None,
    on_progress: Callable[[str, str, str], None] | None = None,
    usage_out: dict[str, Any] | None = None,
) -> Path:
    """Enrich all `table` and `figure` blocks concurrently via `asyncio` + `cli.aio`."""
    src = Path(unified_json_path).resolve()
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc_dir = src.parent
    blocks = doc.get("blocks") or []
    tracker = _UsageTracker(default_model=(model or os.getenv("GEMINI_MODEL", "")).strip())

    def _emit(msg: str) -> None:
        if on_progress is not None:
            on_progress("post", "enrich", msg)

    table_blocks = [
        b for b in blocks
        if b.get("type") == "table" and ((b.get("payload") or {}).get("html") or (b.get("payload") or {}).get("markdown") or "").strip()
    ]
    figure_blocks: list[tuple[dict[str, Any], Path]] = []
    for b in blocks:
        if b.get("type") != "figure":
            continue
        rel_img = (b.get("payload") or {}).get("image_path") or ""
        if not rel_img:
            continue
        img_path = Path(rel_img) if Path(rel_img).is_absolute() else (doc_dir / rel_img)
        if img_path.exists():
            figure_blocks.append((b, img_path))

    total = len(table_blocks) + len(figure_blocks)
    if total == 0:
        _emit("No tables or figures to enrich")
        if usage_out is not None:
            usage_out.update(tracker.to_dict())
        dst = Path(output_path).resolve() if output_path is not None else src
        dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return dst

    _emit(f"Enriching {len(table_blocks)} table(s) and {len(figure_blocks)} figure(s) concurrently (max={max_concurrency})...")
    sem = asyncio.Semaphore(max(1, max_concurrency))
    cli = genai.Client(api_key=_resolve_api_key(api_key))
    done_count = 0

    async def _run_table(idx: int, blk: dict[str, Any]) -> None:
        nonlocal done_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        table_src = payload.get("html") or payload.get("markdown") or ""
        ctx = " | ".join(p for p in (heading_ctx, payload.get("caption", "")) if p)
        async with sem:
            try:
                blk["enrichment"] = await enrich_table_async(
                    table_src, context=ctx, model=model, max_retries=max_retries, client=cli, tracker=tracker
                )
                done_count += 1
                _emit(f"Enriched {done_count}/{total}: table {idx}/{len(table_blocks)}")
            except Exception as exc:
                done_count += 1
                _emit(f"Failed {done_count}/{total}: table {idx}/{len(table_blocks)} ({type(exc).__name__})")

    async def _run_figure(idx: int, blk: dict[str, Any], img_path: Path) -> None:
        nonlocal done_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        ctx = " | ".join(
            p for p in (heading_ctx, payload.get("caption", ""), payload.get("ocr_text", "")) if p
        )
        async with sem:
            try:
                enr = await enrich_image_async(
                    img_path,
                    context=ctx,
                    model=model,
                    step1_model=step1_model,
                    step2_model=step2_model,
                    step1_thinking=step1_thinking,
                    step2_thinking=step2_thinking,
                    max_repairs=max_repairs,
                    max_retries=max_retries,
                    client=cli,
                    tracker=tracker,
                )
                blk["enrichment"] = enr
                done_count += 1
                _emit(f"Enriched {done_count}/{total}: figure {idx}/{len(figure_blocks)} → {enr.get('image_type', 'picture')}")
            except Exception as exc:
                done_count += 1
                _emit(f"Failed {done_count}/{total}: figure {idx}/{len(figure_blocks)} ({type(exc).__name__})")

    try:
        coros = [
            *(_run_table(i, blk) for i, blk in enumerate(table_blocks, start=1)),
            *(_run_figure(i, blk, img_p) for i, (blk, img_p) in enumerate(figure_blocks, start=1)),
        ]
        await asyncio.gather(*coros)
    finally:
        await cli.aio.aclose()

    if usage_out is not None:
        usage_out.update(tracker.to_dict())

    dst = Path(output_path).resolve() if output_path is not None else src
    dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst


def enrich_table(table_content: str, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_table_async`."""
    return _run_coro(enrich_table_async(table_content, **kwargs))


def enrich_image(image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_image_async`."""
    return _run_coro(enrich_image_async(image, **kwargs))


def enrich(unified_json_path: str | Path, **kwargs: Any) -> Path:
    """Sync wrapper for `enrich_async` (safe in CLI, FastAPI threads, and Jupyter)."""
    return _run_coro(enrich_async(unified_json_path, **kwargs))
