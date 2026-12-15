"""Async Gemini VLM enrichment runner for Unified Document JSON (`post/enrich`)."""

from __future__ import annotations

import asyncio
import copy
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar

from google import genai
from PIL import Image
from pydantic import BaseModel, ValidationError

from backend.parsing.post_processing.enrich.cache import (
    cache_get,
    cache_put,
    make_image_cache_key,
    make_text_cache_key,
)
from backend.parsing.post_processing.enrich.prompts import (
    IMAGE_1PASS_JSON_PROMPT,
    IMAGE_STEP1_ANALYSIS_PROMPT,
    IMAGE_STEP2_JSON_PROMPT,
    IMAGE_STEP2_XML_PROMPT,
    IMAGE_STEP3_JSON_REPAIR_PROMPT,
    IMAGE_STEP3_XML_REPAIR_PROMPT,
    TEXT_FORMULA_PROMPT,
    TEXT_TABLE_PROMPT,
)
from backend.parsing.post_processing.enrich.schema import (
    Analysis,
    FormulaEnrichment,
    ImageEnrichment,
    TableEnrichment,
)
from backend.parsing.post_processing.enrich.utils import (
    _compact_table_for_enrich,
    _should_enrich_formula,
    json_to_mermaid,
    xml_to_json,
)
from backend.parsing.post_processing.enrich.validate import extract_xml, validate_json, validate_xml
from backend.parsing.post_processing.router import resolve_model_pool
from backend.parsing.post_processing.utils import (
    _GLOBAL_RATE_LIMITER,
    _UsageTracker,
    _create_gemini_client,
    _env_int,
    _generate_with_retry_async,
    _resolve_model,
    _run_coro,
    build_generate_config,
)


_JSON_MAX_OUTPUT_TOKENS = 16384
_XML_MAX_OUTPUT_TOKENS = 20480
_T = TypeVar("_T", bound=BaseModel)
FigureMode = Literal["1pass", "2pass"]


def _resolve_figure_mode(mode: FigureMode | None = None) -> FigureMode:
    raw = (mode or os.getenv("ENRICH_FIGURE_MODE", "1pass")).strip().lower()
    return "2pass" if raw == "2pass" else "1pass"


def _format_exc(exc: Exception, max_len: int = 180) -> str:
    """Format an exception with its message truncated for concise progress logs."""
    msg = " ".join(str(exc).split())
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


async def _generate_json_validated_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    schema_cls: type[_T],
    thinking: str | None,
    max_retries: int | None,
    tracker: _UsageTracker | None = None,
    max_output_tokens: int = _JSON_MAX_OUTPUT_TOKENS,
) -> _T:
    """Call Gemini with structured JSON output, capping output tokens to stop loops.

    If Pydantic raises ValidationError (e.g. truncated JSON from a greedy loop),
    automatically retry once with temperature=0.2 (if supported) and thinking='low'.
    """
    cfg = build_generate_config(
        model,
        response_mime_type="application/json",
        response_schema=schema_cls,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        thinking=thinking,
    )
    resp = await _generate_with_retry_async(
        cli, model=model, contents=contents, config=cfg, max_retries=max_retries, tracker=tracker
    )
    try:
        return schema_cls.model_validate_json(resp.text or "")
    except ValidationError:
        retry_cfg = build_generate_config(
            model,
            response_mime_type="application/json",
            response_schema=schema_cls,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
            thinking="low",
        )
        resp2 = await _generate_with_retry_async(
            cli, model=model, contents=contents, config=retry_cfg, max_retries=max_retries, tracker=tracker
        )
        return schema_cls.model_validate_json(resp2.text or "")


async def _enrich_text_block_async(
    prompt: str,
    body_text: str,
    schema_cls: type[TableEnrichment] | type[FormulaEnrichment],
    *,
    kind: str,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int | None = None,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    target_model = _resolve_model(model)
    ckey = make_text_cache_key(
        kind=kind,
        model=target_model,
        body_text=body_text,
        context=context,
        thinking=thinking,
    )
    if use_cache:
        cached = cache_get(ckey)
        if cached is not None:
            return cached

    owns_client = client is None
    cli = client or _create_gemini_client(api_key)
    try:
        contents = [prompt]
        if context:
            contents.append(f"Document context: {context}")
        contents.append(body_text)

        out = await _generate_json_validated_async(
            cli,
            model=target_model,
            contents=contents,
            schema_cls=schema_cls,
            thinking=thinking,
            max_retries=max_retries,
            tracker=tracker,
        )
        result = out.model_dump()
        if use_cache:
            cache_put(ckey, result)
        return result
    finally:
        if owns_client:
            await cli.aio.aclose()


async def enrich_table_async(
    table_content: str,
    *,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int | None = None,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate a concise factual description for a table (HTML or Markdown) asynchronously."""
    return await _enrich_text_block_async(
        TEXT_TABLE_PROMPT,
        _compact_table_for_enrich(table_content),
        TableEnrichment,
        kind="table",
        context=context,
        model=model,
        thinking=thinking,
        max_retries=max_retries,
        client=client,
        api_key=api_key,
        tracker=tracker,
        use_cache=use_cache,
    )


async def enrich_formula_async(
    formula_latex: str,
    *,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int | None = None,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate a concise factual description for a substantive LaTeX formula asynchronously."""
    return await _enrich_text_block_async(
        TEXT_FORMULA_PROMPT,
        f"Formula (LaTeX):\n{formula_latex.strip()}",
        FormulaEnrichment,
        kind="formula",
        context=context,
        model=model,
        thinking=thinking,
        max_retries=max_retries,
        client=client,
        api_key=api_key,
        tracker=tracker,
        use_cache=use_cache,
    )


async def _repair_json_async(
    cli: genai.Client,
    model: str,
    thinking: str | None,
    out: ImageEnrichment,
    pil_img: Image.Image,
    max_repairs: int,
    max_retries: int | None,
    tracker: _UsageTracker | None = None,
) -> ImageEnrichment:
    for _ in range(max(0, max_repairs)):
        issues = validate_json(out)
        if not issues:
            break
        out = await _generate_json_validated_async(
            cli,
            model=model,
            contents=[
                IMAGE_STEP3_JSON_REPAIR_PROMPT,
                "Validation errors:\n- " + "\n- ".join(issues),
                f"Previous JSON:\n{out.model_dump_json(indent=2)}",
                pil_img,
            ],
            schema_cls=ImageEnrichment,
            thinking=thinking,
            max_retries=max_retries,
            tracker=tracker,
        )
    return out


async def _run_step2_json_async(
    cli: genai.Client,
    model: str,
    thinking: str | None,
    step1_json: str,
    ctx_part: str,
    pil_img: Image.Image,
    max_repairs: int,
    max_retries: int | None,
    tracker: _UsageTracker | None = None,
) -> ImageEnrichment:
    s2_contents = [IMAGE_STEP2_JSON_PROMPT]
    if ctx_part:
        s2_contents.append(ctx_part)
    s2_contents.extend([f"Step 1 JSON description:\n{step1_json}", pil_img])
    out = await _generate_json_validated_async(
        cli,
        model=model,
        contents=s2_contents,
        schema_cls=ImageEnrichment,
        thinking=thinking,
        max_retries=max_retries,
        tracker=tracker,
    )
    return await _repair_json_async(cli, model, thinking, out, pil_img, max_repairs, max_retries, tracker=tracker)


async def _run_diagram_xml_branch_async(
    cli: genai.Client,
    model: str,
    thinking: str | None,
    overview_context: str,
    ctx_part: str,
    pil_img: Image.Image,
    description: str,
    max_repairs: int,
    max_retries: int | None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    s2_contents = [IMAGE_STEP2_XML_PROMPT]
    if ctx_part:
        s2_contents.append(ctx_part)
    s2_contents.extend([overview_context, pil_img])
    s2_cfg = build_generate_config(
        model,
        temperature=0.0,
        max_output_tokens=_XML_MAX_OUTPUT_TOKENS,
        thinking=thinking,
    )
    r2 = await _generate_with_retry_async(
        cli, model=model, contents=s2_contents, config=s2_cfg, max_retries=max_retries, tracker=tracker
    )
    xml_str = extract_xml(r2.text)

    xml_errors = validate_xml(xml_str)
    for _ in range(max(0, max_repairs)):
        if not xml_errors:
            break
        r3 = await _generate_with_retry_async(
            cli,
            model=model,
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
        description=description,
        diagram_json=parsed_diagram,
        diagram_xml=xml_str,
    )
    data = out.model_dump()
    data["diagram_mermaid"] = None
    data["chart_mermaid"] = []
    return data


def _finalize_image_enrichment(out: ImageEnrichment) -> dict[str, Any]:
    """Attach deterministic Mermaid helpers and sanitize formula/table fields."""
    if out.image_type == "table":
        out.table_html = out.table_html.strip()
    elif out.image_type == "formula":
        out.formula_latex = out.formula_latex.strip().strip("$").strip()

    data = out.model_dump()
    if out.image_type == "chart":
        data["diagram_mermaid"] = None
        data["chart_mermaid"] = [json_to_mermaid(ch) for ch in out.charts]
    elif out.image_type == "diagram_json":
        data["diagram_mermaid"] = json_to_mermaid(out.diagram_json) if out.diagram_json else None
        data["chart_mermaid"] = []
    else:
        data["diagram_mermaid"] = None
        data["chart_mermaid"] = []
    return data


async def enrich_image_async(
    image: str | Path | Image.Image,
    *,
    context: str = "",
    model: str | None = None,
    step1_model: str | None = None,
    step2_model: str | None = None,
    step1_thinking: str | None = "low",
    step2_thinking: str | None = "low",
    figure_mode: FigureMode | None = None,
    max_repairs: int = 1,
    max_retries: int | None = None,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Enrich a figure image asynchronously (default 1-pass; Pass 2 only for `diagram_xml` or repair)."""
    pil_img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
    eff_mode = _resolve_figure_mode(figure_mode)
    m1 = _resolve_model(step1_model or model)
    m2 = _resolve_model(step2_model or model)
    cache_model = m1 if m1 == m2 else f"{m1}|{m2}"
    ckey = make_image_cache_key(
        model=cache_model,
        pil_img=pil_img,
        context=context,
        mode=eff_mode,
        thinking=f"{step1_thinking or ''}|{step2_thinking or ''}",
    )
    if use_cache:
        cached = cache_get(ckey)
        if cached is not None:
            return cached

    owns_client = client is None
    cli = client or _create_gemini_client(api_key)
    try:
        ctx_part = f"Document context (heading/caption/OCR): {context}" if context else ""

        if eff_mode == "1pass":
            s1_contents = [IMAGE_1PASS_JSON_PROMPT, ctx_part, pil_img] if ctx_part else [IMAGE_1PASS_JSON_PROMPT, pil_img]
            out = await _generate_json_validated_async(
                cli,
                model=m1,
                contents=s1_contents,
                schema_cls=ImageEnrichment,
                thinking=step1_thinking,
                max_retries=max_retries,
                tracker=tracker,
            )
            if out.image_type == "diagram_xml":
                data = await _run_diagram_xml_branch_async(
                    cli,
                    m2,
                    step2_thinking,
                    f"Step 1 structural description:\n{out.description}",
                    ctx_part,
                    pil_img,
                    out.description,
                    max_repairs,
                    max_retries,
                    tracker=tracker,
                )
            else:
                out = await _repair_json_async(
                    cli, m2, step2_thinking, out, pil_img, max_repairs, max_retries, tracker=tracker
                )
                data = _finalize_image_enrichment(out)
        else:
            # Legacy 2-pass flow (Analysis -> Branch -> Step 2 -> Repair)
            s1_thinking_2pass = step1_thinking or "medium"
            s1_contents = (
                [IMAGE_STEP1_ANALYSIS_PROMPT, ctx_part, pil_img]
                if ctx_part
                else [IMAGE_STEP1_ANALYSIS_PROMPT, pil_img]
            )
            step1 = await _generate_json_validated_async(
                cli,
                model=m1,
                contents=s1_contents,
                schema_cls=Analysis,
                thinking=s1_thinking_2pass,
                max_retries=max_retries,
                tracker=tracker,
            )
            step1_json = step1.model_dump_json(indent=2)

            if step1.image_type == "picture":
                data = _finalize_image_enrichment(
                    ImageEnrichment(image_type="picture", description=step1.overview, extracted_text=step1.extracted_text)
                )
            elif step1.image_type == "table":
                data = _finalize_image_enrichment(
                    ImageEnrichment(image_type="table", description=step1.overview, table_html=step1.table_html.strip())
                )
            elif step1.image_type == "formula":
                data = _finalize_image_enrichment(
                    ImageEnrichment(
                        image_type="formula",
                        description=step1.overview,
                        formula_latex=step1.formula_latex.strip().strip("$").strip(),
                    )
                )
            elif step1.image_type in ("chart", "diagram_json", "composite"):
                out = await _run_step2_json_async(
                    cli, m2, step2_thinking, step1_json, ctx_part, pil_img, max_repairs, max_retries, tracker=tracker
                )
                if step1.image_type == "composite":
                    out.image_type = "composite"
                data = _finalize_image_enrichment(out)
            elif step1.image_type == "diagram_xml":
                data = await _run_diagram_xml_branch_async(
                    cli,
                    m2,
                    step2_thinking,
                    f"Step 1 JSON description:\n{step1_json}",
                    ctx_part,
                    pil_img,
                    step1.overview,
                    max_repairs,
                    max_retries,
                    tracker=tracker,
                )
            else:
                raise ValueError(f"Unsupported image_type from Step 1: {step1.image_type!r}")

        if use_cache:
            cache_put(ckey, data)
        return data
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
    step1_thinking: str | None = "low",
    step2_thinking: str | None = "low",
    figure_mode: FigureMode | None = None,
    max_repairs: int = 1,
    max_retries: int | None = None,
    max_concurrency: int | None = None,
    api_key: str | None = None,
    on_progress: Callable[[str, str, str], None] | None = None,
    usage_out: dict[str, Any] | None = None,
    use_cache: bool = True,
) -> Path:
    """Enrich all `table`, substantive `formula`, and `figure` blocks concurrently via `asyncio`."""
    src = Path(unified_json_path).resolve()
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc_dir = src.parent
    blocks = doc.get("blocks") or []
    eff_mode = _resolve_figure_mode(figure_mode)
    tracker = _UsageTracker(default_model=(model or os.getenv("GEMINI_MODEL", "")).strip())

    def _emit(msg: str) -> None:
        if on_progress is not None:
            on_progress("post", "enrich", msg)

    table_blocks = [
        b
        for b in blocks
        if b.get("type") == "table"
        and ((b.get("payload") or {}).get("html") or (b.get("payload") or {}).get("markdown") or "").strip()
    ]
    formula_blocks = [
        b
        for b in blocks
        if b.get("type") == "formula" and _should_enrich_formula(b.get("payload") or {}, b.get("text") or "")
    ]
    figure_blocks: list[tuple[dict[str, Any], Path]] = []
    for b in blocks:
        if b.get("type") != "figure":
            continue
        src_label = (b.get("provenance") or {}).get("source_label")
        if src_label in ("xlsx_chart", "xlsx_chart_preview"):
            continue
        if src_label in ("docx_chart", "pptx_chart", "pptx_chart_off_canvas") and (b.get("enrichment") or {}).get("charts"):
            continue
        if src_label in ("pptx_diagram", "pptx_diagram_off_canvas") and (b.get("enrichment") or {}).get("diagram_json"):
            continue
        rel_img = (b.get("payload") or {}).get("image_path") or ""
        if not rel_img:
            continue
        img_path = Path(rel_img) if Path(rel_img).is_absolute() else (doc_dir / rel_img)
        if img_path.exists():
            figure_blocks.append((b, img_path))

    total = len(table_blocks) + len(formula_blocks) + len(figure_blocks)
    if total == 0:
        _emit("No tables, formulas, or figures to enrich")
        if usage_out is not None:
            usage_out.update(tracker.to_dict())
            usage_out["cache_hits"] = 0
        dst = Path(output_path).resolve() if output_path is not None else src
        dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return dst

    eff_concurrency = (
        _env_int("ENRICH_MAX_CONCURRENCY", 2, minimum=1)
        if max_concurrency is None
        else max(1, max_concurrency)
    )
    eff_retries = (
        _env_int("ENRICH_MAX_RETRIES", 5, minimum=0)
        if max_retries is None
        else max(0, max_retries)
    )
    eff_rpm = _env_int("GEMINI_RPM_LIMIT", 5, minimum=0)
    rpm_note = f", rpm={eff_rpm}" if eff_rpm > 0 else ""
    pool_len = len(resolve_model_pool(model))
    pool_note = f", pool={pool_len}" if pool_len > 1 else ""

    _emit(
        f"Enriching {len(table_blocks)} table(s), {len(formula_blocks)} formula(s), "
        f"and {len(figure_blocks)} figure(s) concurrently (mode={eff_mode}, max={eff_concurrency}{rpm_note}{pool_note})..."
    )
    sem = asyncio.Semaphore(eff_concurrency)
    cli = _create_gemini_client(api_key)
    done_count = 0
    failed_count = 0
    cache_hits = 0
    in_flight: dict[str, asyncio.Future[dict[str, Any]]] = {}

    async def _run_deduped(
        dedup_key: str,
        coro_fn: Callable[[], Any],
    ) -> tuple[dict[str, Any], bool]:
        """Deduplicate identical concurrent items and count disk/in-flight cache hits."""
        nonlocal cache_hits
        if use_cache:
            cached = cache_get(dedup_key)
            if cached is not None:
                cache_hits += 1
                return copy.deepcopy(cached), True
        existing = in_flight.get(dedup_key)
        if existing is not None:
            res = await existing
            cache_hits += 1
            return copy.deepcopy(res), True

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        in_flight[dedup_key] = fut
        try:
            async with sem:
                res = await coro_fn()
            if not fut.done():
                fut.set_result(res)
            return copy.deepcopy(res), False
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
                fut.exception()  # The owner reports the failure even when no duplicate is awaiting it.
            raise
        finally:
            in_flight.pop(dedup_key, None)

    target_model = _resolve_model(model)
    m1 = _resolve_model(step1_model or model)
    m2 = _resolve_model(step2_model or model)
    fig_cache_model = m1 if m1 == m2 else f"{m1}|{m2}"

    async def _run_table(idx: int, blk: dict[str, Any]) -> None:
        nonlocal done_count, failed_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        table_src = payload.get("html") or payload.get("markdown") or ""
        ctx = " | ".join(p for p in (heading_ctx, payload.get("caption", "")) if p)
        compacted = _compact_table_for_enrich(table_src)
        ckey = make_text_cache_key(kind="table", model=target_model, body_text=compacted, context=ctx, thinking="low")
        try:
            res, from_cache = await _run_deduped(
                ckey,
                lambda: enrich_table_async(
                    table_src,
                    context=ctx,
                    model=model,
                    max_retries=eff_retries,
                    client=cli,
                    tracker=tracker,
                    use_cache=use_cache,
                ),
            )
            blk["enrichment"] = res
            blk.pop("enrichment_error", None)
            done_count += 1
            suffix = " [cache]" if from_cache else ""
            _emit(f"Enriched {done_count}/{total}: table {idx}/{len(table_blocks)}{suffix}")
        except Exception as exc:
            done_count += 1
            failed_count += 1
            blk["enrichment_error"] = _format_exc(exc)
            _emit(f"Failed {done_count}/{total}: table {idx}/{len(table_blocks)} {blk['id']} ({blk['enrichment_error']})")

    async def _run_formula(idx: int, blk: dict[str, Any]) -> None:
        nonlocal done_count, failed_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        latex_src = (payload.get("latex") or blk.get("text") or "").strip()
        body_text = f"Formula (LaTeX):\n{latex_src}"
        ckey = make_text_cache_key(
            kind="formula", model=target_model, body_text=body_text, context=heading_ctx, thinking="low"
        )
        try:
            res, from_cache = await _run_deduped(
                ckey,
                lambda: enrich_formula_async(
                    latex_src,
                    context=heading_ctx,
                    model=model,
                    max_retries=eff_retries,
                    client=cli,
                    tracker=tracker,
                    use_cache=use_cache,
                ),
            )
            blk["enrichment"] = res
            done_count += 1
            suffix = " [cache]" if from_cache else ""
            _emit(f"Enriched {done_count}/{total}: formula {idx}/{len(formula_blocks)}{suffix}")
        except Exception as exc:
            done_count += 1
            failed_count += 1
            _emit(f"Failed {done_count}/{total}: formula {idx}/{len(formula_blocks)} ({_format_exc(exc)})")

    async def _run_figure(idx: int, blk: dict[str, Any], img_path: Path) -> None:
        nonlocal done_count, failed_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        ctx = " | ".join(
            p for p in (heading_ctx, payload.get("caption", ""), payload.get("ocr_text", "")) if p
        )
        pil_img = Image.open(img_path).convert("RGB")
        ckey = make_image_cache_key(
            model=fig_cache_model,
            pil_img=pil_img,
            context=ctx,
            mode=eff_mode,
            thinking=f"{step1_thinking or ''}|{step2_thinking or ''}",
        )
        try:
            enr, from_cache = await _run_deduped(
                ckey,
                lambda: enrich_image_async(
                    pil_img,
                    context=ctx,
                    model=model,
                    step1_model=step1_model,
                    step2_model=step2_model,
                    step1_thinking=step1_thinking,
                    step2_thinking=step2_thinking,
                    figure_mode=eff_mode,
                    max_repairs=max_repairs,
                    max_retries=eff_retries,
                    client=cli,
                    tracker=tracker,
                    use_cache=use_cache,
                ),
            )
            blk["enrichment"] = enr
            done_count += 1
            suffix = " [cache]" if from_cache else ""
            _emit(
                f"Enriched {done_count}/{total}: figure {idx}/{len(figure_blocks)} "
                f"→ {enr.get('image_type', 'picture')}{suffix}"
            )
        except Exception as exc:
            done_count += 1
            failed_count += 1
            _emit(f"Failed {done_count}/{total}: figure {idx}/{len(figure_blocks)} ({_format_exc(exc)})")

    try:
        coros = [
            *(_run_table(i, blk) for i, blk in enumerate(table_blocks, start=1)),
            *(_run_formula(i, blk) for i, blk in enumerate(formula_blocks, start=1)),
            *(_run_figure(i, blk, img_p) for i, (blk, img_p) in enumerate(figure_blocks, start=1)),
        ]
        await asyncio.gather(*coros)
    finally:
        await cli.aio.aclose()

    if failed_count > 0:
        _emit(f"Warning: {failed_count}/{total} item(s) failed enrichment")

    if usage_out is not None:
        usage_out.update(tracker.to_dict())
        usage_out["failed_items"] = failed_count
        usage_out["total_items"] = total
        usage_out["cache_hits"] = cache_hits

    dst = Path(output_path).resolve() if output_path is not None else src
    dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst


def enrich_table(table_content: str, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_table_async`."""
    return _run_coro(enrich_table_async(table_content, **kwargs))


def enrich_formula(formula_latex: str, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_formula_async`."""
    return _run_coro(enrich_formula_async(formula_latex, **kwargs))


def enrich_image(image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_image_async`."""
    return _run_coro(enrich_image_async(image, **kwargs))


def enrich(unified_json_path: str | Path, **kwargs: Any) -> Path:
    """Sync wrapper for `enrich_async` (safe in CLI, FastAPI threads, and Jupyter)."""
    return _run_coro(enrich_async(unified_json_path, **kwargs))
