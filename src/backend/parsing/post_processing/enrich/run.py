"""Async Gemini 3 VLM enrichment runner for Unified Document JSON (`post/enrich`)."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ValidationError

from backend.parsing.post_processing.enrich.prompts import (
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
from backend.parsing.post_processing.utils import (
    _UsageTracker,
    _resolve_api_key,
    _resolve_model,
    _run_coro,
    _thinking_cfg,
)


_JSON_MAX_OUTPUT_TOKENS = 16384
_XML_MAX_OUTPUT_TOKENS = 20480
_T = TypeVar("_T", bound=BaseModel)


def _create_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini client pinned to `v1beta` so preview models resolve."""
    return genai.Client(api_key=_resolve_api_key(api_key), http_options={"api_version": "v1beta"})


def _format_exc(exc: Exception, max_len: int = 180) -> str:
    """Format an exception with its message truncated for concise progress logs."""
    msg = " ".join(str(exc).split())
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg and ("PerDay" in msg or "RequestsPerDay" in msg)


def _is_retryable_api_error(exc: Exception) -> bool:
    msg = str(exc)
    if _is_daily_quota_error(exc):
        return False
    retryable_markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "TooManyRequests",
        "503",
        "UNAVAILABLE",
        "ServiceUnavailable",
        "500",
        "502",
        "504",
        "DEADLINE_EXCEEDED",
        "TimeoutError",
        "ConnectionError",
        "RemoteProtocolError",
    )
    return any(m in msg for m in retryable_markers)


def _extract_retry_delay(exc: Exception) -> float | None:
    m = _RETRY_DELAY_RE.search(str(exc))
    if not m:
        return None
    try:
        return max(1.0, min(90.0, float(m.group(1))))
    except ValueError:
        return None


class _GlobalRateLimiter:
    """Process-wide thread-safe Gemini RPM limiter & shared 429 cooldown across event loops."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()
        self._cooldown_until: float = 0.0

    def notify_cooldown(self, delay_sec: float) -> None:
        if delay_sec <= 0:
            return
        with self._lock:
            target = time.monotonic() + delay_sec
            if target > self._cooldown_until:
                self._cooldown_until = target

    async def acquire(self) -> None:
        rpm = _env_int("GEMINI_RPM_LIMIT", 5, minimum=0)
        while True:
            wait = 0.0
            with self._lock:
                now = time.monotonic()
                if now < self._cooldown_until:
                    wait = self._cooldown_until - now
                elif rpm > 0:
                    cutoff = now - 60.0
                    while self._timestamps and self._timestamps[0] <= cutoff:
                        self._timestamps.popleft()
                    if len(self._timestamps) >= rpm:
                        wait = (self._timestamps[0] + 60.0) - now + 0.25
                    else:
                        self._timestamps.append(now)
                        return
                else:
                    return
            await asyncio.sleep(max(0.1, wait))


_GLOBAL_RATE_LIMITER = _GlobalRateLimiter()


async def _generate_with_retry_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
    max_retries: int | None = None,
    tracker: _UsageTracker | None = None,
):
    """Call `cli.aio.models.generate_content` with global RPM pacing and 429/503-aware backoff."""
    retries = _env_int("ENRICH_MAX_RETRIES", 5, minimum=0) if max_retries is None else max(0, max_retries)
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        await _GLOBAL_RATE_LIMITER.acquire()
        try:
            resp = await cli.aio.models.generate_content(model=model, contents=contents, config=config)
            if tracker is not None:
                tracker.add(resp, model)
            return resp
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_api_error(exc) or attempt >= retries:
                break
            hinted = _extract_retry_delay(exc)
            if hinted is not None:
                delay = hinted + random.uniform(0.5, 1.5)
                _GLOBAL_RATE_LIMITER.notify_cooldown(delay)
            elif "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                delay = min(65.0, 12.0 * (attempt + 1)) + random.uniform(0.5, 2.0)
                _GLOBAL_RATE_LIMITER.notify_cooldown(delay)
            else:
                delay = min(30.0, 2.0 * (2**attempt)) + random.uniform(0.2, 1.0)
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


async def _generate_json_validated_async(
    cli: genai.Client,
    *,
    model: str,
    contents: list[Any],
    schema_cls: type[_T],
    thinking: str | None,
    max_retries: int,
    tracker: _UsageTracker | None = None,
    max_output_tokens: int = _JSON_MAX_OUTPUT_TOKENS,
) -> _T:
    """Call Gemini with structured JSON output, capping output tokens to stop loops.

    If Pydantic raises ValidationError (e.g. truncated JSON from a greedy temperature=0.0 loop),
    automatically retry once with temperature=0.2 and thinking='low' to break the loop.
    """
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema_cls,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        thinking_config=_thinking_cfg(thinking),
    )
    resp = await _generate_with_retry_async(
        cli, model=model, contents=contents, config=cfg, max_retries=max_retries, tracker=tracker
    )
    try:
        return schema_cls.model_validate_json(resp.text or "")
    except ValidationError:
        retry_cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema_cls,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
            thinking_config=_thinking_cfg("low"),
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
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int = 2,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    owns_client = client is None
    cli = client or _create_client(api_key)
    try:
        target_model = _resolve_model(model)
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
        return out.model_dump()
    finally:
        if owns_client:
            await cli.aio.aclose()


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
    return await _enrich_text_block_async(
        TEXT_TABLE_PROMPT,
        _compact_table_for_enrich(table_content),
        TableEnrichment,
        context=context,
        model=model,
        thinking=thinking,
        max_retries=max_retries,
        client=client,
        api_key=api_key,
        tracker=tracker,
    )


async def enrich_formula_async(
    formula_latex: str,
    *,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int = 2,
    client: genai.Client | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Generate a concise factual description for a substantive LaTeX formula asynchronously."""
    return await _enrich_text_block_async(
        TEXT_FORMULA_PROMPT,
        f"Formula (LaTeX):\n{formula_latex.strip()}",
        FormulaEnrichment,
        context=context,
        model=model,
        thinking=thinking,
        max_retries=max_retries,
        client=client,
        api_key=api_key,
        tracker=tracker,
    )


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
    out = await _generate_json_validated_async(
        cli,
        model=model,
        contents=s2_contents,
        schema_cls=ImageEnrichment,
        thinking=thinking,
        max_retries=max_retries,
        tracker=tracker,
    )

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
    cli = client or _create_client(api_key)
    try:
        pil_img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        ctx_part = f"Document context (heading/caption/OCR): {context}" if context else ""
        m1 = _resolve_model(step1_model or model)
        m2 = _resolve_model(step2_model or model)

        # Step 1: Detailed structural analysis & routing
        s1_contents = [IMAGE_STEP1_ANALYSIS_PROMPT, ctx_part, pil_img] if ctx_part else [IMAGE_STEP1_ANALYSIS_PROMPT, pil_img]
        step1 = await _generate_json_validated_async(
            cli,
            model=m1,
            contents=s1_contents,
            schema_cls=Analysis,
            thinking=step1_thinking,
            max_retries=max_retries,
            tracker=tracker,
        )
        step1_json = step1.model_dump_json(indent=2)

        # Branch 1 (picture): Step 1 only -> description + extracted_text (skip Step 2)
        if step1.image_type == "picture":
            out = ImageEnrichment(
                image_type="picture",
                description=step1.overview,
                extracted_text=step1.extracted_text,
                struck_through=step1.struck_through,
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
                struck_through=step1.struck_through,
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
                struck_through=step1.struck_through,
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

        # Branch 3b (composite): Step 2 multi-component Pydantic JSON -> validate_json -> repair
        if step1.image_type == "composite":
            out = await _run_step2_json_async(cli, m2, step2_thinking, step1_json, ctx_part, pil_img, max_repairs, max_retries, tracker=tracker)
            data = out.model_dump()
            data["image_type"] = "composite"
            data["diagram_mermaid"] = json_to_mermaid(out.diagram_json) if out.diagram_json else None
            data["chart_mermaid"] = [json_to_mermaid(ch) for ch in out.charts]
            return data

        # Branch 4 (diagram_xml): Step 2 mxGraph XML -> validate_xml -> repair -> xml_to_json
        if step1.image_type == "diagram_xml":
            s2_contents = [IMAGE_STEP2_XML_PROMPT]
            if ctx_part:
                s2_contents.append(ctx_part)
            s2_contents.extend([f"Step 1 JSON description:\n{step1_json}", pil_img])
            xml_thinking = os.getenv("ENRICH_XML_THINKING", "medium").strip() or step2_thinking
            s2_cfg = types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=_XML_MAX_OUTPUT_TOKENS,
                thinking_config=_thinking_cfg(xml_thinking),
            )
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
                struck_through=step1.struck_through,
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
    max_retries: int | None = None,
    max_concurrency: int | None = None,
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
    formula_blocks = [
        b for b in blocks
        if b.get("type") == "formula" and _should_enrich_formula(b.get("payload") or {}, b.get("text") or "")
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

    total = len(table_blocks) + len(formula_blocks) + len(figure_blocks)
    if total == 0:
        _emit("No tables, formulas, or figures to enrich")
        if usage_out is not None:
            usage_out.update(tracker.to_dict())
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

    _emit(
        f"Enriching {len(table_blocks)} table(s), {len(formula_blocks)} formula(s), "
        f"and {len(figure_blocks)} figure(s) concurrently (max={eff_concurrency}{rpm_note})..."
    )
    sem = asyncio.Semaphore(eff_concurrency)
    cli = _create_client(api_key)
    done_count = 0
    failed_count = 0

    async def _run_table(idx: int, blk: dict[str, Any]) -> None:
        nonlocal done_count, failed_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        table_src = payload.get("html") or payload.get("markdown") or ""
        ctx = " | ".join(p for p in (heading_ctx, payload.get("caption", "")) if p)
        async with sem:
            try:
                blk["enrichment"] = await enrich_table_async(
                    table_src, context=ctx, model=model, max_retries=eff_retries, client=cli, tracker=tracker
                )
                done_count += 1
                _emit(f"Enriched {done_count}/{total}: table {idx}/{len(table_blocks)}")
            except Exception as exc:
                done_count += 1
                failed_count += 1
                _emit(f"Failed {done_count}/{total}: table {idx}/{len(table_blocks)} ({_format_exc(exc)})")

    async def _run_formula(idx: int, blk: dict[str, Any]) -> None:
        nonlocal done_count, failed_count
        payload = blk.get("payload") or {}
        heading_ctx = " > ".join(blk.get("heading_path") or [])
        latex_src = (payload.get("latex") or blk.get("text") or "").strip()
        async with sem:
            try:
                blk["enrichment"] = await enrich_formula_async(
                    latex_src, context=heading_ctx, model=model, max_retries=eff_retries, client=cli, tracker=tracker
                )
                done_count += 1
                _emit(f"Enriched {done_count}/{total}: formula {idx}/{len(formula_blocks)}")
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
                    max_retries=eff_retries,
                    client=cli,
                    tracker=tracker,
                )
                blk["enrichment"] = enr
                done_count += 1
                _emit(f"Enriched {done_count}/{total}: figure {idx}/{len(figure_blocks)} → {enr.get('image_type', 'picture')}")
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
