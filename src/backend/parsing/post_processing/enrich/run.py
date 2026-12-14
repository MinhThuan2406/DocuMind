"""Async VLM enrichment runner for Unified Document JSON (`post/enrich`)."""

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

from PIL import Image
from pydantic import BaseModel, ValidationError

from backend.parsing.post_processing.enrich import prompts
from backend.parsing.post_processing.enrich.schema import (
    FIGURE_ANALYSIS_SCHEMAS,
    FIGURE_SYNTHESIS_SCHEMAS,
    ComponentType,
    DiagramData,
    EnrichmentFigure,
    EnrichmentFormula,
    EnrichmentTable,
    FigureRoute,
)
from backend.parsing.post_processing.enrich.utils import (
    _compact_table_for_enrich,
    _should_enrich_formula,
    json_to_mermaid,
    xml_to_json,
)
from backend.parsing.post_processing.enrich.validate import extract_xml, validate_json, validate_xml
from backend.parsing.post_processing.utils import (
    LLMConfig,
    OpenRouterClient,
    _UsageTracker,
    _create_llm_client,
    _resolve_model,
    _run_coro,
)


_JSON_MAX_OUTPUT_TOKENS = 16384
_XML_MAX_OUTPUT_TOKENS = 32768
_T = TypeVar("_T", bound=BaseModel)


def _create_client(api_key: str | None = None) -> OpenRouterClient:
    """Create the OpenRouter async LLM client."""
    return _create_llm_client(api_key)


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
    """Process-wide thread-safe LLM RPM limiter & shared 429 cooldown across event loops."""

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
        rpm = _env_int("LLM_RPM_LIMIT", 20, minimum=0)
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
    cli: OpenRouterClient,
    *,
    model: str,
    contents: list[Any],
    config: LLMConfig,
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
    cli: OpenRouterClient,
    *,
    model: str,
    contents: list[Any],
    schema_cls: type[_T],
    thinking: str | None,
    max_retries: int,
    tracker: _UsageTracker | None = None,
    max_output_tokens: int = _JSON_MAX_OUTPUT_TOKENS,
) -> _T:
    """Call the LLM with structured JSON output, capping output tokens to stop loops.

    If Pydantic raises ValidationError (e.g. truncated JSON from a greedy temperature=0.0 loop),
    automatically retry once with temperature=0.2 and reasoning_effort='low' to break the loop.
    """
    cfg = LLMConfig(
        response_mime_type="application/json",
        response_schema=schema_cls,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        reasoning_effort=thinking,
    )
    resp = await _generate_with_retry_async(
        cli, model=model, contents=contents, config=cfg, max_retries=max_retries, tracker=tracker
    )
    try:
        return schema_cls.model_validate_json(resp.text or "")
    except ValidationError:
        retry_cfg = LLMConfig(
            response_mime_type="application/json",
            response_schema=schema_cls,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
            reasoning_effort="low",
        )
        resp2 = await _generate_with_retry_async(
            cli, model=model, contents=contents, config=retry_cfg, max_retries=max_retries, tracker=tracker
        )
        return schema_cls.model_validate_json(resp2.text or "")


async def _enrich_text_block_async(
    prompt: str,
    body_text: str,
    schema_cls: type[EnrichmentTable] | type[EnrichmentFormula],
    *,
    context: str = "",
    model: str | None = None,
    thinking: str | None = "low",
    max_retries: int = 2,
    client: OpenRouterClient | None = None,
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
    client: OpenRouterClient | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Generate a concise factual description for a table (HTML or Markdown) asynchronously."""
    return await _enrich_text_block_async(
        prompts.TABLE,
        _compact_table_for_enrich(table_content),
        EnrichmentTable,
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
    client: OpenRouterClient | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Generate a concise factual description for a substantive LaTeX formula asynchronously."""
    return await _enrich_text_block_async(
        prompts.FORMULA,
        f"Formula (LaTeX):\n{formula_latex.strip()}",
        EnrichmentFormula,
        context=context,
        model=model,
        thinking=thinking,
        max_retries=max_retries,
        client=client,
        api_key=api_key,
        tracker=tracker,
    )


def _to_enrichment_figure(
    comp_type: ComponentType,
    raw: BaseModel,
    *,
    description: str,
    struck_through: bool = False,
) -> EnrichmentFigure:
    payload = raw.model_dump()
    payload["components"] = [comp_type]
    payload["description"] = description
    payload["struck_through"] = struck_through
    return EnrichmentFigure.model_validate(payload)


async def _run_step3_json_async(
    cli: OpenRouterClient,
    model: str,
    thinking: str | None,
    comp_type: ComponentType,
    step2_json: str,
    ctx_part: str,
    pil_img: Image.Image,
    max_repairs: int,
    max_retries: int,
    *,
    description: str,
    struck_through: bool = False,
    tracker: _UsageTracker | None = None,
) -> EnrichmentFigure:
    schema_cls = FIGURE_SYNTHESIS_SCHEMAS[comp_type]
    s3_contents = [prompts.FIGURE_SYNTHESIS[comp_type]]
    if ctx_part:
        s3_contents.append(ctx_part)
    s3_contents.extend([f"Analysis JSON:\n{step2_json}", pil_img])
    raw_out = await _generate_json_validated_async(
        cli,
        model=model,
        contents=s3_contents,
        schema_cls=schema_cls,
        thinking=thinking,
        max_retries=max_retries,
        tracker=tracker,
    )
    out = _to_enrichment_figure(comp_type, raw_out, description=description, struck_through=struck_through)

    for _ in range(max(0, max_repairs)):
        issues = validate_json(out)
        if not issues:
            break
        raw_out = await _generate_json_validated_async(
            cli,
            model=model,
            contents=[
                prompts.FIGURE_REPAIR["json"],
                "Validation errors:\n- " + "\n- ".join(issues),
                f"Previous JSON:\n{raw_out.model_dump_json(indent=2)}",
                pil_img,
            ],
            schema_cls=schema_cls,
            thinking=thinking,
            max_retries=max_retries,
            tracker=tracker,
        )
        out = _to_enrichment_figure(comp_type, raw_out, description=description, struck_through=struck_through)
    return out


async def _run_step3_xml_async(
    cli: OpenRouterClient,
    model: str,
    step2_thinking: str | None,
    step2_json: str,
    ctx_part: str,
    pil_img: Image.Image,
    max_repairs: int,
    max_retries: int,
    *,
    tracker: _UsageTracker | None = None,
) -> tuple[str, DiagramData | None]:
    """Generate Draw.io `<mxGraphModel>` XML, validate/repair, and deterministically parse to `DiagramData`."""
    s3_contents = [prompts.FIGURE_SYNTHESIS["diagram_xml"]]
    if ctx_part:
        s3_contents.append(ctx_part)
    s3_contents.extend([f"Analysis JSON:\n{step2_json}", pil_img])
    xml_thinking = os.getenv("ENRICH_XML_THINKING", "medium").strip() or step2_thinking
    s3_cfg = LLMConfig(
        temperature=0.0,
        max_output_tokens=_XML_MAX_OUTPUT_TOKENS,
        reasoning_effort=xml_thinking,
    )
    r2 = await _generate_with_retry_async(cli, model=model, contents=s3_contents, config=s3_cfg, max_retries=max_retries, tracker=tracker)
    xml_str = extract_xml(r2.text)

    xml_errors = validate_xml(xml_str)
    for _ in range(max(0, max_repairs)):
        if not xml_errors:
            break
        r3 = await _generate_with_retry_async(
            cli,
            model=model,
            contents=[
                prompts.FIGURE_REPAIR["xml"],
                "Validation errors:\n- " + "\n- ".join(xml_errors),
                f"Previous XML:\n{xml_str}",
                pil_img,
            ],
            config=s3_cfg,
            max_retries=max_retries,
            tracker=tracker,
        )
        xml_str = extract_xml(r3.text)
        xml_errors = validate_xml(xml_str)

    parsed_diagram = xml_to_json(xml_str) if not xml_errors else None
    return xml_str, parsed_diagram


def _make_thumbnail(pil_img: Image.Image, max_side: int = 768) -> Image.Image:
    """Return a resized copy (`<= max_side` px on longest side) for cheap Step 1 classification."""
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    thumb = pil_img.copy()
    thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return thumb


async def _enrich_component_async(
    cli: OpenRouterClient,
    comp_type: ComponentType,
    pil_img: Image.Image,
    *,
    ctx_part: str,
    m1: str,
    m2: str,
    step1_thinking: str | None,
    step2_thinking: str | None,
    max_repairs: int,
    max_retries: int,
    other_components: tuple[ComponentType, ...] = (),
    tracker: _UsageTracker | None = None,
) -> tuple[EnrichmentFigure, list[str], list[str]]:
    """Run specialized Step 2 (+ Step 3 if needed) for a single component type."""
    focus_note = (
        f"This is a multi-component figure. Focus ONLY on the '{comp_type}' component(s) "
        f"and ignore the other component types being extracted separately: {', '.join(other_components)}."
        if other_components
        else ""
    )
    eff_ctx = "\n".join(p for p in (ctx_part, focus_note) if p)

    # Step 2: Specialized full-res analysis (lightweight thinking for picture/formula; medium for structured types)
    s2_prompt = prompts.FIGURE_ANALYZE[comp_type]
    s2_schema = FIGURE_ANALYSIS_SCHEMAS[comp_type]
    s2_thinking = "low" if comp_type in ("picture", "formula") else step1_thinking
    s2_contents = [s2_prompt, eff_ctx, pil_img] if eff_ctx else [s2_prompt, pil_img]
    analysis = await _generate_json_validated_async(
        cli,
        model=m1,
        contents=s2_contents,
        schema_cls=s2_schema,
        thinking=s2_thinking,
        max_retries=max_retries,
        tracker=tracker,
    )
    struck = bool(getattr(analysis, "struck_through", False))
    description = str(getattr(analysis, "description", "") or "")
    analysis_json = analysis.model_dump_json(indent=2)

    if comp_type == "picture":
        out = EnrichmentFigure(
            components=["picture"],
            description=description,
            extracted_text=str(getattr(analysis, "extracted_text", "") or "").strip(),
            struck_through=struck,
        )
        return out, [], []

    if comp_type == "table":
        tbls = [str(t).strip() for t in (getattr(analysis, "tables", None) or []) if str(t).strip()]
        out = EnrichmentFigure(
            components=["table"],
            description=description,
            tables=tbls,
            struck_through=struck,
        )
        return out, [], []

    if comp_type == "formula":
        forms = [
            str(f).strip().strip("$").strip()
            for f in (getattr(analysis, "formulas", None) or [])
            if str(f).strip().strip("$").strip()
        ]
        out = EnrichmentFigure(
            components=["formula"],
            description=description,
            formulas=forms,
            struck_through=struck,
        )
        return out, [], []

    if comp_type == "chart":
        out = await _run_step3_json_async(
            cli, m2, step2_thinking, "chart", analysis_json, eff_ctx, pil_img, max_repairs, max_retries,
            description=description, struck_through=struck, tracker=tracker,
        )
        return out, [], [json_to_mermaid(ch) for ch in out.charts]

    if comp_type == "diagram_json":
        out = await _run_step3_json_async(
            cli, m2, step2_thinking, "diagram_json", analysis_json, eff_ctx, pil_img, max_repairs, max_retries,
            description=description, struck_through=struck, tracker=tracker,
        )
        return out, [m for d in out.diagrams_json if (m := json_to_mermaid(d))], []

    if comp_type == "diagram_xml":
        xml_str, parsed_diagram = await _run_step3_xml_async(
            cli, m2, step2_thinking, analysis_json, eff_ctx, pil_img, max_repairs, max_retries,
            tracker=tracker,
        )
        out = EnrichmentFigure(
            components=["diagram_xml"],
            description=description,
            diagrams_json=[parsed_diagram] if parsed_diagram is not None else [],
            diagrams_xml=[xml_str] if xml_str else [],
            struck_through=struck,
        )
        return out, [], []

    raise ValueError(f"Unsupported component type: {comp_type!r}")


async def enrich_figure_async(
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
    client: OpenRouterClient | None = None,
    api_key: str | None = None,
    tracker: _UsageTracker | None = None,
) -> dict[str, Any]:
    """Classify a figure, analyze it on full-res, and synthesize structured enrichment asynchronously."""
    owns_client = client is None
    cli = client or _create_client(api_key)
    try:
        pil_img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        ctx_part = f"Document context (heading/caption/OCR): {context}" if context else ""
        m1 = _resolve_model(step1_model or model)
        m2 = _resolve_model(step2_model or model)

        # Step 1: Fast lightweight classification on <= 768px thumbnail (low reasoning)
        thumb_img = _make_thumbnail(pil_img, max_side=768)
        s1_contents = [prompts.FIGURE_CLASSIFY, ctx_part, thumb_img] if ctx_part else [prompts.FIGURE_CLASSIFY, thumb_img]
        route = await _generate_json_validated_async(
            cli,
            model=m1,
            contents=s1_contents,
            schema_cls=FigureRoute,
            thinking="low",
            max_retries=max_retries,
            tracker=tracker,
            max_output_tokens=1024,
        )

        comps: list[ComponentType] = list(dict.fromkeys(route.components)) or ["picture"]

        # Single-component figure -> run its dedicated pipeline directly
        if len(comps) == 1:
            out, diag_mmds, chart_mmds = await _enrich_component_async(
                cli,
                comps[0],
                pil_img,
                ctx_part=ctx_part,
                m1=m1,
                m2=m2,
                step1_thinking=step1_thinking,
                step2_thinking=step2_thinking,
                max_repairs=max_repairs,
                max_retries=max_retries,
                tracker=tracker,
            )
            data = out.model_dump()
            data["diagram_mermaid"] = diag_mmds
            data["chart_mermaid"] = chart_mmds
            return data

        # Multi-component composite figure -> run each component's dedicated pipeline in parallel and merge
        coros = [
            _enrich_component_async(
                cli,
                c,
                pil_img,
                ctx_part=ctx_part,
                m1=m1,
                m2=m2,
                step1_thinking=step1_thinking,
                step2_thinking=step2_thinking,
                max_repairs=max_repairs,
                max_retries=max_retries,
                other_components=tuple(o for o in comps if o != c),
                tracker=tracker,
            )
            for c in comps
        ]
        raw_results = await asyncio.gather(*coros, return_exceptions=True)
        ok_items: list[tuple[EnrichmentFigure, list[str], list[str]]] = []
        errors: list[BaseException] = []
        for res in raw_results:
            if isinstance(res, BaseException):
                errors.append(res)
            else:
                ok_items.append(res)
        if not ok_items and errors:
            raise errors[0]

        descs = list(dict.fromkeys(o.description.strip() for o, _, _ in ok_items if o.description.strip()))
        ext_texts = [o.extracted_text.strip() for o, _, _ in ok_items if o.extracted_text.strip()]
        merged_comps: list[ComponentType] = list(dict.fromkeys(c for o, _, _ in ok_items for c in o.components))
        merged_formulas = [
            f"\\xcancel{{{f}}}" if (o.struck_through and r"\xcancel{" not in f and r"\cancel{" not in f) else f
            for o, _, _ in ok_items
            for f in o.formulas
        ]
        merged_charts = [
            ch.model_copy(update={"struck_through": True}) if (o.struck_through and not ch.struck_through) else ch
            for o, _, _ in ok_items
            for ch in o.charts
        ]
        merged_diagrams = [
            d.model_copy(update={"struck_through": True}) if (o.struck_through and not d.struck_through) else d
            for o, _, _ in ok_items
            for d in o.diagrams_json
        ]
        out = EnrichmentFigure(
            components=merged_comps or comps,
            description="\n".join(descs),
            extracted_text="\n\n".join(ext_texts),
            tables=[t for o, _, _ in ok_items for t in o.tables],
            formulas=merged_formulas,
            charts=merged_charts,
            diagrams_json=merged_diagrams,
            diagrams_xml=[x for o, _, _ in ok_items for x in o.diagrams_xml],
            struck_through=all(o.struck_through for o, _, _ in ok_items),
        )
        data = out.model_dump()
        data["diagram_mermaid"] = [m for _, d_mmds, _ in ok_items for m in d_mmds]
        data["chart_mermaid"] = [m for _, _, c_mmds in ok_items for m in c_mmds]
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
    default_model = _resolve_model(model)
    tracker = _UsageTracker(default_model=default_model)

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
    eff_rpm = _env_int("LLM_RPM_LIMIT", 20, minimum=0)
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
                enr = await enrich_figure_async(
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
                comp_label = "+".join(enr.get("components") or []) or enr.get("image_type", "picture")
                _emit(f"Enriched {done_count}/{total}: figure {idx}/{len(figure_blocks)} → {comp_label}")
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


def enrich_figure(image: str | Path | Image.Image, **kwargs: Any) -> dict[str, Any]:
    """Sync wrapper for `enrich_figure_async`."""
    return _run_coro(enrich_figure_async(image, **kwargs))


def enrich(unified_json_path: str | Path, **kwargs: Any) -> Path:
    """Sync wrapper for `enrich_async` (safe in CLI, FastAPI threads, and Jupyter)."""
    return _run_coro(enrich_async(unified_json_path, **kwargs))
