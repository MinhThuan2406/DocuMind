"""End-to-end orchestrator for `backend.parsing` (`pre -> core -> post`)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.parsing.parser.docx_native import parse_docx_native
from backend.parsing.parser.docx_textbox_recovery import recover_docx_overlapping_textboxes
from backend.parsing.parser.markup_source import (
    enrich_html_from_source,
    enrich_markdown_from_source,
    restore_txt_linebreaks,
)
from backend.parsing.parser.ooxml_comments import (
    attach_docx_comments,
    extract_external_image_links,
    resolve_external_image_asset,
)
from backend.parsing.parser.pdf_paddle import parse_with_paddle
from backend.parsing.parser.pdf_source import attach_pdf_annotations, attach_raster_figures, restore_pdf_text_layer
from backend.parsing.parser.pptx_native import parse_pptx_native
from backend.parsing.parser.unify import SCHEMA_VERSION, from_docling, from_paddle
from backend.parsing.parser.xml_docling import parse_with_docling
from backend.parsing.parser.xlsx_native import native_raster_figures, native_xlsx_blocks, native_xlsx_charts
from backend.parsing.post_processing.render.run import render
from backend.parsing.pre_processing.inspect import InspectionResult, inspect
from backend.parsing.pre_processing.normalize import IMAGE_EXTS, normalize

ProgressCallback = Callable[[str, str, str], None]


@dataclass(frozen=True)
class ParsePipelineResult:
    source_path: Path
    output_dir: Path
    unified_json_path: Path
    index_md_path: Path
    preview_md_path: Path
    red_flags: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)


def _emit(cb: ProgressCallback | None, stage: str, action: str, message: str) -> None:
    if cb is not None:
        cb(stage, action, message)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _merge_xlsx_sheets(
    insp: InspectionResult,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Preserve native sheet grids and attach OCR results for visual objects."""
    from backend.parsing.post_processing.render.table import _HTMLTableParser

    doc_dir = insp.output_path.parent
    dirty_pages: list[dict[str, Any]] = []
    visual_by_sheet: dict[str, list[dict[str, Any]]] = {}
    sheet_pages = {sheet: first for sheet, first, _ in insp.sheet_page_ranges}
    parse_ms = 0
    unify_ms = 0

    def read_visuals(pdf_path: Path, page_map: dict[int, str], fallback_sheet: str = "") -> None:
        nonlocal parse_ms, unify_ms
        started = time.perf_counter()
        parsed = parse_with_paddle(
            pdf_path, on_progress=lambda msg: _emit(on_progress, "core", "parse", msg),
        )
        parse_ms += _ms(started)
        started = time.perf_counter()
        # The per-sheet fallback uses separate image directories to avoid name collisions.
        image_dir = doc_dir if page_map else doc_dir / pdf_path.stem
        result = from_paddle(parsed.data, sheet_name=fallback_sheet or None, pdf_path=pdf_path, output_dir=image_dir)
        offset = len(dirty_pages)
        for page in result["pages"]:
            dirty_pages.append({**page, "page_no": page["page_no"] + offset})
        for block in result["blocks"]:
            page = block["provenance"]["page_no"]
            sheet = page_map.get(page, fallback_sheet)
            if not sheet:
                continue
            provenance = block["provenance"]
            provenance["page_no"] += offset
            if provenance.get("page_end") is not None:
                provenance["page_end"] += offset
            if not block["heading_path"] or block["heading_path"][0] != sheet:
                block["heading_path"] = [sheet, *block["heading_path"]]
            path = block["payload"].get("image_path")
            if path and image_dir != doc_dir:
                block["payload"]["image_path"] = (image_dir.relative_to(doc_dir) / path).as_posix()
            visual_by_sheet.setdefault(sheet, []).append(block)
        unify_ms += _ms(started)

    if insp.sheet_page_ranges:
        dirty_pdf = insp.extra_outputs[0] if insp.target_format == "xlsx" else insp.output_path
        page_map = {page: name for name, first, last in insp.sheet_page_ranges for page in range(first, last + 1)}
        _emit(on_progress, "core", "parse", f"Parsing {len(sheet_pages)} visual sheet(s) ({dirty_pdf.name}) via PaddleOCR-VL...")
        read_visuals(dirty_pdf, page_map)
    else:
        for sheet, pdf_path in insp.sheet_pdfs:
            sheet_pages[sheet] = len(dirty_pages) + 1
            _emit(on_progress, "core", "parse", f"Parsing visual sheet {sheet} via PaddleOCR-VL...")
            read_visuals(pdf_path, {}, sheet)

    started = time.perf_counter()
    native = native_xlsx_blocks(insp.source_path, sheet_pages)
    raster = native_raster_figures(insp.source_path, doc_dir, sheet_pages)
    charts = native_xlsx_charts(insp.source_path, sheet_pages)
    merged_blocks: list[dict[str, Any]] = []
    for sheet, blocks in native.items():
        merged_blocks.extend(blocks)
        figures, fully_native = raster.get(sheet, ([], False))
        merged_blocks.extend(figures)
        native_charts = charts.get(sheet, [])
        merged_blocks.extend(native_charts)
        if fully_native:
            continue
        visual_blocks = visual_by_sheet.get(sheet, [])
        crops = sorted((b for b in visual_blocks if b["type"] == "figure"
                        and b["provenance"]["source_label"] == "chart" and b["provenance"].get("bbox")),
                       key=lambda b: (b["provenance"]["page_no"], b["provenance"]["bbox"][1]))
        anchors = [b["payload"]["chart_anchor"] for b in native_charts]
        ends = [b["payload"]["chart_end_row"] for b in native_charts]
        aligned = (bool(native_charts) and len(crops) == len(native_charts) and all(anchors)
                   and all(end is not None and end <= anchor[0] for end, anchor in zip(ends, anchors[1:])))
        if aligned:
            for original, crop in zip(native_charts, crops):
                original["payload"]["image_path"] = crop["payload"]["image_path"]
                original["provenance"].update(page_no=crop["provenance"]["page_no"], bbox=crop["provenance"]["bbox"])
        native_text = {str(value) for block in blocks for value in block["payload"].get("cells", {}).values()}
        for block in visual_blocks:
            kind = block["type"]
            if native_charts and kind == "figure" and block["provenance"]["source_label"] == "chart":
                if not aligned:
                    # Keep unmatched visual evidence without generating competing chart values.
                    block["provenance"]["source_label"] = "xlsx_chart_preview"
                    merged_blocks.append(block)
                continue
            if kind == "table":
                parser = _HTMLTableParser()
                parser.feed(block["payload"].get("html") or "")
                recognized = {c["text"] for row in parser.rows for c in row if c["text"]}
                # The workbook already supplies OCR tables that echo native cells.
                if len(native_text.intersection(recognized)) >= 2:
                    continue
            elif kind not in ("figure", "formula", "code", "caption"):
                continue
            elif kind == "caption" and block["text"] in native_text:
                continue
            merged_blocks.append(block)

    for order, block in enumerate(merged_blocks, 1):
        block["id"] = f"b_{order:04d}"
        block["order"] = order
    unify_ms += _ms(started)
    _emit(on_progress, "core", "unify", f"Merged {len(merged_blocks)} blocks across {len(native)} sheet(s) using native XLSX cells")

    return {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": insp.source_path.stem,
            "source_file": insp.source_path.name,
            "source_format": "xlsx",
            "parser_backend": "xml_xlsx+pdf_paddle" if dirty_pages else "xml_xlsx",
            "sheet_name": None,
            "num_pages": len(dirty_pages) or None,
            "languages": [],
            "red_flags": list(insp.red_flags),
        },
        "pages": dirty_pages,
        "blocks": merged_blocks,
    }, parse_ms, unify_ms


def parse(
    input_path: str | Path,
    *,
    outputs_root: str | Path = "outputs",
    do_enrich: bool = True,
    show_page_markers: bool = True,
    on_progress: ProgressCallback | None = None,
) -> ParsePipelineResult:
    """Run the full DocuMind parsing pipeline: `normalize -> inspect -> core -> unify -> enrich -> render`."""
    t_total = time.perf_counter()
    src_name = Path(input_path).name

    # 1. Pre-parser: normalize format in inputs/ -> inspect red flags into outputs/<stem>/
    _emit(on_progress, "pre", "normalize", f"Normalizing {src_name}...")
    t0 = time.perf_counter()
    norm_res = normalize(input_path)
    norm_ms = _ms(t0)
    if norm_res.converted:
        _emit(on_progress, "pre", "normalize", f"Converted {src_name} → {norm_res.output_path.name}")
    else:
        _emit(on_progress, "pre", "normalize", f"Format ready: {norm_res.output_path.name}")

    _emit(on_progress, "pre", "inspect", "Inspecting layout and red flags...")
    t0 = time.perf_counter()
    insp_res = inspect(norm_res.output_path, outputs_root=outputs_root)
    insp_ms = _ms(t0)
    doc_dir = insp_res.output_path.parent
    stem = insp_res.source_path.stem

    if insp_res.sheet_order:
        n_dirty = len(insp_res.sheet_page_ranges) or len(insp_res.sheet_pdfs)
        n_clean = len(insp_res.sheet_order) - n_dirty
        _emit(on_progress, "pre", "inspect", f"XLSX split: {n_clean} clean sheet(s), {n_dirty} dirty sheet(s)")
    elif insp_res.red_flags:
        flags = ", ".join(insp_res.red_flags)
        route_note = (
            f"{insp_res.target_format.upper()} (native OOXML)"
            if insp_res.method == "native_ooxml"
            else insp_res.target_format.upper()
        )
        _emit(on_progress, "pre", "inspect", f"Red flags ({flags}) → routed to {route_note}")
    else:
        _emit(on_progress, "pre", "inspect", f"Clean layout → routed to {insp_res.target_format.upper()}")

    # 2. Core parser + Unify into Unified Schema v1.0.0
    if insp_res.source_path.suffix.lower() == ".xlsx":
        unified, parse_ms, unify_ms = _merge_xlsx_sheets(insp_res, on_progress=on_progress)
    elif insp_res.target_format == "pdf":
        _emit(on_progress, "core", "parse", "Parsing PDF via PaddleOCR-VL...")
        t0 = time.perf_counter()
        pad_res = parse_with_paddle(
            insp_res.output_path,
            on_progress=(lambda msg: _emit(on_progress, "core", "parse", msg)) if on_progress else None,
        )
        parse_ms = _ms(t0)
        t0 = time.perf_counter()
        unified = from_paddle(
            pad_res.data,
            source_file=insp_res.source_path.name,
            source_format=insp_res.source_path.suffix.lstrip(".").lower() or "pdf",
            red_flags=insp_res.red_flags,
            pdf_path=insp_res.output_path,
            output_dir=doc_dir,
        )
        recovered_cnt = 0
        docx_comments_cnt = 0
        ext_img_cnt = 0
        if insp_res.source_path.suffix.lower() == ".docx":
            import zipfile

            recovered_cnt = recover_docx_overlapping_textboxes(unified, insp_res.source_path)
            docx_comments_cnt = attach_docx_comments(unified, insp_res.source_path)
            with zipfile.ZipFile(insp_res.source_path) as zf:
                ext_imgs = extract_external_image_links(zf, "word/document.xml")
            if ext_imgs:
                blks = unified.setdefault("blocks", [])
                for ext_idx, (rid, target) in enumerate(ext_imgs, start=1):
                    order = len(blks) + 1
                    resolved_img = resolve_external_image_asset(
                        insp_res.source_path.parent, target, doc_dir, "docx_ext", ext_idx
                    )
                    blks.append({
                        "id": f"b_{order:04d}",
                        "order": order,
                        "type": "figure",
                        "heading_path": [],
                        "text": "",
                        "payload": {"caption": "", "image_path": resolved_img, "external_src": target, "ocr_text": ""},
                        "enrichment": None,
                        "provenance": {
                            "page_no": 1,
                            "page_end": None,
                            "bbox": None,
                            "source_backend": "xml_docx",
                            "source_label": "docx_external_image",
                            "source_id": rid,
                        },
                        "include_in_markdown": True,
                    })
                ext_img_cnt = len(ext_imgs)
        unify_ms = _ms(t0)
        msg = f"Unified {len(unified.get('blocks') or [])} blocks from PaddleOCR-VL"
        extras: list[str] = []
        if recovered_cnt:
            extras.append(f"recovered {recovered_cnt} overlapping DOCX textbox(es)")
        if docx_comments_cnt:
            extras.append(f"{docx_comments_cnt} DOCX comment thread(s)")
        if ext_img_cnt:
            extras.append(f"{ext_img_cnt} external image link(s)")
        if Path(input_path).suffix.lower() == ".pdf":
            restored = restore_pdf_text_layer(unified, insp_res.source_path)
            annotations = attach_pdf_annotations(unified, insp_res.source_path)
            extras.extend((f"{restored} native PDF text block(s)", f"{annotations} native PDF annotation(s)"))
        elif Path(input_path).suffix.lower() in IMAGE_EXTS:
            raster_figures = attach_raster_figures(unified, Path(input_path), doc_dir)
            if raster_figures:
                extras.append(f"{raster_figures} source raster figure(s)")
        if extras:
            msg += f" ({', '.join(extras)})"
        _emit(on_progress, "core", "unify", msg)
    elif insp_res.target_format == "docx" and insp_res.method == "native_ooxml":
        _emit(on_progress, "core", "parse", "Parsing DOCX natively from OOXML (including off-page, oMath, footnotes & comments)...")
        t0 = time.perf_counter()
        unified = parse_docx_native(
            insp_res.output_path,
            output_dir=doc_dir,
            red_flags=insp_res.red_flags,
            source_dir=insp_res.source_path.parent,
        )
        parse_ms = _ms(t0)
        unify_ms = 0
        _emit(on_progress, "core", "unify", f"Unified {len(unified.get('blocks') or [])} blocks natively from DOCX")
    elif insp_res.target_format == "pptx":
        _emit(on_progress, "core", "parse", "Parsing PPTX natively from OOXML (including off-canvas & notes)...")
        t0 = time.perf_counter()
        unified = parse_pptx_native(
            insp_res.output_path,
            output_dir=doc_dir,
            red_flags=insp_res.red_flags,
            source_dir=insp_res.source_path.parent,
        )
        parse_ms = _ms(t0)
        unify_ms = 0
        _emit(on_progress, "core", "unify", f"Unified {len(unified.get('blocks') or [])} blocks natively from PPTX")
    else:
        _emit(on_progress, "core", "parse", f"Parsing {insp_res.target_format.upper()} via Docling...")
        t0 = time.perf_counter()
        doc_res = parse_with_docling(insp_res.output_path)
        parse_ms = _ms(t0)
        t0 = time.perf_counter()
        unified = from_docling(
            doc_res.data,
            source_file=insp_res.source_path.name,
            source_format=insp_res.target_format,
            red_flags=insp_res.red_flags,
            output_dir=doc_dir,
        )
        docx_comments_cnt = 0
        markup_cnt = 0
        orig_ext = Path(input_path).suffix.lower()
        if insp_res.source_path.suffix.lower() == ".docx":
            docx_comments_cnt = attach_docx_comments(unified, insp_res.source_path)
        elif orig_ext == ".txt":
            markup_cnt = restore_txt_linebreaks(unified, insp_res.output_path)
        elif insp_res.target_format == "md":
            markup_cnt = enrich_markdown_from_source(unified, insp_res.source_path, doc_dir)
        elif insp_res.target_format == "html":
            markup_cnt = enrich_html_from_source(unified, insp_res.source_path, doc_dir)
        unify_ms = _ms(t0)
        msg = f"Unified {len(unified.get('blocks') or [])} blocks from Docling"
        if docx_comments_cnt:
            msg += f" ({docx_comments_cnt} DOCX comment thread(s) from OOXML)"
        elif markup_cnt:
            msg += f" ({markup_cnt} source structure update(s))"
        _emit(on_progress, "core", "unify", msg)

    verify_usage: dict[str, Any] = {}
    verify_ms = 0
    if do_enrich and insp_res.source_path.suffix.lower() == ".pdf":
        from backend.parsing.post_processing.pdf_text_verify import verify_scan_text

        t0 = time.perf_counter()
        verify_usage = verify_scan_text(
            unified,
            insp_res.output_path,
            lambda msg: _emit(on_progress, "core", "verify", msg),
            source_is_raster=Path(input_path).suffix.lower() in IMAGE_EXTS,
        )
        verify_ms = _ms(t0)

    unified_json_path = doc_dir / f"{stem}.json"
    unified_json_path.write_text(json.dumps(unified, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Post-parser: Annotate (strikethrough) -> VLM enrichment -> Render both Markdown modes
    annotate_usage: dict[str, Any] = {
        "model": "",
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    }
    t0 = time.perf_counter()
    parser_backend = (unified.get("document") or {}).get("parser_backend") or ""
    if parser_backend == "xml_pptx":
        _emit(on_progress, "post", "annotate", "Strikethrough handled natively in PPTX OOXML")
    elif parser_backend == "xml_docx":
        _emit(on_progress, "post", "annotate", "Strikethrough handled natively in DOCX OOXML")
    elif os.getenv("ENABLE_STRIKETHROUGH", "1").strip().lower() not in ("0", "false", "off"):
        from backend.parsing.post_processing.annotate.strikethrough.run import run_strikethrough
        from backend.parsing.post_processing.annotate.strikethrough.xml import ooxml_has_strikethrough

        src_ext = insp_res.source_path.suffix.lower()
        if src_ext in (".docx", ".xlsx") and not ooxml_has_strikethrough(insp_res.source_path):
            _emit(
                on_progress,
                "post",
                "annotate",
                f"No strikethrough tags in {src_ext.lstrip('.').upper()} OOXML → skipped PDF strike scan",
            )
        else:
            st_stats = run_strikethrough(unified_json_path, on_progress=on_progress, usage_out=annotate_usage)
            found_cnt = st_stats["xml_updated"] + st_stats["direct_wrapped"] + st_stats["vision_annotated"]
            if found_cnt:
                _emit(
                    on_progress,
                    "post",
                    "annotate",
                    f"Annotated strikethrough in {found_cnt} block(s) "
                    f"(xml={st_stats['xml_updated']}, vec={st_stats['direct_wrapped']}, vlm={st_stats['vision_annotated']})",
                )
    annotate_ms = _ms(t0)

    enrich_usage: dict[str, Any] = {
        "model": "",
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    }
    t0 = time.perf_counter()
    if do_enrich:
        from backend.parsing.post_processing.enrich.run import enrich

        enrich(unified_json_path, on_progress=on_progress, usage_out=enrich_usage)
    else:
        _emit(on_progress, "post", "enrich", "Skipped enrichment (do_enrich=False)")
    enrich_ms = _ms(t0)

    _emit(on_progress, "post", "render", "Rendering index.md and preview.md...")
    t0 = time.perf_counter()
    index_md_path = render(unified_json_path, mode="index", show_page_markers=show_page_markers)
    preview_md_path = render(unified_json_path, mode="preview", show_page_markers=show_page_markers)
    preview_pdf_path = doc_dir / f"{stem}.pdf"
    dirty_pdf_path = doc_dir / f"{stem}_dirty.pdf"
    clean_xlsx_path = doc_dir / f"{stem}_clean.xlsx"
    if not preview_pdf_path.exists():
        ext = insp_res.source_path.suffix.lower()
        if ext == ".xlsx":
            if dirty_pdf_path.exists() and not clean_xlsx_path.exists():
                import shutil

                shutil.copyfile(dirty_pdf_path, preview_pdf_path)
            else:
                from backend.parsing.pre_processing.inspect import convert_xlsx_to_smart_pdf

                convert_xlsx_to_smart_pdf(insp_res.source_path, preview_pdf_path)
        elif ext in (".docx", ".pptx", ".xls", ".xlsm", ".xlsb", ".ods"):
            from backend.parsing.pre_processing.normalize import convert_with_libreoffice

            convert_with_libreoffice(insp_res.source_path, preview_pdf_path, "pdf")
    render_ms = _ms(t0)
    assert isinstance(index_md_path, Path) and isinstance(preview_md_path, Path)
    _emit(on_progress, "post", "render", f"Rendered {index_md_path.name} and {preview_md_path.name}")

    usage_steps = (verify_usage, annotate_usage, enrich_usage)
    total_in = sum(usage.get("input_tokens", 0) for usage in usage_steps)
    total_out = sum(usage.get("output_tokens", 0) for usage in usage_steps)
    total_thk = sum(usage.get("thinking_tokens", 0) for usage in usage_steps)
    total_tok = total_in + total_out + total_thk
    total_cost = round(sum(float(usage.get("cost_usd", 0)) for usage in usage_steps), 6)

    metrics: dict[str, Any] = {
        "total_latency_ms": _ms(t_total),
        "stages": {
            "pre": {"latency_ms": norm_ms + insp_ms},
            "core": {"latency_ms": parse_ms + unify_ms + verify_ms},
            "post": {"latency_ms": annotate_ms + enrich_ms + render_ms},
        },
        "steps": {
            "normalize": {"latency_ms": norm_ms},
            "inspect": {"latency_ms": insp_ms},
            "parse": {"latency_ms": parse_ms},
            "unify": {"latency_ms": unify_ms},
            "annotate": {
                "latency_ms": annotate_ms,
                "calls": annotate_usage["calls"],
                "cache_hits": annotate_usage.get("cache_hits", 0),
                "input_tokens": annotate_usage["input_tokens"],
                "output_tokens": annotate_usage["output_tokens"],
                "thinking_tokens": annotate_usage["thinking_tokens"],
                "cost_usd": annotate_usage["cost_usd"],
            },
            "enrich": {
                "latency_ms": enrich_ms,
                "calls": enrich_usage["calls"],
                "cache_hits": enrich_usage.get("cache_hits", 0),
                "input_tokens": enrich_usage["input_tokens"],
                "output_tokens": enrich_usage["output_tokens"],
                "thinking_tokens": enrich_usage["thinking_tokens"],
                "cost_usd": enrich_usage["cost_usd"],
            },
            "render": {"latency_ms": render_ms},
        },
        "tokens": {
            "input": total_in,
            "output": total_out,
            "thinking": total_thk,
            "total": total_tok,
        },
        "cost_usd": total_cost,
        "model": enrich_usage["model"] or annotate_usage["model"] or verify_usage.get("model"),
    }
    if verify_ms:
        metrics["steps"]["verify"] = {"latency_ms": verify_ms, **verify_usage}

    return ParsePipelineResult(
        source_path=Path(input_path).resolve(),
        output_dir=doc_dir,
        unified_json_path=unified_json_path,
        index_md_path=index_md_path,
        preview_md_path=preview_md_path,
        red_flags=insp_res.red_flags,
        metrics=metrics,
    )
