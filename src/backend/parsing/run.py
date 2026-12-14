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
from backend.parsing.parser.ooxml_comments import attach_docx_comments
from backend.parsing.parser.pdf_paddle import parse_with_paddle
from backend.parsing.parser.pptx_native import parse_pptx_native
from backend.parsing.parser.unify import SCHEMA_VERSION, from_docling, from_paddle
from backend.parsing.parser.xml_docling import parse_with_docling
from backend.parsing.post_processing.render.run import render
from backend.parsing.pre_processing.inspect import InspectionResult, inspect
from backend.parsing.pre_processing.normalize import normalize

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
    """Parse clean XLSX sheets via Docling and dirty sheet PDFs via PaddleOCR-VL, then merge in original sheet order."""
    blocks_by_sheet: dict[str, list[dict[str, Any]]] = {}
    doc_dir = insp.output_path.parent
    parse_ms = 0
    unify_ms = 0

    if insp.target_format == "xlsx" and insp.output_path.exists():
        _emit(on_progress, "core", "parse", "Parsing clean XLSX sheets via Docling...")
        t_p = time.perf_counter()
        doc_res = parse_with_docling(insp.output_path)
        parse_ms += _ms(t_p)
        t_u = time.perf_counter()
        u_clean = from_docling(
            doc_res.data,
            source_file=insp.source_path.name,
            source_format="xlsx",
            red_flags=insp.red_flags,
            output_dir=doc_dir,
        )
        for blk in u_clean.get("blocks") or []:
            hpath = blk.get("heading_path") or []
            sname = hpath[0] if hpath else (insp.sheet_order[0] if insp.sheet_order else "Sheet1")
            blocks_by_sheet.setdefault(sname, []).append(blk)
        unify_ms += _ms(t_u)

    dirty_pages: list[dict[str, Any]] = []
    dirty_pdf: Path | None = None
    if insp.sheet_page_ranges:
        dirty_pdf = insp.extra_outputs[0] if insp.target_format == "xlsx" and insp.extra_outputs else insp.output_path

    if dirty_pdf is not None and dirty_pdf.exists():
        n_sheets = len(insp.sheet_page_ranges)
        _emit(on_progress, "core", "parse", f"Parsing {n_sheets} dirty sheet(s) ({dirty_pdf.name}) via PaddleOCR-VL...")
        t_p = time.perf_counter()
        pad_res = parse_with_paddle(
            dirty_pdf,
            on_progress=(lambda msg: _emit(on_progress, "core", "parse", msg)) if on_progress else None,
        )
        parse_ms += _ms(t_p)
        t_u = time.perf_counter()
        u_dirty = from_paddle(
            pad_res.data,
            source_file=dirty_pdf.name,
            source_format="pdf",
            red_flags=insp.red_flags,
            pdf_path=dirty_pdf,
            output_dir=doc_dir,
        )
        dirty_pages = list(u_dirty.get("pages") or [])
        page_to_sheet: dict[int, str] = {}
        for sname, p0, p1 in insp.sheet_page_ranges:
            for pno in range(p0, p1 + 1):
                page_to_sheet[pno] = sname

        for blk in u_dirty.get("blocks") or []:
            pno = int((blk.get("provenance") or {}).get("page_no") or 1)
            sname = page_to_sheet.get(pno) or insp.sheet_page_ranges[0][0]
            hpath = list(blk.get("heading_path") or [])
            if not hpath or hpath[0] != sname:
                blk["heading_path"] = [sname, *hpath]
            blocks_by_sheet.setdefault(sname, []).append(blk)

        for sname, p0, _ in insp.sheet_page_ranges:
            sheet_blocks = blocks_by_sheet.setdefault(sname, [])
            has_sheet_heading = bool(
                sheet_blocks and sheet_blocks[0].get("type") == "heading" and sheet_blocks[0].get("text") == sname
            )
            if not has_sheet_heading:
                sheet_blocks.insert(
                    0,
                    {
                        "id": "b_0000",
                        "order": 0,
                        "type": "heading",
                        "heading_path": [sname],
                        "text": sname,
                        "payload": {"level": 1},
                        "enrichment": None,
                        "provenance": {
                            "page_no": p0,
                            "page_end": None,
                            "bbox": None,
                            "source_backend": "pdf_paddle",
                            "source_label": "sheet",
                            "source_id": sname,
                        },
                        "include_in_markdown": True,
                    },
                )
        unify_ms += _ms(t_u)
    else:
        total_dirty = len(insp.sheet_pdfs)
        for idx, (sname, pdf_path) in enumerate(insp.sheet_pdfs, start=1):
            _emit(on_progress, "core", "parse", f"Parsing dirty sheet {idx}/{total_dirty} ({sname}) via PaddleOCR-VL...")
            t_p = time.perf_counter()
            pad_res = parse_with_paddle(pdf_path)
            parse_ms += _ms(t_p)
            t_u = time.perf_counter()
            u_dirty = from_paddle(
                pad_res.data,
                source_file=pdf_path.name,
                source_format="pdf",
                sheet_name=sname,
                red_flags=insp.red_flags,
                pdf_path=pdf_path,
                output_dir=doc_dir,
            )
            sheet_blocks = u_dirty.get("blocks") or []
            has_sheet_heading = bool(sheet_blocks and sheet_blocks[0].get("type") == "heading" and sheet_blocks[0].get("text") == sname)
            if not has_sheet_heading:
                sheet_blocks.insert(
                    0,
                    {
                        "id": "b_0000",
                        "order": 0,
                        "type": "heading",
                        "heading_path": [sname],
                        "text": sname,
                        "payload": {"level": 1},
                        "enrichment": None,
                        "provenance": {
                            "page_no": 1,
                            "page_end": None,
                            "bbox": None,
                            "source_backend": "pdf_paddle",
                            "source_label": "sheet",
                            "source_id": sname,
                        },
                        "include_in_markdown": True,
                    },
                )
            blocks_by_sheet[sname] = sheet_blocks
            unify_ms += _ms(t_u)

    t_m = time.perf_counter()
    merged_blocks: list[dict[str, Any]] = []
    order = 0
    ordered_names = list(insp.sheet_order) + [s for s in blocks_by_sheet if s not in insp.sheet_order]
    for sname in ordered_names:
        for blk in blocks_by_sheet.get(sname, []):
            order += 1
            blk["id"] = f"b_{order:04d}"
            blk["order"] = order
            merged_blocks.append(blk)
    unify_ms += _ms(t_m)

    _emit(on_progress, "core", "unify", f"Merged {len(merged_blocks)} blocks across {len(ordered_names)} sheet(s)")
    unified = {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": insp.source_path.stem,
            "source_file": insp.source_path.name,
            "source_format": "xlsx",
            "parser_backend": "xml_docling+pdf_paddle",
            "sheet_name": None,
            "num_pages": len(dirty_pages) if dirty_pages else None,
            "languages": [],
            "red_flags": list(insp.red_flags),
        },
        "pages": dirty_pages,
        "blocks": merged_blocks,
    }
    return unified, parse_ms, unify_ms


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
    if insp_res.sheet_order:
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
        if insp_res.source_path.suffix.lower() == ".docx":
            recovered_cnt = recover_docx_overlapping_textboxes(unified, insp_res.source_path)
            docx_comments_cnt = attach_docx_comments(unified, insp_res.source_path)
        unify_ms = _ms(t0)
        msg = f"Unified {len(unified.get('blocks') or [])} blocks from PaddleOCR-VL"
        extras: list[str] = []
        if recovered_cnt:
            extras.append(f"recovered {recovered_cnt} overlapping DOCX textbox(es)")
        if docx_comments_cnt:
            extras.append(f"{docx_comments_cnt} DOCX comment thread(s)")
        if extras:
            msg += f" ({', '.join(extras)} from OOXML)"
        _emit(on_progress, "core", "unify", msg)
    elif insp_res.target_format == "docx" and insp_res.method == "native_ooxml":
        _emit(on_progress, "core", "parse", "Parsing DOCX natively from OOXML (including off-page, oMath, footnotes & comments)...")
        t0 = time.perf_counter()
        unified = parse_docx_native(
            insp_res.output_path,
            output_dir=doc_dir,
            red_flags=insp_res.red_flags,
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
        if insp_res.source_path.suffix.lower() == ".docx":
            docx_comments_cnt = attach_docx_comments(unified, insp_res.source_path)
        unify_ms = _ms(t0)
        msg = f"Unified {len(unified.get('blocks') or [])} blocks from Docling"
        if docx_comments_cnt:
            msg += f" ({docx_comments_cnt} DOCX comment thread(s) from OOXML)"
        _emit(on_progress, "core", "unify", msg)

    verify_usage: dict[str, Any] = {}
    verify_ms = 0
    if do_enrich and insp_res.source_path.suffix.lower() == ".pdf":
        from backend.parsing.post_processing.pdf_text_verify import verify_scan_text

        t0 = time.perf_counter()
        verify_usage = verify_scan_text(
            unified, insp_res.output_path, lambda msg: _emit(on_progress, "core", "verify", msg),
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
