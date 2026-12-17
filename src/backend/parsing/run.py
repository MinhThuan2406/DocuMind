"""End-to-end orchestrator for `backend.parsing` (`pre -> core -> post`)."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any

from backend.parsing.parser.pdf_paddle import parse_with_paddle
from backend.parsing.parser.unify.docling import from_docling
from backend.parsing.parser.unify.paddle import from_paddle
from backend.parsing.parser.unify.utils import SCHEMA_VERSION
from backend.parsing.parser.xml_docling import parse_with_docling
from backend.parsing.post_processing.annotate.notes.run import run_notes
from backend.parsing.post_processing.annotate.strikethrough.run import run_strikethrough
from backend.parsing.post_processing.enrich.run import enrich
from backend.parsing.post_processing.preview import align_word_preview, pdf_pages
from backend.parsing.post_processing.quality.run import run_quality
from backend.parsing.post_processing.render.run import render
from backend.parsing.post_processing.structure.japanese_scan import restore_japanese_scan
from backend.parsing.post_processing.structure.office_math import restore_office_math
from backend.parsing.post_processing.structure.office_text import restore_office_text
from backend.parsing.post_processing.structure.run import normalize_structure
from backend.parsing.post_processing.utils import _configured_api_key
from backend.parsing.pre_processing.inspect.pdf_split import (
    convert_xlsx_to_smart_pdf_with_ranges,
)
from backend.parsing.pre_processing.inspect.pptx_layout import (
    convert_pptx_with_offslide_expansion,
)
from backend.parsing.pre_processing.inspect.run import InspectionResult, inspect
from backend.parsing.pre_processing.inspect.xlsx_cells import CellAnchors
from backend.parsing.pre_processing.normalize import normalize
from backend.parsing.pre_processing.office_com import convert_with_office_com
from backend.parsing.pre_processing.validate import validate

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


def _notes_enabled() -> bool:
    return os.getenv("ENABLE_NOTES", "1").strip().lower() not in ("0", "false", "off")


def _xlsx_comment_anchors(path: Path) -> CellAnchors:
    doc = json.loads(path.read_text(encoding="utf-8"))
    refs = set()
    for block in doc["blocks"]:
        if block["type"] != "comment":
            continue
        payload = block.get("payload") or {}
        if payload.get("sheet_name") and payload.get("cell_ref"):
            refs.add((payload["sheet_name"], payload["cell_ref"]))
    return CellAnchors(refs)


def _order_sheet_comments(blocks: list[dict[str, Any]]) -> None:
    def target(block):
        if block.get("type") == "comment":
            return (block.get("payload") or {}).get("target_block_id")
        return None

    ordered = []
    for key, group in groupby(blocks, target):
        batch = list(group)
        if key and len(batch) > 1 and all(b["provenance"].get("page_no") for b in batch):
            batch.sort(key=lambda b: b["provenance"]["page_no"])
        ordered.extend(batch)
    blocks[:] = ordered
    for order, block in enumerate(blocks, 1):
        block["order"] = order


def _align_xlsx_preview_pages(
    unified_json_path: Path,
    preview_pdf_path: Path,
    sheet_ranges: list[tuple[str, int, int]],
    anchors: CellAnchors | None = None,
) -> None:
    """Align XLSX block & comment `provenance.page_no` to the actual multi-page smart preview PDF."""
    if not sheet_ranges or not unified_json_path.is_file() or not preview_pdf_path.is_file():
        return
    range_by_sheet = {sname: (p0, p1) for sname, p0, p1 in sheet_ranges}
    doc = json.loads(unified_json_path.read_text(encoding="utf-8"))
    blocks = doc.get("blocks") or []
    fitz_doc = None
    try:
        import pymupdf

        fitz_doc = pymupdf.open(str(preview_pdf_path))
    except (ImportError, OSError, RuntimeError, ValueError):
        fitz_doc = None

    table_counts = Counter(
        blk["heading_path"][0] for blk in blocks if blk["type"] == "table" and blk.get("heading_path")
    )
    changed = fitz_doc is not None
    try:
        if fitz_doc is not None:
            doc["document"]["num_pages"] = len(fitz_doc)
            if doc["document"]["parser_backend"] == "xml_docling":
                doc["pages"] = pdf_pages(fitz_doc)
        for blk in blocks:
            hpath = blk.get("heading_path") or []
            sname = hpath[0] if hpath else ""
            if sname not in range_by_sheet:
                continue
            p0, p1 = range_by_sheet[sname]
            prov = blk.setdefault("provenance", {})

            if doc["document"]["parser_backend"] == "xml_docling" and fitz_doc is not None:
                if prov.get("bbox"):
                    prov["sheet_bbox"] = prov["bbox"]
                    prov["bbox"] = None
                if blk["type"] == "table" and table_counts[sname] == 1:
                    extra = []
                    for number in range(p0, p1 + 1):
                        bounds = pymupdf.Rect()
                        for word in fitz_doc[number - 1].get_text("words"):
                            bounds |= pymupdf.Rect(word[:4])
                        if not bounds.is_empty:
                            if number == p0:
                                prov["bbox"] = list(bounds)
                            else:
                                extra.append({"page_no": number, "bbox": list(bounds)})
                    if extra:
                        prov["extra_bboxes"] = extra

            if blk["type"] == "comment" and anchors:
                payload = blk["payload"]
                location = anchors.locations.get((sname, payload.get("cell_ref")))
                if location and p0 <= location[0] <= p1:
                    prov.update(page_no=location[0], page_end=None, bbox=location[1], bbox_source="cell")
                    changed = True
                    continue

            if blk.get("type") == "comment" and p1 > p0 and fitz_doc is not None:
                # Locate the exact page within [p0..p1] for comments on multi-page sheets
                payload = blk.get("payload") or {}
                anchor = str(payload.get("anchor_text") or "")
                # Try searching cell value (after ': ') or row/col token inside the sheet's page range
                queries: list[str] = []
                if ": " in anchor:
                    val_part = anchor.split(": ", 1)[1].strip()
                    if len(val_part) >= 2:
                        queries.append(val_part[:60])
                if "(" in anchor and ")" in anchor:
                    inner = anchor.split("(", 1)[1].split(")", 1)[0]
                    for piece in reversed(inner.split("·")):
                        pt = piece.strip()
                        if len(pt) >= 2:
                            queries.append(pt[:60])

                matched_page: int | None = None
                for q in queries:
                    for pno in range(p0, p1 + 1):
                        if 1 <= pno <= len(fitz_doc):
                            try:
                                if fitz_doc[pno - 1].search_for(q):
                                    matched_page = pno
                                    break
                            except (RuntimeError, ValueError):
                                continue
                    if matched_page is not None:
                        break

                new_pno = matched_page if matched_page is not None else p0
                if prov.get("page_no") != new_pno:
                    prov["page_no"] = new_pno
                    changed = True
            else:
                if prov.get("page_no") != p0:
                    prov["page_no"] = p0
                    changed = True
                new_end = p1 if p1 > p0 else None
                if prov.get("page_end") != new_end:
                    prov["page_end"] = new_end
                    changed = True
    finally:
        if fitz_doc is not None:
            fitz_doc.close()

    if doc["document"]["parser_backend"] == "xml_docling" and changed:
        tables = {b["id"]: b["provenance"] for b in blocks if b["type"] == "table" and b.get("id")}
        for block in blocks:
            if block["type"] != "comment" or block["provenance"].get("bbox_source") == "cell":
                continue
            target = tables.get(block["payload"].get("target_block_id"))
            if not target:
                continue
            prov = block["provenance"]
            for region in [target, *target.get("extra_bboxes", [])]:
                if region["page_no"] == prov["page_no"] and region.get("bbox"):
                    prov.update(bbox=region["bbox"], bbox_source="table")
                    break

    if changed:
        _order_sheet_comments(blocks)
        unified_json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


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
            separate_notes=_notes_enabled(),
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
            use_doc_orientation_classify=False,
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
            synthetic_pages=True,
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
    """Run the full DocuMind parsing pipeline: `validate -> normalize -> inspect -> core -> unify -> post`."""
    t_total = time.perf_counter()
    src_name = Path(input_path).name

    # 1. Pre-parser: validate input -> normalize format -> inspect red flags into outputs/<stem>/
    _emit(on_progress, "pre", "validate", f"Validating {src_name}...")
    t0 = time.perf_counter()
    validate(input_path)
    val_ms = _ms(t0)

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
        n_dirty = len(insp_res.sheet_page_ranges)
        n_clean = len(insp_res.sheet_order) - n_dirty
        _emit(on_progress, "pre", "inspect", f"XLSX split: {n_clean} clean sheet(s), {n_dirty} dirty sheet(s)")
    elif insp_res.red_flags:
        flags = ", ".join(insp_res.red_flags)
        _emit(on_progress, "pre", "inspect", f"Red flags ({flags}) → routed to PDF")
    else:
        _emit(on_progress, "pre", "inspect", f"Clean layout → routed to {insp_res.target_format.upper()}")

    # 2. Core parser + Unify into Unified Schema v1.0.0
    if insp_res.sheet_order:
        unified, parse_ms, unify_ms = _merge_xlsx_sheets(insp_res, on_progress=on_progress)
    elif insp_res.target_format == "pdf":
        _emit(on_progress, "core", "parse", "Parsing PDF via PaddleOCR-VL...")
        t0 = time.perf_counter()
        is_native_pdf = insp_res.source_path.suffix.lower() == ".pdf"
        pad_res = parse_with_paddle(
            insp_res.output_path,
            on_progress=(lambda msg: _emit(on_progress, "core", "parse", msg)) if on_progress else None,
            use_doc_orientation_classify=is_native_pdf,
        )
        parse_ms = _ms(t0)
        t0 = time.perf_counter()
        unified = from_paddle(
            pad_res.data,
            source_file=insp_res.source_path.name,
            source_format="pdf",
            red_flags=insp_res.red_flags,
            pdf_path=insp_res.output_path,
            output_dir=doc_dir,
        )
        if is_native_pdf:
            restore_japanese_scan(unified, insp_res.output_path)
        unify_ms = _ms(t0)
        _emit(on_progress, "core", "unify", f"Unified {len(unified.get('blocks') or [])} blocks from PaddleOCR-VL")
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
            separate_notes=_notes_enabled(),
            red_flags=insp_res.red_flags,
            output_dir=doc_dir,
        )
        unify_ms = _ms(t0)
        _emit(on_progress, "core", "unify", f"Unified {len(unified.get('blocks') or [])} blocks from Docling")

    # 3. Post-parser: Structure -> Annotate (strikethrough) -> VLM enrichment -> Render both Markdown modes
    _emit(on_progress, "post", "structure", "Normalizing structure (overlaps, headers, tables, footnotes)...")
    t0 = time.perf_counter()
    before_blocks = unified.get("blocks") or []
    is_docling_only = (unified.get("document") or {}).get("parser_backend") == "xml_docling"
    unified["blocks"] = normalize_structure(
        before_blocks,
        pages_meta=unified.get("pages") or [],
        merge_tables=not is_docling_only,
        docx_path=insp_res.source_path if insp_res.source_path.suffix.lower() == ".docx" else None,
    )
    strike_enabled = os.getenv("ENABLE_STRIKETHROUGH", "1").strip().lower() not in ("0", "false", "off")
    if not is_docling_only:
        restore_office_text(unified["blocks"], insp_res.source_path)
        restore_office_math(unified, insp_res.source_path, insp_res.output_path, strike=strike_enabled)
    _emit(
        on_progress,
        "post",
        "structure",
        f"Normalized structure ({len(before_blocks)} → {len(unified['blocks'])} blocks)",
    )

    preview_pdf_path = doc_dir / f"{stem}.pdf"
    word_preview = is_docling_only and insp_res.target_format == "docx"
    if word_preview:
        _emit(on_progress, "post", "structure", "Preparing Word preview and comment positions...")
        convert_with_office_com(insp_res.source_path, preview_pdf_path, "pdf")
    structure_ms = _ms(t0)

    unified_json_path = doc_dir / f"{stem}.json"
    unified_json_path.write_text(json.dumps(unified, ensure_ascii=False, indent=2), encoding="utf-8")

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
    if _notes_enabled():
        notes_pdf: Path | None = None
        if word_preview:
            notes_pdf = preview_pdf_path
        elif insp_res.target_format == "pdf" and insp_res.output_path.exists():
            notes_pdf = insp_res.output_path
        elif (doc_dir / f"{stem}_dirty.pdf").exists():
            notes_pdf = doc_dir / f"{stem}_dirty.pdf"
        run_notes(
            unified_json_path,
            source_path=insp_res.source_path,
            pdf_path=notes_pdf,
            on_progress=on_progress,
        )
    use_vlm = do_enrich and bool(_configured_api_key())
    if strike_enabled:
        st_stats = run_strikethrough(
            unified_json_path, source_path=insp_res.source_path, allow_vision=use_vlm,
            on_progress=on_progress, usage_out=annotate_usage,
        )
        found_cnt = st_stats["xml_updated"] + st_stats["direct_wrapped"] + st_stats["vision_annotated"]
        if found_cnt:
            _emit(
                on_progress,
                "post",
                "annotate",
                f"Annotated strikethrough in {found_cnt} block(s) "
                f"(xml={st_stats['xml_updated']}, vec={st_stats['direct_wrapped']}, vlm={st_stats['vision_annotated']})",
            )
    if word_preview:
        align_word_preview(unified_json_path, preview_pdf_path)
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
    if use_vlm:
        enrich(unified_json_path, on_progress=on_progress, usage_out=enrich_usage)
    else:
        reason = "do_enrich=False" if not do_enrich else "missing OPENROUTER_API_KEY"
        _emit(on_progress, "post", "enrich", f"Skipped VLM enrichment and vision checks ({reason})")
    enrich_ms = _ms(t0)

    _emit(on_progress, "post", "render", "Rendering index.md and preview.md...")
    t0 = time.perf_counter()
    dirty_pdf_path = doc_dir / f"{stem}_dirty.pdf"
    clean_xlsx_path = doc_dir / f"{stem}_clean.xlsx"
    if not preview_pdf_path.exists():
        ext = insp_res.source_path.suffix.lower()
        if ext == ".xlsx":
            if dirty_pdf_path.exists() and not clean_xlsx_path.exists():
                shutil.copyfile(dirty_pdf_path, preview_pdf_path)
            else:
                anchors = _xlsx_comment_anchors(unified_json_path)
                _, sheet_ranges = convert_xlsx_to_smart_pdf_with_ranges(
                    insp_res.source_path, preview_pdf_path, anchors=anchors
                )
                _align_xlsx_preview_pages(unified_json_path, preview_pdf_path, sheet_ranges, anchors)
        elif ext == ".pptx":
            convert_pptx_with_offslide_expansion(
                insp_res.source_path,
                preview_pdf_path,
                lambda s, d: convert_with_office_com(s, d, "pdf"),
            )
    index_md_path = render(unified_json_path, mode="index", show_page_markers=show_page_markers)
    preview_md_path = render(unified_json_path, mode="preview", show_page_markers=show_page_markers)
    render_ms = _ms(t0)
    assert isinstance(index_md_path, Path) and isinstance(preview_md_path, Path)
    _emit(on_progress, "post", "render", f"Rendered {index_md_path.name} and {preview_md_path.name}")

    t0 = time.perf_counter()
    quality = run_quality(unified_json_path, preview_pdf_path if preview_pdf_path.is_file() else None)
    quality_ms = _ms(t0)
    _emit(
        on_progress, "post", "quality",
        f"Quality check: {quality['error_count']} error(s), {quality['warning_count']} warning(s)",
    )

    total_in = annotate_usage["input_tokens"] + enrich_usage["input_tokens"]
    total_out = annotate_usage["output_tokens"] + enrich_usage["output_tokens"]
    total_thk = annotate_usage["thinking_tokens"] + enrich_usage["thinking_tokens"]
    total_tok = annotate_usage["total_tokens"] + enrich_usage["total_tokens"]
    total_cost = round(float(annotate_usage["cost_usd"]) + float(enrich_usage["cost_usd"]), 6)

    metrics: dict[str, Any] = {
        "quality": quality,
        "total_latency_ms": _ms(t_total),
        "stages": {
            "pre": {"latency_ms": val_ms + norm_ms + insp_ms},
            "core": {"latency_ms": parse_ms + unify_ms},
            "post": {"latency_ms": structure_ms + annotate_ms + enrich_ms + render_ms + quality_ms},
        },
        "steps": {
            "validate": {"latency_ms": val_ms},
            "normalize": {"latency_ms": norm_ms},
            "inspect": {"latency_ms": insp_ms},
            "parse": {"latency_ms": parse_ms},
            "unify": {"latency_ms": unify_ms},
            "structure": {"latency_ms": structure_ms},
            "annotate": {
                "latency_ms": annotate_ms,
                "calls": annotate_usage["calls"],
                "input_tokens": annotate_usage["input_tokens"],
                "output_tokens": annotate_usage["output_tokens"],
                "thinking_tokens": annotate_usage["thinking_tokens"],
                "cost_usd": annotate_usage["cost_usd"],
            },
            "enrich": {
                "latency_ms": enrich_ms,
                "calls": enrich_usage["calls"],
                "input_tokens": enrich_usage["input_tokens"],
                "output_tokens": enrich_usage["output_tokens"],
                "thinking_tokens": enrich_usage["thinking_tokens"],
                "cost_usd": enrich_usage["cost_usd"],
            },
            "render": {"latency_ms": render_ms},
            "quality": {"latency_ms": quality_ms},
        },
        "tokens": {
            "input": total_in,
            "output": total_out,
            "thinking": total_thk,
            "total": total_tok,
        },
        "cost_usd": total_cost,
        "model": enrich_usage["model"] or annotate_usage["model"] or None,
    }

    return ParsePipelineResult(
        source_path=Path(input_path).resolve(),
        output_dir=doc_dir,
        unified_json_path=unified_json_path,
        index_md_path=index_md_path,
        preview_md_path=preview_md_path,
        red_flags=insp_res.red_flags,
        metrics=metrics,
    )
