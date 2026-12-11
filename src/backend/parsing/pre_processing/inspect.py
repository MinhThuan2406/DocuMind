"""Office red-flag inspection & routing to `outputs/<doc_stem>/`.

Step 2 of `backend.parsing.pre_processing`:
  - Receives a canonical file (`.pdf`, `.docx`, `.xlsx`, `.pptx`, `.md`, `.html`) from `normalize.py`.
  - Creates `outputs/<input_stem>/`.
  - Scans `.docx` / `.pptx` for red flags (oMath, OLE, SmartArt, charts, shapes/connectors):
    clean files are copied to `outputs/<stem>/`; red-flagged files are converted to `.pdf`.
  - Scans `.xlsx` per sheet for drawings, images, charts, SmartArt, or OLE embeddings:
    dirty sheets are converted to `<stem>__<sheet>.pdf` (A3 Landscape, fitToWidth=1);
    clean sheets remain in `<stem>.xlsx`.
  - `.pdf`, `.md`, `.html` are copied directly to `outputs/<stem>/`.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from backend.parsing.pre_processing.normalize import (
    CANONICAL_EXTS,
    CanonicalFormat,
    convert_with_libreoffice,
    get_target_format,
)
from backend.parsing.pre_processing.office_com import convert_with_office_com


@dataclass(frozen=True)
class InspectionResult:
    source_path: Path
    output_path: Path
    target_format: CanonicalFormat
    converted: bool
    method: str
    red_flags: tuple[str, ...] = ()
    extra_outputs: tuple[Path, ...] = ()
    sheet_order: tuple[str, ...] = ()
    sheet_pdfs: tuple[tuple[str, Path], ...] = ()
    sheet_page_ranges: tuple[tuple[str, int, int], ...] = ()


def prepare_doc_output_dir(input_path: str | Path, outputs_root: str | Path = "outputs") -> Path:
    """Create and return `<outputs_root>/<input_stem>/` for storing all outputs of a document."""
    src = Path(input_path)
    safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", src.stem).strip() or "document"
    doc_dir = Path(outputs_root).resolve() / safe_stem
    doc_dir.mkdir(parents=True, exist_ok=True)
    return doc_dir


def inspect_office_red_flags(path: str | Path) -> tuple[str, ...]:
    """Fast ZIP/XML scan (~2-5ms) for DOCX/PPTX elements that Docling XML may drop or distort."""
    src = Path(path)
    ext = src.suffix.lower()
    if ext not in (".docx", ".pptx"):
        return ()

    flags: list[str] = []
    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = zf.namelist()
            if any("/diagrams/" in n for n in names):
                flags.append("smartart")
            if any("/charts/" in n for n in names):
                flags.append("chart")
            if any("/ink/" in n for n in names):
                flags.append("ink")

            if ext == ".docx":
                xml_targets = [n for n in names if n.startswith("word/") and n.endswith(".xml")]
            else:
                xml_targets = [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")]

            has_omath = has_ole = has_shapes = has_connectors = has_ink = False
            for name in xml_targets:
                data = zf.read(name)
                if b"m:oMath" in data or b"a14:m" in data:
                    has_omath = True
                if b"oleObject" in data:
                    has_ole = True
                if ext == ".docx" and (b"wps:wsp" in data or b"v:shape" in data):
                    has_shapes = True
                if ext == ".pptx" and b"p:cxnSp" in data:
                    has_connectors = True
                if b"inkml" in data or b"w:ink" in data:
                    has_ink = True

            if has_omath:
                flags.append("omath")
            if has_ole:
                flags.append("ole_object")
            if has_shapes:
                flags.append("shapes")
            if has_connectors:
                flags.append("connectors_diagram")
            if has_ink and "ink" not in flags:
                flags.append("ink")
    except zipfile.BadZipFile:
        flags.append("corrupt_ooxml")

    return tuple(flags)


def inspect_xlsx_sheet_red_flags(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Inspect each sheet of an .xlsx file for drawings, images, charts, SmartArt, or OLE embeddings."""
    import openpyxl

    src = Path(path)
    if src.suffix.lower() != ".xlsx":
        return {}

    wb = openpyxl.load_workbook(src, read_only=False, data_only=False)
    sheet_names = list(wb.sheetnames)
    sheet_flags: dict[str, list[str]] = {name: [] for name in sheet_names}

    for name in sheet_names:
        ws = wb[name]
        if getattr(ws, "_images", None):
            sheet_flags[name].append("media")
        if getattr(ws, "_charts", None):
            sheet_flags[name].append("chart")
    wb.close()

    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            for idx, name in enumerate(sheet_names, start=1):
                rels_path = f"xl/worksheets/_rels/sheet{idx}.xml.rels"
                if rels_path in names:
                    rels_data = zf.read(rels_path)
                    if b"drawing" in rels_data and "drawings" not in sheet_flags[name]:
                        sheet_flags[name].append("drawings")
                    if b"diagram" in rels_data:
                        sheet_flags[name].append("smartart")
                    if b"oleObject" in rels_data or b"embeddings" in rels_data:
                        sheet_flags[name].append("ole_object")
                    if b"/ink" in rels_data or b"inkml" in rels_data.lower():
                        sheet_flags[name].append("ink")
            if any("/ink/" in n for n in names):
                for name in sheet_names:
                    if "ink" not in sheet_flags[name] and "drawings" in sheet_flags[name]:
                        sheet_flags[name].append("ink")
    except zipfile.BadZipFile:
        for name in sheet_names:
            sheet_flags[name].append("corrupt_ooxml")

    return {name: tuple(flags) for name, flags in sheet_flags.items() if flags}


_SS_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _isolate_xlsx_sheet_preserving_drawings(src: Path, dst: Path, target_sheet: str) -> None:
    """Create a copy of `src` with all sheets except `target_sheet` hidden and A3 Landscape fitToWidth=1 set.

    Edits OOXML directly via `zipfile` instead of `openpyxl.save()` so native Excel AutoShapes,
    connectors, SmartArt, and drawings (`xl/drawings/*`) are preserved 100% intact for LibreOffice.
    """
    ET.register_namespace("", _SS_NS)
    ET.register_namespace("r", _REL_NS)
    ET.register_namespace("mc", "http://schemas.openxmlformats.org/markup-compatibility/2006")
    ET.register_namespace("x14ac", "http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac")

    with zipfile.ZipFile(src, "r") as zin:
        wb_root = ET.fromstring(zin.read("xl/workbook.xml"))
        target_rid: str | None = None
        target_idx = 0
        for idx, sh in enumerate(wb_root.findall(f".//{{{_SS_NS}}}sheet")):
            if sh.attrib.get("name") == target_sheet:
                sh.attrib.pop("state", None)
                target_rid = sh.attrib.get(f"{{{_REL_NS}}}id")
                target_idx = idx
            else:
                sh.attrib["state"] = "hidden"

        for view in wb_root.findall(f".//{{{_SS_NS}}}workbookView"):
            view.attrib["activeTab"] = str(target_idx)

        target_ws_path: str | None = None
        if target_rid and "xl/_rels/workbook.xml.rels" in zin.namelist():
            rels_root = ET.fromstring(zin.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f".//{{{_PKG_REL_NS}}}Relationship"):
                if rel.attrib.get("Id") == target_rid:
                    t = rel.attrib.get("Target", "").lstrip("/")
                    target_ws_path = t if t.startswith("xl/") else f"xl/{t}"
                    break

        ws_bytes: bytes | None = None
        if target_ws_path and target_ws_path in zin.namelist():
            ws_root = ET.fromstring(zin.read(target_ws_path))
            sheet_pr = ws_root.find(f"{{{_SS_NS}}}sheetPr")
            if sheet_pr is None:
                sheet_pr = ET.Element(f"{{{_SS_NS}}}sheetPr")
                ws_root.insert(0, sheet_pr)
            ps_pr = sheet_pr.find(f"{{{_SS_NS}}}pageSetUpPr")
            if ps_pr is None:
                ps_pr = ET.SubElement(sheet_pr, f"{{{_SS_NS}}}pageSetUpPr")
            ps_pr.attrib["fitToPage"] = "1"

            page_setup = ws_root.find(f"{{{_SS_NS}}}pageSetup")
            if page_setup is None:
                page_setup = ET.Element(f"{{{_SS_NS}}}pageSetup")
                # Insert right after pageMargins if present, else before drawing/headerFooter
                insert_at = len(ws_root)
                for idx_c, child in enumerate(list(ws_root)):
                    local = child.tag.split("}")[-1]
                    if local == "pageMargins":
                        insert_at = idx_c + 1
                        break
                    if local in ("headerFooter", "rowBreaks", "colBreaks", "drawing", "legacyDrawing", "extLst"):
                        insert_at = idx_c
                        break
                ws_root.insert(insert_at, page_setup)
            page_setup.attrib["paperSize"] = "8"  # A3
            page_setup.attrib["orientation"] = "landscape"
            page_setup.attrib["fitToWidth"] = "1"
            page_setup.attrib["fitToHeight"] = "0"
            ws_bytes = ET.tostring(ws_root, encoding="utf-8", xml_declaration=True)

        wb_bytes = ET.tostring(wb_root, encoding="utf-8", xml_declaration=True)

        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "xl/workbook.xml":
                    zout.writestr(item, wb_bytes)
                elif target_ws_path and item.filename == target_ws_path and ws_bytes is not None:
                    zout.writestr(item, ws_bytes)
                else:
                    zout.writestr(item, zin.read(item.filename))


def _prepare_tall_paper_xlsx(src: Path, dst: Path) -> None:
    """Create a copy of `src` where every worksheet uses tall continuous paper (420mm x 3500mm, fitToWidth=1).

    Avoids LibreOffice's `SinglePageSheets=true` top-clipping bug while exporting every sheet as
    one continuous unclipped page in a single LibreOffice invocation (preserving all drawings/charts).
    """
    ET.register_namespace("", _SS_NS)
    ET.register_namespace("r", _REL_NS)
    ET.register_namespace("mc", "http://schemas.openxmlformats.org/markup-compatibility/2006")
    ET.register_namespace("x14ac", "http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac")

    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith("xl/worksheets/sheet") and item.filename.endswith(".xml"):
                ws_root = ET.fromstring(data)
                sheet_pr = ws_root.find(f"{{{_SS_NS}}}sheetPr")
                if sheet_pr is None:
                    sheet_pr = ET.Element(f"{{{_SS_NS}}}sheetPr")
                    ws_root.insert(0, sheet_pr)
                ps_pr = sheet_pr.find(f"{{{_SS_NS}}}pageSetUpPr")
                if ps_pr is None:
                    ps_pr = ET.SubElement(sheet_pr, f"{{{_SS_NS}}}pageSetUpPr")
                ps_pr.attrib["fitToPage"] = "1"

                page_setup = ws_root.find(f"{{{_SS_NS}}}pageSetup")
                if page_setup is None:
                    page_setup = ET.Element(f"{{{_SS_NS}}}pageSetup")
                    insert_at = len(ws_root)
                    for idx_c, child in enumerate(list(ws_root)):
                        local = child.tag.split("}")[-1]
                        if local == "pageMargins":
                            insert_at = idx_c + 1
                            break
                        if local in ("headerFooter", "rowBreaks", "colBreaks", "drawing", "legacyDrawing", "extLst"):
                            insert_at = idx_c
                            break
                    ws_root.insert(insert_at, page_setup)
                page_setup.attrib.clear()
                page_setup.attrib["paperWidth"] = "420mm"
                page_setup.attrib["paperHeight"] = "3500mm"
                page_setup.attrib["orientation"] = "portrait"
                page_setup.attrib["fitToWidth"] = "1"
                page_setup.attrib["fitToHeight"] = "0"
                data = ET.tostring(ws_root, encoding="utf-8", xml_declaration=True)
            elif item.filename == "xl/styles.xml":
                # Normalize Excel stacked-vertical cells (textRotation=255) to horizontal wrapped text
                # so LibreOffice Calc (tdf#116220) does not overflow them across adjacent rows.
                styles_root = ET.fromstring(data)
                styles_changed = False
                for align in styles_root.findall(f".//{{{_SS_NS}}}alignment"):
                    if align.attrib.get("textRotation") == "255":
                        align.attrib["textRotation"] = "0"
                        align.attrib["wrapText"] = "1"
                        styles_changed = True
                if styles_changed:
                    data = ET.tostring(styles_root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, data)


def _collect_page_row_cut_guides(page, effective_w: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[float]]:
    """Extract word y-spans, embedded image y-spans, and wide horizontal vector rule y-coords."""
    word_spans = [(float(w[1]) - 0.5, float(w[3]) + 0.5) for w in page.get_text("words")]

    img_spans: list[tuple[float, float]] = []
    for img in page.get_images(full=False):
        for ir in page.get_image_rects(img[0]):
            if ir.height > 4.0 and ir.width > 4.0:
                img_spans.append((float(ir.y0), float(ir.y1)))

    min_rule_w = max(80.0, 0.30 * effective_w)
    h_ys: set[float] = set()
    for d in page.get_drawings():
        for item in d.get("items") or ():
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(p2.y - p1.y) <= 2.0 and abs(p2.x - p1.x) >= min_rule_w:
                    h_ys.add(round(0.5 * (p1.y + p2.y), 1))
            elif kind == "re":
                rr = item[1]
                if rr.width >= min_rule_w:
                    if rr.height <= 2.5:
                        h_ys.add(round(0.5 * (rr.y0 + rr.y1), 1))
                    else:
                        h_ys.add(round(float(rr.y0), 1))
                        h_ys.add(round(float(rr.y1), 1))
    return word_spans, img_spans, sorted(h_ys)


def _find_safe_row_cut(
    word_spans: list[tuple[float, float]],
    img_spans: list[tuple[float, float]],
    h_rule_ys: list[float],
    lo: float,
    hi: float,
    ideal: float,
) -> float | None:
    """Find a safe horizontal cut inside `[lo, hi]` that never slices through any word or image."""

    def _is_safe(y: float) -> bool:
        return not any(y0 < y < y1 for y0, y1 in word_spans) and not any(y0 < y < y1 for y0, y1 in img_spans)

    safe_rules = [y for y in h_rule_ys if lo <= y <= hi and _is_safe(y)]
    if safe_rules:
        return min(safe_rules, key=lambda y: abs(y - ideal))

    # Borderless tall table fallback: midpoint of inter-line gaps between text rows
    merged_rows: list[list[float]] = []
    for y0, y1 in sorted(word_spans):
        if not merged_rows or y0 > merged_rows[-1][1]:
            merged_rows.append([y0, y1])
        else:
            merged_rows[-1][1] = max(merged_rows[-1][1], y1)

    safe_gaps: list[float] = []
    for i in range(len(merged_rows) - 1):
        mid = 0.5 * (merged_rows[i][1] + merged_rows[i + 1][0])
        if lo <= mid <= hi and _is_safe(mid):
            safe_gaps.append(mid)
    if safe_gaps:
        return min(safe_gaps, key=lambda y: abs(y - ideal))
    return None


def _find_whitespace_cuts(
    page,
    *,
    max_page_height: float = 1250.0,
    max_unsplit_height: float = 1600.0,
    target_page_height: float = 950.0,
    min_page_height: float = 300.0,
    min_gap_pt: int = 6,
    white_threshold: int = 252,
    bottom_pad_pt: float = 24.0,
) -> tuple[float, list[tuple[float, float]]]:
    """Trim trailing blank paper and compute vertical (y0, y1) slices.

    Tier 1: prefers 100%-white horizontal bands so charts, diagrams, and medium tables stay whole.
    Tier 2: when a single unbroken block exceeds `max_unsplit_height` (e.g. a 100+ row table),
    cuts cleanly on a safe vector row boundary that never slices through any word or embedded image.
    Returns `(content_width, slices)`.
    """
    import pymupdf

    page_w = float(page.rect.width)
    page_h = float(page.rect.height)

    pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1), colorspace=pymupdf.csGRAY, alpha=False)
    w, h = pix.width, pix.height
    samples = pix.samples
    if h <= 0 or w <= 0:
        return page_w, [(0.0, page_h)]

    # Scan rows once to find blank bands and the bottom-most & right-most ink pixels
    blank_bands: list[tuple[int, int]] = []
    in_band = False
    band_start = 0
    last_ink_y = -1
    max_ink_x = 0
    for y in range(h):
        row = samples[y * w : (y + 1) * w]
        is_white = min(row) >= white_threshold
        if not is_white:
            last_ink_y = y
            # Find right-most non-white pixel in this row
            for x in range(w - 1, max_ink_x, -1):
                if row[x] < white_threshold:
                    max_ink_x = x
                    break
        if is_white and not in_band:
            in_band = True
            band_start = y
        elif not is_white and in_band:
            in_band = False
            if y - band_start >= min_gap_pt:
                blank_bands.append((band_start, y))
    if in_band and h - band_start >= min_gap_pt:
        blank_bands.append((band_start, h))

    if last_ink_y < 0:
        return page_w, [(0.0, min(page_h, max_page_height))]

    scale_x = page_w / float(w)
    scale_y = page_h / float(h)
    effective_h = min(page_h, (last_ink_y + 1) * scale_y + bottom_pad_pt)
    effective_w = min(page_w, max((max_ink_x + 1) * scale_x + 36.0, 595.0))

    if effective_h <= max_page_height:
        return effective_w, [(0.0, effective_h)]

    # Convert pixel-space bands within content height to PDF point-space (midpoint, thickness)
    candidates: list[tuple[float, float]] = [
        (((b0 + b1) * 0.5) * scale_y, (b1 - b0) * scale_y)
        for b0, b1 in blank_bands
        if b0 > 0 and b1 * scale_y < effective_h - 10.0
    ]

    row_guides: tuple[list[tuple[float, float]], list[tuple[float, float]], list[float]] | None = None
    slices: list[tuple[float, float]] = []
    cur_y = 0.0
    while effective_h - cur_y > max_page_height:
        lo = cur_y + min_page_height
        hi = cur_y + max_page_height
        ideal = cur_y + target_page_height

        in_window = [(mid, gap) for mid, gap in candidates if lo <= mid <= hi]
        if in_window:
            # Prefer wider inter-section white bands over narrow label-to-image gaps
            best_mid, _ = max(
                in_window,
                key=lambda item: min(item[1], 36.0) * 10.0 - abs(item[0] - ideal) * 0.15,
            )
            next_y = best_mid
        else:
            # No white gap in window -> extend to first gap after hi if within max_unsplit_height
            after = [mid for mid, _ in candidates if mid > hi]
            next_gap = after[0] if after else effective_h
            if next_gap - cur_y <= max_unsplit_height:
                if not after:
                    break
                next_y = after[0]
            else:
                # Tier 2: giant unbroken block (> max_unsplit_height) -> safe row-boundary cut
                if row_guides is None:
                    row_guides = _collect_page_row_cut_guides(page, effective_w)
                safe_y = _find_safe_row_cut(
                    row_guides[0],
                    row_guides[1],
                    row_guides[2],
                    lo=cur_y + 0.55 * max_page_height,
                    hi=hi,
                    ideal=ideal,
                )
                if safe_y is not None:
                    next_y = safe_y
                elif after:
                    next_y = after[0]
                else:
                    break

        if next_y <= cur_y + 1.0 or next_y >= effective_h - 1.0:
            break
        slices.append((cur_y, next_y))
        cur_y = next_y

    if effective_h - cur_y > 1.0:
        slices.append((cur_y, effective_h))
    return effective_w, (slices or [(0.0, effective_h)])


def _append_sheet_pages_with_smart_split(src_doc, page_idx: int, out_doc) -> tuple[int, int]:
    """Append `src_doc[page_idx]` into `out_doc`, trimming blank paper and splitting at white gaps.

    Returns `(start_page_1based, end_page_1based)` in `out_doc`.
    """
    import pymupdf

    src_page = src_doc[page_idx]
    content_w, slices = _find_whitespace_cuts(src_page)
    start_page = len(out_doc) + 1
    for y0, y1 in slices:
        slice_h = y1 - y0
        new_page = out_doc.new_page(width=content_w, height=slice_h)
        clip = pymupdf.Rect(0.0, y0, content_w, y1)
        new_page.show_pdf_page(pymupdf.Rect(0.0, 0.0, content_w, slice_h), src_doc, page_idx, clip=clip)
    return start_page, len(out_doc)


def convert_xlsx_to_smart_pdf(
    src: Path,
    dst: Path,
    *,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> Path:
    """Export all sheets of an XLSX workbook into a single PDF using tall paper + whitespace splitting."""
    import pymupdf

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xlsx_preview_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tall_xlsx = tmp_root / f"{src.stem}__tall.xlsx"
        tall_pdf = tmp_root / f"{src.stem}__tall.pdf"
        _prepare_tall_paper_xlsx(src, tall_xlsx)
        convert_with_libreoffice(tall_xlsx, tall_pdf, "pdf", soffice_path=soffice_path, timeout=timeout)
        sdoc = pymupdf.open(tall_pdf)
        odoc = pymupdf.open()
        try:
            for i in range(len(sdoc)):
                _append_sheet_pages_with_smart_split(sdoc, i, odoc)
            odoc.save(dst, garbage=3, deflate=True)
        finally:
            sdoc.close()
            odoc.close()
    return dst


def _split_and_convert_xlsx(
    src: Path,
    out_dir: Path,
    sheet_flags: dict[str, tuple[str, ...]],
    *,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> InspectionResult:
    """Convert all red-flagged sheets into a single PDF (`<stem>__dirty.pdf` or `<stem>.pdf`) and keep clean sheets in `.xlsx`.

    Fast path: patches every sheet to tall continuous paper (420mm x 3500mm, fitToWidth=1),
    exports the entire workbook once via LibreOffice (1 page per sheet, zero clipping), then
    trims trailing blank paper and vector-splits tall sheets at 100%-white horizontal gaps into
    one combined PDF while recording `sheet_page_ranges`.
    """
    import openpyxl
    import pymupdf

    wb = openpyxl.load_workbook(src)
    all_sheets = list(wb.sheetnames)
    dirty_sheets = [s for s in all_sheets if s in sheet_flags]
    clean_sheets = [s for s in all_sheets if s not in sheet_flags]
    wb.close()

    merged_pdf = out_dir / f"{src.stem}_dirty.pdf"
    merged_pdf.parent.mkdir(parents=True, exist_ok=True)
    sheet_page_ranges: list[tuple[str, int, int]] = []

    with tempfile.TemporaryDirectory(prefix="xlsx_split_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        used_tall_single_pass = False
        tall_xlsx = tmp_root / f"{src.stem}__tall.xlsx"
        combined_pdf = tmp_root / f"{src.stem}__tall.pdf"
        out_doc = pymupdf.open()
        try:
            _prepare_tall_paper_xlsx(src, tall_xlsx)
            convert_with_libreoffice(
                tall_xlsx,
                combined_pdf,
                "pdf",
                soffice_path=soffice_path,
                timeout=timeout,
            )
            src_doc = pymupdf.open(combined_pdf)
            try:
                if len(src_doc) == len(all_sheets):
                    sheet_to_idx = {name: i for i, name in enumerate(all_sheets)}
                    for sname in dirty_sheets:
                        p0, p1 = _append_sheet_pages_with_smart_split(src_doc, sheet_to_idx[sname], out_doc)
                        sheet_page_ranges.append((sname, p0, p1))
                    used_tall_single_pass = True
            finally:
                src_doc.close()
        except Exception:
            used_tall_single_pass = False

        if not used_tall_single_pass:
            out_doc.close()
            out_doc = pymupdf.open()
            sheet_page_ranges.clear()
            for sname in dirty_sheets:
                safe_sheet = re.sub(r'[<>:"/\\|?*\s]+', "_", sname).strip("_") or "sheet"
                tmp_xlsx = tmp_root / f"{src.stem}__{safe_sheet}.xlsx"
                _isolate_xlsx_sheet_preserving_drawings(src, tmp_xlsx, sname)

                tmp_pdf = tmp_root / f"{src.stem}__{safe_sheet}.pdf"
                convert_with_libreoffice(tmp_xlsx, tmp_pdf, "pdf", soffice_path=soffice_path, timeout=timeout)
                sdoc = pymupdf.open(tmp_pdf)
                try:
                    start_p = len(out_doc) + 1
                    out_doc.insert_pdf(sdoc)
                    sheet_page_ranges.append((sname, start_p, len(out_doc)))
                finally:
                    sdoc.close()

        try:
            out_doc.save(merged_pdf, garbage=3, deflate=True)
        finally:
            out_doc.close()

    all_flags = tuple(dict.fromkeys(f for flist in sheet_flags.values() for f in flist))
    if clean_sheets:
        wb_clean = openpyxl.load_workbook(src)
        for dirty in dirty_sheets:
            del wb_clean[dirty]
        clean_dst = out_dir / f"{src.stem}_clean.xlsx"
        wb_clean.save(clean_dst)
        wb_clean.close()
        return InspectionResult(
            src,
            clean_dst,
            "xlsx",
            converted=True,
            method="openpyxl+libreoffice",
            red_flags=all_flags,
            extra_outputs=(merged_pdf,),
            sheet_order=tuple(all_sheets),
            sheet_pdfs=(),
            sheet_page_ranges=tuple(sheet_page_ranges),
        )

    return InspectionResult(
        src,
        merged_pdf,
        "pdf",
        converted=True,
        method="libreoffice",
        red_flags=all_flags,
        extra_outputs=(),
        sheet_order=tuple(all_sheets),
        sheet_pdfs=(),
        sheet_page_ranges=tuple(sheet_page_ranges),
    )


def inspect(
    input_path: str | Path,
    outputs_root: str | Path = "outputs",
    *,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> InspectionResult:
    """Inspect a canonical file for red flags and write final artifacts into `outputs/<stem>/`."""
    src = Path(input_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Canonical file not found: {src}")

    ext = src.suffix.lower()
    if ext not in CANONICAL_EXTS:
        raise ValueError(f"Expected canonical format {sorted(CANONICAL_EXTS)}, got {ext!r}. Run normalize first.")

    target_fmt = get_target_format(src)
    out_dir = prepare_doc_output_dir(src, outputs_root)

    if ext in (".docx", ".pptx"):
        flags = inspect_office_red_flags(src)
        if flags:
            dst = out_dir / f"{src.stem}.pdf"
            convert_with_office_com(src, dst, "pdf", timeout=timeout)
            return InspectionResult(src, dst, "pdf", converted=True, method="office_com", red_flags=flags)

    if ext == ".xlsx":
        xlsx_flags = inspect_xlsx_sheet_red_flags(src)
        if xlsx_flags:
            return _split_and_convert_xlsx(
                src, out_dir, xlsx_flags, soffice_path=soffice_path, timeout=timeout
            )

    dst = out_dir / src.name
    if dst.resolve() != src:
        shutil.copyfile(src, dst)
    return InspectionResult(src, dst, target_fmt, converted=False, method="passthrough")
