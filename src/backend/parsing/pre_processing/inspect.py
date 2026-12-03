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
import zipfile
from dataclasses import dataclass
from pathlib import Path

from backend.parsing.pre_processing.normalize import (
    CANONICAL_EXTS,
    CanonicalFormat,
    convert_with_libreoffice,
    get_target_format,
)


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

            if ext == ".docx":
                xml_targets = [n for n in names if n.startswith("word/") and n.endswith(".xml")]
            else:
                xml_targets = [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")]

            has_omath = has_ole = has_shapes = has_connectors = False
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

            if has_omath:
                flags.append("omath")
            if has_ole:
                flags.append("ole_object")
            if has_shapes:
                flags.append("shapes")
            if has_connectors:
                flags.append("connectors_diagram")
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
    except zipfile.BadZipFile:
        for name in sheet_names:
            sheet_flags[name].append("corrupt_ooxml")

    return {name: tuple(flags) for name, flags in sheet_flags.items() if flags}


def _split_and_convert_xlsx(
    src: Path,
    out_dir: Path,
    sheet_flags: dict[str, tuple[str, ...]],
    *,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> InspectionResult:
    """Convert red-flagged sheets to `<stem>__<sheet>.pdf` (A3 Landscape, fitToWidth=1) and keep clean sheets in `.xlsx`."""
    import openpyxl

    wb = openpyxl.load_workbook(src)
    all_sheets = list(wb.sheetnames)
    dirty_sheets = [s for s in all_sheets if s in sheet_flags]
    clean_sheets = [s for s in all_sheets if s not in sheet_flags]
    wb.close()

    pdf_outputs: list[Path] = []
    sheet_pdfs: list[tuple[str, Path]] = []
    with tempfile.TemporaryDirectory(prefix="xlsx_split_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for sname in dirty_sheets:
            wb_one = openpyxl.load_workbook(src)
            for other in list(wb_one.sheetnames):
                if other != sname:
                    del wb_one[other]
            ws = wb_one[sname]
            ws.sheet_properties.pageSetUpPr.fitToPage = True
            ws.page_setup.fitToWidth = 1
            ws.page_setup.fitToHeight = 0
            ws.page_setup.paperSize = ws.PAPERSIZE_A3
            ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE

            safe_sheet = re.sub(r'[<>:"/\\|?*\s]+', "_", sname).strip("_") or "sheet"
            tmp_xlsx = tmp_root / f"{src.stem}__{safe_sheet}.xlsx"
            wb_one.save(tmp_xlsx)
            wb_one.close()

            pdf_dst = out_dir / f"{src.stem}__{safe_sheet}.pdf"
            convert_with_libreoffice(tmp_xlsx, pdf_dst, "pdf", soffice_path=soffice_path, timeout=timeout)
            pdf_outputs.append(pdf_dst)
            sheet_pdfs.append((sname, pdf_dst))

    all_flags = tuple(dict.fromkeys(f for flist in sheet_flags.values() for f in flist))
    if clean_sheets:
        wb_clean = openpyxl.load_workbook(src)
        for dirty in dirty_sheets:
            del wb_clean[dirty]
        clean_dst = out_dir / f"{src.stem}.xlsx"
        wb_clean.save(clean_dst)
        wb_clean.close()
        return InspectionResult(
            src,
            clean_dst,
            "xlsx",
            converted=True,
            method="openpyxl+libreoffice",
            red_flags=all_flags,
            extra_outputs=tuple(pdf_outputs),
            sheet_order=tuple(all_sheets),
            sheet_pdfs=tuple(sheet_pdfs),
        )

    return InspectionResult(
        src,
        pdf_outputs[0],
        "pdf",
        converted=True,
        method="libreoffice",
        red_flags=all_flags,
        extra_outputs=tuple(pdf_outputs[1:]),
        sheet_order=tuple(all_sheets),
        sheet_pdfs=tuple(sheet_pdfs),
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
            convert_with_libreoffice(src, dst, "pdf", soffice_path=soffice_path, timeout=timeout)
            return InspectionResult(src, dst, "pdf", converted=True, method="libreoffice", red_flags=flags)

    if ext == ".xlsx":
        xlsx_flags = inspect_xlsx_sheet_red_flags(src)
        if xlsx_flags:
            return _split_and_convert_xlsx(
                src, out_dir, xlsx_flags, soffice_path=soffice_path, timeout=timeout
            )

    dst = out_dir / src.name
    if dst.resolve() != src:
        shutil.copy2(src, dst)
    return InspectionResult(src, dst, target_fmt, converted=False, method="passthrough")
