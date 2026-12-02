from __future__ import annotations

import io
import math
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pypdfium2 as pdfium

from src.adapters.env_check import find_soffice
from src.adapters.office import PPTX_PART, XLSX_PART
from src.adapters.ooxml import (
    OFFICE_PARTS,
    office_format,
    qname,
    required_targets,
    rewrite_package,
    xml_part,
    xpath,
)
from src.adapters.routing import RoutingPlan
from src.models.ir import SourceRef


class OfficeRenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class RenderedPage:
    source_file: str
    local_page: int
    width_pt: float
    height_pt: float
    png: bytes
    dpi: int
    slide: int | None = None
    sheet: str | None = None

    def source_ref(self, bbox: Sequence[float] | None = None) -> SourceRef:
        if bbox is None:
            bbox = (0, 0, self.width_pt, self.height_pt)
        if len(bbox) != 4 or not all(math.isfinite(coord) for coord in bbox):
            raise ValueError("Expected four finite bounding-box coordinates")
        x0, y0, x1, y1 = bbox
        if not (0 <= x0 <= x1 <= self.width_pt and 0 <= y0 <= y1 <= self.height_pt):
            raise ValueError("Bounding box is outside the rendered page")
        return SourceRef(
            file=self.source_file,
            page=self.slide or self.local_page,
            slide=self.slide,
            sheet=self.sheet,
            bbox=[round(coord, 2) or 0.0 for coord in bbox],
        )


def expand_docx_pages(plan: RoutingPlan, pages: Sequence[RenderedPage]) -> RoutingPlan:
    if (
        plan.doc_type != "docx"
        or plan.unit_kind != "document"
        or plan.units[0].route != "vlm_sangfor"
    ):
        raise ValueError("Expected a DOCX plan delegated to full-document rendering")
    if not pages or any(
        page.sheet is not None or page.slide is not None for page in pages
    ):
        raise ValueError("Expected rendered DOCX pages")
    unit = plan.units[0]
    return replace(
        plan,
        unit_kind="page",
        units=tuple(
            replace(
                unit,
                number=page.local_page,
                width_pt=page.width_pt,
                height_pt=page.height_pt,
            )
            for page in pages
        ),
    )


def _pptx_copy(
    package: ZipFile, target: Path, selected: Iterable[int] | None
) -> tuple[int, ...]:
    all_slides = tuple(required_targets(package, PPTX_PART, "./p:sldIdLst/p:sldId"))
    selection = (
        set(range(1, len(all_slides) + 1)) if selected is None else set(selected)
    )
    if not selection <= set(range(1, len(all_slides) + 1)):
        raise ValueError("Requested slide outside the presentation")
    replacements = {}
    kept = []
    for index, (_, part) in enumerate(all_slides, start=1):
        if index not in selection:
            continue
        slide = xml_part(package, part)
        if slide.get("show") in {"0", "false"}:
            if selected is None:
                continue
            # Explicitly requested hidden slides are unhidden so LibreOffice prints them.
            del slide.attrib["show"]
            replacements[part] = slide
        kept.append(index)
    if kept:
        presentation = xml_part(package, PPTX_PART)
        slide_ids = presentation.find(qname("p:sldIdLst"))
        for index, slide_id in enumerate(list(slide_ids), start=1):
            if index not in kept:
                slide_ids.remove(slide_id)
        replacements[PPTX_PART] = presentation
        rewrite_package(package, target, replacements)
    return tuple(kept)


def _xlsx_copy(package: ZipFile, target: Path, sheet: str) -> int:
    workbook = xml_part(package, XLSX_PART)
    sheets = xpath(workbook, "./x:sheets/x:sheet")
    chosen = next(
        (i for i, node in enumerate(sheets) if node.get("name") == sheet), None
    )
    if chosen is None:
        raise ValueError(f"Unknown worksheet: {sheet!r}")
    parts = tuple(
        part for _, part in required_targets(package, XLSX_PART, "./x:sheets/x:sheet")
    )
    part = parts[chosen]
    worksheet = xml_part(package, part)

    # Keeping other sheets hidden preserves formula references and drawing parts.
    for index, node in enumerate(sheets):
        node.set("state", "visible" if index == chosen else "hidden")
    for view in xpath(workbook, "./x:bookViews/x:workbookView"):
        view.set("activeTab", str(chosen))
        view.set("firstSheet", str(chosen))
    # LibreOffice still prints hidden sheets that define their own print area.
    for name in xpath(workbook, "./x:definedNames/x:definedName"):
        if name.get("name") == "_xlnm.Print_Area" and name.get("localSheetId") not in (
            None,
            str(chosen),
        ):
            name.getparent().remove(name)
    if worksheet.tag == qname("x:chartsheet"):
        rewrite_package(package, target, {XLSX_PART: workbook})
        return len(sheets)
    if worksheet.tag != qname("x:worksheet"):
        raise OfficeRenderError(f"Sheet part is not printable: {sheet!r}")
    sheet_props = worksheet.find(qname("x:sheetPr"))
    if sheet_props is None:
        sheet_props = worksheet.makeelement(qname("x:sheetPr"))
        worksheet.insert(0, sheet_props)
    setup_props = sheet_props.find(qname("x:pageSetUpPr"))
    if setup_props is None:
        setup_props = sheet_props.makeelement(qname("x:pageSetUpPr"))
        sheet_props.append(setup_props)
    setup_props.set("fitToPage", "1")
    setup = worksheet.find(qname("x:pageSetup"))
    if setup is None:
        setup = worksheet.makeelement(qname("x:pageSetup"))
        precedes = {
            qname(f"x:{name}")
            for name in (
                "headerFooter",
                "rowBreaks",
                "colBreaks",
                "customProperties",
                "cellWatches",
                "ignoredErrors",
                "smartTags",
                "drawing",
                "legacyDrawing",
                "legacyDrawingHF",
                "picture",
                "oleObjects",
                "controls",
                "webPublishItems",
                "tableParts",
                "extLst",
            )
        }
        next_item = next((item for item in worksheet if item.tag in precedes), None)
        if next_item is None:
            worksheet.append(setup)
        else:
            next_item.addprevious(setup)
    setup.set("fitToWidth", "1")
    setup.set("fitToHeight", "0")
    rewrite_package(package, target, {XLSX_PART: workbook, part: worksheet})
    return len(sheets)


def _convert(source: Path, directory: Path, program: str, timeout: float) -> Path:
    command = [
        program,
        f"-env:UserInstallation={(directory / 'lo-profile').as_uri()}",
        "--headless",
        "--norestore",
        "--convert-to",
        "pdf",
        "--outdir",
        str(directory),
        str(source),
    ]
    output = directory / source.with_suffix(".pdf").name
    detail = "No PDF output"
    for _ in range(2):
        output.unlink(missing_ok=True)
        try:
            result = subprocess.run(
                command,
                cwd=directory,
                timeout=timeout,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired:
            detail = f"LibreOffice exceeded the {timeout:g}s timeout"
            continue
        except OSError as error:
            raise OfficeRenderError(f"Cannot start LibreOffice: {error}") from error
        if result.returncode == 0 and output.is_file() and output.stat().st_size:
            return output
        detail = (
            result.stderr.strip()
            or result.stdout.strip()
            or f"LibreOffice exit code {result.returncode}"
        )[:500]
    raise OfficeRenderError(detail)


def render_office(
    path: str | Path,
    *,
    sheet: str | None = None,
    slides: Iterable[int] | None = None,
    soffice: str | Path | None = None,
    dpi: int = 200,
    page_count_hint: int | None = None,
    timeout: float | None = None,
) -> tuple[RenderedPage, ...]:
    source = Path(path).resolve()
    doc_type = office_format(source)
    if doc_type not in OFFICE_PARTS:
        raise ValueError("Office rendering requires DOCX, XLSX or PPTX")
    if (doc_type == "xlsx") != (sheet is not None) or (
        slides is not None and doc_type != "pptx"
    ):
        raise ValueError(
            "Specify a sheet for XLSX only, or slide numbers for PPTX only"
        )
    if dpi < 200 or (timeout is not None and timeout <= 0):
        raise ValueError("Render DPI must be at least 200 and timeout must be positive")
    with TemporaryDirectory(prefix="documind-office-") as temp:
        directory = Path(temp).resolve()
        render_input = directory / source.name
        slide_map = ()
        unit_count = page_count_hint or 0
        with ZipFile(source) as package:
            if doc_type == "pptx":
                slide_map = _pptx_copy(package, render_input, slides)
                if not slide_map:
                    return ()
                unit_count = max(unit_count, len(slide_map))
            elif doc_type == "xlsx":
                unit_count = max(unit_count, _xlsx_copy(package, render_input, sheet))
            else:
                app_part = "docProps/app.xml"
                if app_part in package.namelist():
                    count = xml_part(package, app_part).findtext("{*}Pages", "")
                    if count.isdecimal():
                        unit_count = max(unit_count, int(count))
                shutil.copyfile(source, render_input)
        program = find_soffice(soffice)
        if program is None:
            raise OfficeRenderError("LibreOffice (soffice) was not found")
        output = _convert(
            render_input,
            directory,
            program,
            timeout if timeout is not None else 180 if unit_count > 50 else 60,
        )
        pages = []
        try:
            with pdfium.PdfDocument(output) as document:
                if len(document) == 0 or (
                    slide_map and len(document) != len(slide_map)
                ):
                    raise OfficeRenderError(
                        "LibreOffice PDF page count does not match the render request"
                    )
                for index in range(len(document)):
                    page = document[index]
                    try:
                        width, height = page.get_size()
                        bitmap = page.render(scale=dpi / 72)
                        try:
                            png = io.BytesIO()
                            bitmap.to_pil().convert("RGB").save(
                                png, format="PNG", dpi=(dpi, dpi)
                            )
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
                    pages.append(
                        RenderedPage(
                            source.name,
                            index + 1,
                            round(width, 2),
                            round(height, 2),
                            png.getvalue(),
                            dpi,
                            slide_map[index] if slide_map else None,
                            sheet,
                        )
                    )
        except pdfium.PdfiumError as error:
            raise OfficeRenderError("LibreOffice produced an unreadable PDF") from error
        return tuple(pages)


def render_routed_office_unit(
    path: str | Path,
    plan: RoutingPlan,
    number: int,
    *,
    soffice: str | Path | None = None,
) -> tuple[RoutingPlan, tuple[RenderedPage, ...]]:
    if plan.doc_type not in OFFICE_PARTS or plan.unit_kind == "page":
        raise ValueError("Expected an Office plan before rendering")
    unit = next((unit for unit in plan.units if unit.number == number), None)
    if unit is None:
        raise ValueError(f"No {plan.unit_kind} unit {number}")
    if not unit.needs_render:
        return plan, ()
    try:
        pages = render_office(
            path,
            sheet=unit.name if plan.unit_kind == "sheet" else None,
            slides=(number,) if plan.unit_kind == "slide" else None,
            page_count_hint=len(plan.units),
            soffice=soffice,
        )
        if not pages:
            raise OfficeRenderError("The requested Office unit has no visible pages")
    except OfficeRenderError as error:
        fallback = plan.fallback(
            number,
            "office_render_unavailable",
            str(error),
            keep_region_ids=unit.embedded_region_ids,
        )
        return fallback, ()
    if plan.doc_type == "docx" and unit.route == "vlm_sangfor":
        plan = expand_docx_pages(plan, pages)
    return plan, pages
