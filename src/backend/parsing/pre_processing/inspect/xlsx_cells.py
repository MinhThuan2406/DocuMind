"""Locate commented cells in a separate, color-coded LibreOffice export."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl
import pymupdf
from openpyxl.cell.cell import MergedCell
from openpyxl.styles import PatternFill

from backend.parsing.pre_processing.normalize import convert_with_libreoffice

CellKey = tuple[str, str]
CellRects = dict[CellKey, pymupdf.Rect]


def _mark_cells(src: Path, dst: Path, refs: set[CellKey]) -> dict[str, CellKey]:
    wb = openpyxl.load_workbook(src, rich_text=True)
    markers = {}
    try:
        for sheet, ref in sorted(refs):
            if sheet not in wb.sheetnames or wb[sheet].sheet_state != "visible":
                continue
            ws = wb[sheet]
            cell = ws[ref]
            if isinstance(cell, MergedCell):
                area = next(area for area in ws.merged_cells.ranges if ref in area)
                cell = ws.cell(area.min_row, area.min_col)
            color = f"{0xE10920 + len(markers):06X}"
            cell.fill = PatternFill("solid", fgColor="FF" + color)
            markers[color] = (sheet, ref)
        if markers:
            wb.save(dst)
    finally:
        wb.close()
    return markers


def _rgb(shape) -> str | None:
    fill = shape.get("fill")
    if fill and len(fill) == 3:
        return "".join(f"{round(v * 255):02X}" for v in fill)
    return None


def _match_cells(original, marked, sheet: str, markers: dict[str, CellKey]) -> CellRects:
    if original.rect != marked.rect or original.get_text("words") != marked.get_text("words"):
        return {}
    existing = {_rgb(shape) for shape in original.get_drawings()}
    matches = defaultdict(list)
    for shape in marked.get_drawings():
        color = _rgb(shape)
        if color in existing or color not in markers or markers[color][0] != sheet:
            continue
        items = shape["items"]
        rect = shape["rect"]
        if len(items) == 1 and items[0][0] == "re" and not rect.is_empty and rect in original.rect:
            matches[markers[color]].append(rect)
    return {key: boxes[0] for key, boxes in matches.items() if len(boxes) == 1}


@dataclass
class CellAnchors:
    refs: set[CellKey]
    locations: dict[CellKey, tuple[int, list[float]]] = field(default_factory=dict)

    def measure(
        self, src: Path, pdf, sheets: list[str], *, soffice_path: str | None, timeout: int
    ) -> dict[int, CellRects]:
        if not self.refs or len(pdf) != len(sheets):
            return {}
        marked = src.with_name("cell_markers.xlsx")
        try:
            markers = _mark_cells(src, marked, self.refs)
            if not markers:
                return {}
            dst = marked.with_suffix(".pdf")
            convert_with_libreoffice(marked, dst, "pdf", soffice_path=soffice_path, timeout=timeout)
            with pymupdf.open(dst) as probe:
                if len(probe) != len(pdf):
                    return {}
                return {i: _match_cells(pdf[i], probe[i], sheet, markers) for i, sheet in enumerate(sheets)}
        except Exception:
            logging.getLogger(__name__).warning("Could not measure XLSX comment cells", exc_info=True)
            return {}

    def project(self, cells: CellRects, page_no: int, clip: pymupdf.Rect) -> None:
        for key, rect in cells.items():
            # PDF row boundaries can differ from rounded split coordinates by a fraction of a point.
            if rect.y0 >= clip.y0 - 0.1 and rect.y1 <= clip.y1 + 0.1:
                visible = rect & clip
                if not visible.is_empty:
                    self.locations[key] = (
                        page_no,
                        [visible.x0, visible.y0 - clip.y0, visible.x1, visible.y1 - clip.y0],
                    )
