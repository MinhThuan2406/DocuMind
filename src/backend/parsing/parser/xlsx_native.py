"""Read workbook cells, formatting and comments independently of sheet OCR."""

from __future__ import annotations

import html
import posixpath
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.utils import get_column_letter

from backend.parsing.parser.ooxml_comments import CommentReply, CommentThread, _build_comment_block
from backend.parsing.parser.unify import _make_block
from backend.parsing.post_processing.enrich.schema import ChartData, ChartSeries
from backend.parsing.post_processing.enrich.utils import json_to_mermaid


def _relationships(archive: ZipFile, part: str) -> dict[str, tuple[str, str]]:
    directory, filename = posixpath.split(part)
    rels = posixpath.join(directory, "_rels", filename + ".rels")
    try:
        root = ET.fromstring(archive.read(rels))
    except KeyError:
        return {}
    return {
        rel.attrib["Id"]: (
            rel.attrib["Type"].rsplit("/", 1)[-1],
            target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(directory, target)),
        )
        for rel in root
        if rel.get("TargetMode") != "External" and (target := rel.get("Target"))
    }


def worksheet_relationships(archive: ZipFile) -> dict[str, dict[str, tuple[str, str]]]:
    part = "xl/workbook.xml"
    workbook_rels = _relationships(archive, part)
    root = ET.fromstring(archive.read(part))
    result = {}
    for sheet in root.findall("{*}sheets/{*}sheet"):
        rid = next((value for key, value in sheet.attrib.items() if key.endswith("}id")), "")
        rel = workbook_rels.get(rid)
        if rel and rel[0] == "worksheet":
            result[sheet.attrib["name"]] = _relationships(archive, rel[1])
    return result


def _cell_value(cell):
    value = cell.value
    if cell.data_type == "f" and not isinstance(value, str):
        return getattr(value, "text", None) or dict(value)
    return str(value)


def _safe_href(target: str) -> str | None:
    href = (target or "").strip()
    if not href:
        return None
    lower = href.lower()
    head = lower.split("/", 1)[0]
    if ":" in head and not lower.startswith(("http://", "https://", "mailto:", "tel:")):
        return None
    return href


def _escape_cell_text(raw: str) -> str:
    return html.escape(raw).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")


def _cell_html(cell) -> str:
    value = cell.value
    if isinstance(value, CellRichText) and not cell.font.strike:
        chunks = []
        for item in value:
            text = _escape_cell_text(str(item))
            chunks.append(f"<del>{text}</del>" if isinstance(item, TextBlock) and item.font.strike else text)
        inner = "".join(chunks)
    else:
        text = _escape_cell_text(str(_cell_value(cell)))
        inner = f"<del>{text}</del>" if cell.font.strike else text
    href = _safe_href(str(cell.hyperlink.target)) if cell.hyperlink is not None and cell.hyperlink.target else None
    if href and inner:
        return f'<a href="{html.escape(href, quote=True)}">{inner}</a>'
    return inner


def _sheet_tables(sheet, page: int | None) -> list[dict]:
    populated = {(c.row, c.column): c for c in sheet._cells.values() if c.value is not None}
    merges = sorted(sheet.merged_cells.ranges, key=lambda m: (m.min_row, m.min_col))
    intervals = sorted({(row, row) for row, _ in populated} | {(m.min_row, m.max_row) for m in merges})
    bands: list[list[int]] = []
    for start, end in intervals:
        if bands and start <= bands[-1][1] + 1:
            bands[-1][1] = max(bands[-1][1], end)
        else:
            bands.append([start, end])

    blocks = []
    for start, end in bands:
        cells = {pos: cell for pos, cell in populated.items() if start <= pos[0] <= end}
        band_merges = [m for m in merges if start <= m.min_row <= end]
        columns = [col for _, col in cells] + [col for m in band_merges for col in (m.min_col, m.max_col)]
        left, right = min(columns), max(columns)
        anchors = {(m.min_row, m.min_col): m for m in band_merges}
        covered = {pos for m in band_merges for pos in m.cells if pos != (m.min_row, m.min_col)}
        rows = []
        for row in range(start, end + 1):
            contents = []
            for col in range(left, right + 1):
                pos = (row, col)
                if pos in covered:
                    continue
                merge, cell = anchors.get(pos), cells.get(pos)
                attrs = ""
                if merge and merge.max_row > row:
                    attrs += f' rowspan="{merge.max_row - row + 1}"'
                if merge and merge.max_col > col:
                    attrs += f' colspan="{merge.max_col - col + 1}"'
                contents.append(f"<td{attrs}>{_cell_html(cell) if cell else ''}</td>")
            rows.append(f"<tr>{''.join(contents)}</tr>")
        cell_range = f"{get_column_letter(left)}{start}:{get_column_letter(right)}{end}"
        hyperlinks = {
            c.coordinate: str(c.hyperlink.target)
            for c in cells.values()
            if c.hyperlink is not None and c.hyperlink.target
        }
        table_payload = {
            "html": f"<table>{''.join(rows)}</table>", "markdown": "", "caption": "",
            "has_merged_cells": bool(band_merges), "image_path": None, "cell_range": cell_range,
            "cells": {c.coordinate: _cell_value(c) for c in cells.values()},
            "merged_ranges": [str(m) for m in band_merges],
        }
        if hyperlinks:
            table_payload["hyperlinks"] = hyperlinks
        blocks.append(_make_block(0, "table", [sheet.title], "", table_payload,
                                  _provenance(page, "xlsx_cells", f"{sheet.title}!{cell_range}")))
    return blocks


def _provenance(page: int | None, label: str, source_id: str) -> dict:
    return {"page_no": page, "page_end": None, "bbox": None, "source_backend": "xml_xlsx",
            "source_label": label, "source_id": source_id}


def _sheet_comments(archive: ZipFile, sheet, relationships, people, page: int | None) -> list[dict]:
    entries = []
    for kind, target in relationships.values():
        if kind == "threadedComment":
            entries.extend(ET.fromstring(archive.read(target)).findall("{*}threadedComment"))
    threads = {}
    locations = {}
    for entry in entries:
        if entry.get("parentId"):
            continue
        comment_id, ref = entry.attrib["id"], entry.attrib["ref"]
        threads[comment_id] = CommentThread(
            comment_id, people.get(entry.get("personId"), ""), entry.get("dT", ""),
            entry.findtext("{*}text", ""), resolved=entry.get("done") in ("1", "true"),
        )
        locations[comment_id] = ref
    for entry in entries:
        parent = threads.get(entry.get("parentId"))
        if parent:
            parent.replies.append(CommentReply(
                people.get(entry.get("personId"), ""), entry.get("dT", ""), entry.findtext("{*}text", ""),
            ))
    threaded_refs = set(locations.values())
    for cell in sheet._cells.values():
        if cell.comment and cell.coordinate not in threaded_refs:
            ref = cell.coordinate
            note_id = f"note_{ref}"
            threads[note_id] = CommentThread(note_id, cell.comment.author, "", cell.comment.text)
            locations[note_id] = ref

    blocks = []
    for comment_id, thread in sorted(threads.items(), key=lambda item: (
        sheet[locations[item[0]]].row, sheet[locations[item[0]]].column,
    )):
        ref = locations[comment_id]
        thread.anchor_text = _cell_value(sheet[ref]) if sheet[ref].value is not None else ""
        label = "xlsx_note" if comment_id.startswith("note_") else "xlsx_thread"
        block = _build_comment_block(thread, page_no=page, heading_path=[sheet.title], source_backend="xml_xlsx",
                                     source_label=label, source_id=f"{sheet.title}!{ref}")
        block["payload"]["cell"] = ref
        blocks.append(block)
    return blocks


def native_xlsx_blocks(source: Path, sheet_pages: dict[str, int]) -> dict[str, list[dict]]:
    workbook = load_workbook(source, rich_text=True)
    result = {}
    try:
        with ZipFile(source) as archive:
            rels = worksheet_relationships(archive)
            people = {}
            for kind, target in _relationships(archive, "xl/workbook.xml").values():
                if kind == "person":
                    people.update({p.get("id"): p.get("displayName", "")
                                   for p in ET.fromstring(archive.read(target)).findall("{*}person")})
            for sheet in workbook.worksheets:
                page = sheet_pages.get(sheet.title)
                heading = _make_block(0, "heading", [sheet.title], sheet.title, {"level": 1},
                                      _provenance(page, "sheet", sheet.title))
                result[sheet.title] = [heading, *_sheet_tables(sheet, page),
                    *_sheet_comments(archive, sheet, rels.get(sheet.title, {}), people, page)]
    finally:
        workbook.close()
    return result


def native_raster_figures(
    source: Path, output_dir: Path, sheet_pages: dict[str, int],
) -> dict[str, tuple[list[dict], bool]]:
    """Read the original pictures and flag sheets whose visual objects are all covered."""
    result = {}
    with ZipFile(source) as archive:
        for sheet_index, (sheet, relationships) in enumerate(worksheet_relationships(archive).items(), 1):
            drawings = [target for kind, target in relationships.values() if kind == "drawing"]
            if sheet not in sheet_pages or len(drawings) != 1:
                continue
            drawing = drawings[0]
            root = ET.fromstring(archive.read(drawing))
            object_tags = {"pic", "sp", "graphicFrame", "grpSp", "cxnSp", "contentPart"}
            objects = [(anchor, node) for anchor in root for node in anchor
                       if node.tag.rsplit("}", 1)[-1] in object_tags]
            pictures = [(anchor, node) for anchor, node in objects if node.tag.endswith("}pic")]
            if not pictures:
                continue
            rels = _relationships(archive, drawing)
            figures = []
            for index, (anchor, pic) in enumerate(pictures, 1):
                blip = pic.find(".//{*}blip")
                rid = next((v for k, v in blip.attrib.items() if k.endswith("}embed")), "") if blip is not None else ""
                rel = rels.get(rid)
                if not rel or rel[0] != "image" or Path(rel[1]).suffix.lower() not in (".png", ".jpeg", ".jpg", ".webp"):
                    continue
                rel_path = Path("imgs") / f"xlsx_sheet{sheet_index}_picture{index}{Path(rel[1]).suffix.lower()}"
                path = output_dir / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(rel[1]))
                col, row = anchor.findtext("{*}from/{*}col"), anchor.findtext("{*}from/{*}row")
                figures.append(_make_block(0, "figure", [sheet], "", {
                    "image_path": rel_path.as_posix(), "caption": "", "ocr_text": "",
                    "anchor_cell": f"{get_column_letter(int(col) + 1)}{int(row) + 1}" if col and row else None,
                }, _provenance(sheet_pages[sheet], "xlsx_picture", f"{sheet}!picture{index}:{rid}")))
            if figures:
                result[sheet] = figures, len(figures) == len(objects)
    return result


_CHART_TYPES = {"barChart": "bar", "lineChart": "line", "pieChart": "pie", "doughnutChart": "donut",
                "areaChart": "area", "scatterChart": "scatter", "bubbleChart": "bubble", "radarChart": "radar"}


def _points(node: ET.Element | None) -> dict[int, str]:
    if node is None:
        return {}
    return {int(point.attrib["idx"]): point.findtext("{*}v", "") for point in node.findall(".//{*}pt")
            if point.get("idx", "").isdigit()}


def _read_chart(archive: ZipFile, path: str) -> ChartData | None:
    chart = ET.fromstring(archive.read(path)).find("{*}chart")
    if chart is None:
        return None
    def title_text(parent: ET.Element | None) -> str:
        title = parent.find("{*}title") if parent is not None else None
        return "".join(t.text or "" for t in title.iter() if t.tag.endswith("}t")) if title is not None else ""

    value_axes = chart.findall("{*}plotArea/{*}valAx")
    category_axis = chart.find("{*}plotArea/{*}catAx")
    parsed = []
    categories: dict[int, str] = {}
    for plot in chart.findall("{*}plotArea/*"):
        kind = plot.tag.rsplit("}", 1)[-1]
        series_nodes = plot.findall("{*}ser")
        if not series_nodes:
            continue
        plot_type = _CHART_TYPES.get(kind, kind.removesuffix("Chart"))
        if kind == "barChart" and plot.find("{*}grouping") is not None:
            grouping = plot.find("{*}grouping").get("val", "")
            if grouping in ("stacked", "percentStacked"):
                plot_type = "stacked_bar"
        for series in series_nodes:
            cat = series.find("{*}cat")
            y = series.find("{*}val")
            labels = _points(cat if cat is not None else series.find("{*}xVal"))
            values = _points(y if y is not None else series.find("{*}yVal"))
            if not values or (labels and any(categories.get(i, label) != label for i, label in labels.items())):
                return None
            categories.update(labels)
            series_name = series.findtext("{*}tx//{*}v", "")
            parsed.append((plot_type, series_name, values))
    if not parsed:
        return None
    indices = sorted(set(categories).union(i for _, _, values in parsed for i in values))
    chart_types = {kind for kind, _, _ in parsed}
    kind = parsed[0][0] if len(chart_types) == 1 else "combo_bar_line" if chart_types == {"bar", "line"} else "combo"
    return ChartData(
        chart_type=kind, title=title_text(chart), labels=[categories.get(i, "") for i in indices],
        x_label=title_text(category_axis), y_label=title_text(value_axes[0]) if value_axes else "",
        y2_label=title_text(value_axes[1]) if len(value_axes) > 1 else "",
        series=[ChartSeries(name=name, values=[values.get(i, "") for i in indices],
                            series_type=plot if kind == "combo_bar_line" and plot in ("bar", "line") else None)
                for plot, name, values in parsed],
    )


def native_xlsx_charts(source: Path, sheet_pages: dict[str, int]) -> dict[str, list[dict]]:
    result = {}
    with ZipFile(source) as archive:
        for sheet, relationships in worksheet_relationships(archive).items():
            charts = []
            for kind, drawing in relationships.values():
                if kind != "drawing":
                    continue
                drawing_rels = _relationships(archive, drawing)
                for anchor in ET.fromstring(archive.read(drawing)):
                    chart = anchor.find("{*}graphicFrame/{*}graphic/{*}graphicData/{*}chart")
                    if chart is None:
                        continue
                    rid = next((v for k, v in chart.attrib.items() if k.endswith("}id")), "")
                    rel = drawing_rels.get(rid)
                    if not rel or rel[0] != "chart":
                        continue
                    data = _read_chart(archive, rel[1])
                    if data is None:
                        continue
                    col = anchor.findtext("{*}from/{*}col")
                    row = anchor.findtext("{*}from/{*}row")
                    end = anchor.findtext("{*}to/{*}row")
                    position = (int(row), int(col)) if row is not None and col is not None else None
                    block = _make_block(0, "figure", [sheet], "", {
                        "caption": data.title, "image_path": "", "ocr_text": "",
                        "anchor_cell": f"{get_column_letter(position[1] + 1)}{position[0] + 1}" if position else None,
                        "chart_part": rel[1], "chart_anchor": list(position) if position else None,
                        "chart_end_row": int(end) if end is not None else None,
                    }, _provenance(sheet_pages.get(sheet), "xlsx_chart", rel[1]))
                    block["enrichment"] = {"image_type": "chart", "charts": [data.model_dump()],
                                           "chart_mermaid": [json_to_mermaid(data)]}
                    charts.append(block)
            if charts:
                result[sheet] = sorted(charts, key=lambda b: b["payload"]["chart_anchor"] or [10**9, 0])
    return result
