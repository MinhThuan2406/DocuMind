from __future__ import annotations

import re
from typing import Any

from src.markdown import (
    _BULLET,
    _HEADINGS,
    _NUMBERED_ITEM,
    _cell_text,
    _deprecated,
    _footnote,
    _gfm_cell,
    _newlines,
    _normalize_text,
    _page_number,
    _table_markdown,
    _with_refs,
)
from src.models import Diagram, Element, Table, TableCell, UnifiedDocumentIR


def _bench_table_markdown(table: Table) -> str:
    """Render a table as HTML when merged cells exist, otherwise as a GFM pipe table."""
    if any(cell.rowspan > 1 or cell.colspan > 1 for cell in table.cells):
        if table.html and table.html.strip():
            return table.html.strip()
        return _table_markdown(table)

    repeated = set(table.metadata.get("repeated_header_rows") or ())
    cells_by_row: dict[int, list[TableCell]] = {}
    for cell in sorted(table.cells, key=lambda c: (c.row, c.col)):
        if cell.row not in repeated and not _deprecated(cell):
            cells_by_row.setdefault(cell.row, []).append(cell)

    first_row = next(iter(cells_by_row), None)
    if first_row is None:
        return ""

    def row_markdown(cells: list[TableCell]) -> str:
        texts = {cell.col: _gfm_cell(_cell_text(cell)) for cell in cells}
        return (
            "| "
            + " | ".join(texts.get(col, "") for col in range(table.num_cols))
            + " |"
        )

    separator = "| " + " | ".join(["---"] * table.num_cols) + " |"
    return "\n".join(
        [
            row_markdown(cells_by_row[first_row]),
            separator,
            *(
                row_markdown(cells)
                for row, cells in cells_by_row.items()
                if row != first_row
            ),
        ]
    )


def _bench_element_block(
    element: Element,
    tables: dict[str, Table],
    diagrams: dict[str, Diagram],
) -> str:
    del diagrams
    kind, metadata = element.type, element.metadata
    if kind == "code":
        text = _newlines(element.text).strip("\n")
        length = max((len(run) for run in re.findall(r"`+", text)), default=0)
        fence = "`" * max(3, length + 1)
        language = metadata.get("language", "")
        language = (
            language
            if isinstance(language, str) and re.fullmatch(r"[\w+.-]*", language)
            else ""
        )
        return f"{fence}{language}\n{text}\n{fence}"
    if kind == "formula":
        latex = metadata.get("latex")
        if latex:
            return f"$$\n{latex}\n$$"
        return element.text.strip()
    if metadata.get("footnotes"):
        return "\n\n".join(_footnote(note) for note in metadata["footnotes"])

    text = _normalize_text(
        _with_refs(element.text, metadata.get("footnote_refs")),
        join_lines=kind == "text",
    )
    if kind in _HEADINGS:
        text = " ".join(text.split()).translate(str.maketrans("<>", "＜＞"))
        if not text:
            return ""
        level = metadata.get("heading_level")
        level = level if type(level) is int else 1
        return f"**{text}**" if level > 4 else f"{'#' * max(1, level)} {text}"
    if kind == "callout":
        label = metadata.get("callout_kind")
        label = _normalize_text(label) if isinstance(label, str) else ""
        body = (
            text.removeprefix(label).lstrip(" :：\n")
            if label and text.startswith(label)
            else text
        )
        quote_lines = [f"> {line}" if line else ">" for line in body.splitlines()]
        if not label:
            return "\n".join(quote_lines)
        return (
            "\n".join([f"> **{label}**", ">", *quote_lines])
            if body
            else f"> **{label}**"
        )
    if kind == "list_item" and text:
        first_line, separator, rest = text.partition("\n")
        numbered = _NUMBERED_ITEM.match(first_line)
        if numbered:
            marker, item = numbered.groups()
            return f"{marker}. {item}{separator}{rest}"
        list_marker = _normalize_text(metadata.get("list_marker") or "")
        numbered_marker = _NUMBERED_ITEM.fullmatch(list_marker)
        if numbered_marker and not numbered_marker[2]:
            return f"{numbered_marker[1]}. {text}"
        if list_marker.strip("-*+•●・▪") and not text.startswith(list_marker):
            text = f"{list_marker} {text}"
        if text.startswith(("[x] ", "[ ] ", "[X] ")):
            return f"- {text}"
        return f"- {_BULLET.sub('', text, count=1)}"
    if kind == "table":
        table = tables.get(element.table_id)
        return _bench_table_markdown(table) if table is not None else ""
    if kind in ("figure", "chart"):
        return text
    return text


def _is_furniture(element: Element) -> bool:
    return bool(
        element.type in ("page_header", "page_footer")
        or element.metadata.get("is_running_furniture")
    )


def _page_metadata_map(ir: UnifiedDocumentIR) -> dict[int, dict[str, Any]]:
    pages = ir.metadata.model_extra.get("pages") or []
    return {
        page.get("number", index): page for index, page in enumerate(pages, start=1)
    }


def bench_ir_to_markdown(
    ir: UnifiedDocumentIR,
    *,
    include_furniture: bool = False,
    skip_non_technical: bool = False,
    html_tables: bool = False,
) -> str:
    """Render UnifiedDocumentIR to clean Markdown for leaderboard evaluation."""
    page_metadata = _page_metadata_map(ir)
    tables = {table.id: table for table in ir.tables if not _deprecated(table)}
    diagrams = {
        diagram.id: diagram for diagram in ir.diagrams if not _deprecated(diagram)
    }
    blocks: list[str] = []
    for element in ir.elements:
        if _deprecated(element):
            continue
        if skip_non_technical and page_metadata.get(_page_number(element), {}).get(
            "is_non_technical_page"
        ):
            continue
        if not include_furniture and _is_furniture(element):
            continue
        table = (
            tables.get(element.table_id)
            if html_tables and element.type == "table"
            else None
        )
        rendered = (table.html if table else None) or _bench_element_block(
            element, tables, diagrams
        )
        if rendered:
            blocks.append(rendered)
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_ir_blocks(
    ir: UnifiedDocumentIR,
    *,
    include_furniture: bool = False,
) -> dict[str, Any]:
    """Export UnifiedDocumentIR blocks, bounding boxes, and page_size_pt cleanly."""
    page_metadata = _page_metadata_map(ir)
    tables = {table.id: table for table in ir.tables if not _deprecated(table)}
    diagrams = {
        diagram.id: diagram for diagram in ir.diagrams if not _deprecated(diagram)
    }
    pages_out: list[dict[str, Any]] = []
    page_sizes_pt: dict[int, list[float] | None] = {}
    for page_no, info in sorted(page_metadata.items()):
        w = info.get("width_pt")
        h = info.get("height_pt")
        size = [float(w), float(h)] if w is not None and h is not None else None
        page_sizes_pt[page_no] = size
        pages_out.append(
            {
                "page": page_no,
                "page_size_pt": size,
                "render_dpi": info.get("render_dpi"),
                "route": info.get("route"),
            }
        )

    blocks_out: list[dict[str, Any]] = []
    for element in ir.elements:
        if _deprecated(element):
            continue
        furniture = _is_furniture(element)
        if not include_furniture and furniture:
            continue
        page_no = _page_number(element)
        table = tables.get(element.table_id) if element.table_id else None
        blocks_out.append(
            {
                "id": element.id,
                "type": element.type,
                "layout_label": element.metadata.get("layout_label"),
                "page": page_no,
                "reading_order": element.reading_order,
                "bbox_pt": list(element.bbox) if element.bbox is not None else None,
                "page_size_pt": page_sizes_pt.get(page_no)
                if page_no is not None
                else None,
                "text": element.text,
                "markdown": _bench_element_block(element, tables, diagrams),
                "table_html": table.html if table is not None else None,
                "is_running_furniture": furniture,
                "confidence": element.confidence,
            }
        )

    return {
        "doc_id": ir.doc_id,
        "source_file": ir.source_file,
        "pages": pages_out,
        "page_sizes_pt": page_sizes_pt,
        "blocks": blocks_out,
    }
