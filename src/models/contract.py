from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import PureWindowsPath

from lxml import etree, html

from src.models.ir import Diagram, Element, Table, UnifiedDocumentIR

ALLOWED_ELEMENT_TYPES = frozenset(
    {
        "title",
        "section_header",
        "text",
        "list_item",
        "callout",
        "caption",
        "footnote",
        "code",
        "formula",
        "page_header",
        "page_footer",
        "table",
        "figure",
        "chart",
        "shape",
        "connector",
        "group",
    }
)
_ROUTES = (
    "xml_native",
    "xml_docling",
    "vlm",
    "hybrid_xml_vlm",
    "native_fallback",
    "skipped",
)
_ELEMENT_SOURCES = (
    "xml_native",
    "xml_docling",
    "vlm",
    "ocr_fallback",
    "text_layer",
)
_UNIT_KEYS = {"page": "pages", "slide": "slides", "sheet": "sheets"}
_FORMAT_UNITS = {"pdf": "page", "docx": "document", "pptx": "slide", "xlsx": "sheet"}
_WARNING_KEYS = {"code", "severity", "unit", "element_id", "message"}
_WARNING_CODES = (
    "unreadable_page",
    "vlm_timeout",
    "vlm_error",
    "layout_empty",
    "vlm_repetition_truncated",
    "vlm_separator_recovered",
    "vlm_fallback_used",
    "vlm_text_layer_mismatch",
    "office_render_unavailable",
    "vertical_text_risk",
    "unmapped_glyph_pua",
    "formula_cached_missing",
    "formula_parse_empty",
    "formula_recovered",
    "table_parse_empty",
    "duplicate_shape_id",
    "low_confidence",
)
_DEPRECATED_REASONS = (
    "tracked_deletion",
    "strikethrough",
    "hidden_slide",
    "hidden_sheet",
    "hidden_row_col",
)
_CELL_REF = re.compile(r"([A-Z]+)([1-9][0-9]*)(?::[A-Z]+[1-9][0-9]*)?")


def _require(condition: bool, location: str, message: str) -> None:
    if not condition:
        raise ValueError(f"{location}: {message}")


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _validate_metadata(ir: UnifiedDocumentIR, element_ids: set[str]) -> str:
    extra = ir.metadata.model_extra
    _require(
        extra.get("ir_schema_version") == "1.0",
        "metadata",
        "ir_schema_version must be 1.0",
    )
    _require(
        ir.metadata.coordinate_unit == "pt" and "coord_unit" not in extra,
        "metadata",
        "use coordinate_unit='pt'",
    )
    _require(
        extra.get("language") in ("ja", "en", "ja-en", "unknown"),
        "metadata",
        "invalid language",
    )
    kind = extra.get("routing_unit_kind")
    allowed_kinds = (
        ("document", "page") if ir.doc_type == "docx" else (_FORMAT_UNITS[ir.doc_type],)
    )
    _require(
        kind in allowed_kinds, "metadata", "routing_unit_kind does not match doc_type"
    )
    summary = extra.get("routing_summary")
    _require(
        isinstance(summary, dict) and summary.keys() == set(_ROUTES),
        "metadata.routing_summary",
        "expected six routes",
    )
    _require(
        all(_integer(count) for count in summary.values()),
        "metadata.routing_summary",
        "invalid route count",
    )
    if kind == "document":
        _require(
            sum(summary.values()) == 1,
            "metadata.routing_summary",
            "expected one DOCX document",
        )
    else:
        key = _UNIT_KEYS[kind]
        units = extra.get(key)
        _require(isinstance(units, list), "metadata", f"missing {key} list")
        routes = Counter()
        for unit in units:
            _require(
                isinstance(unit, dict) and unit.get("route") in _ROUTES,
                f"metadata.{key}",
                "invalid unit route",
            )
            routes[unit["route"]] += 1
        _require(
            all(count == routes[route] for route, count in summary.items()),
            "metadata.routing_summary",
            "counts do not match units",
        )

    warnings = extra.get("warnings")
    _require(isinstance(warnings, list), "metadata.warnings", "expected a list")
    for index, warning in enumerate(warnings):
        location = f"metadata.warnings[{index}]"
        _require(
            isinstance(warning, dict) and warning.keys() == _WARNING_KEYS,
            location,
            "invalid warning fields",
        )
        _require(warning["code"] in _WARNING_CODES, location, "unknown warning code")
        _require(
            all(_nonempty(warning[key]) for key in ("severity", "unit", "message")),
            location,
            "missing warning text",
        )
        element_id = warning["element_id"]
        _require(
            element_id is None or (_nonempty(element_id) and element_id in element_ids),
            location,
            "unknown warning element_id",
        )
    return kind


def _validate_bbox(
    bbox: list[float],
    location: str,
    allow_negative: bool,
    bounds: tuple[float, float] | None,
) -> None:
    _require(
        len(bbox) == 4 and all(math.isfinite(value) for value in bbox),
        location,
        "expected four finite coordinates",
    )
    left, top, right, bottom = bbox
    _require(left <= right and top <= bottom, location, "inverted bbox")
    _require(
        allow_negative or min(left, top) >= 0, location, "negative bbox coordinates"
    )
    _require(
        all(
            value == round(value, 6) and (value != 0 or math.copysign(1, value) > 0)
            for value in bbox
        ),
        location,
        "invalid bbox precision or negative zero",
    )
    if bounds is not None:
        _require(
            right <= bounds[0] and bottom <= bounds[1],
            location,
            "bbox outside the rendered page",
        )


def _page_bounds(ir: UnifiedDocumentIR) -> dict[int, tuple[float, float]]:
    bounds = {}
    for index, page in enumerate(ir.metadata.model_extra.get("pages") or (), start=1):
        if not isinstance(page, dict):
            continue
        size = (page.get("width_pt"), page.get("height_pt"))
        if all(
            type(value) in (int, float) and value > 0 and math.isfinite(value)
            for value in size
        ):
            number = page.get("number", index)
            _require(_integer(number, 1), "metadata.pages", "invalid page number")
            bounds[number] = size
    return bounds


def _validate_source(
    record: Element | Table | Diagram,
    ir: UnifiedDocumentIR,
    kind: str,
    page_bounds: dict[int, tuple[float, float]],
    source: object,
) -> None:
    ref = record.source_ref
    location = f"{record.id}.source_ref"
    _require(
        ref is not None and ref.file == ir.source_file,
        location,
        "expected a source reference to the original file",
    )
    for field in ("page", "slide", "paragraph_idx"):
        value = getattr(ref, field)
        _require(
            value is None or _integer(value, int(field != "paragraph_idx")),
            location,
            f"invalid {field}",
        )
    if ref.cell is not None:
        _require(
            _CELL_REF.fullmatch(ref.cell) is not None,
            location,
            "invalid Excel cell or range",
        )
    deprecated = record.metadata.get("deprecated")
    if deprecated is True:
        _require(
            record.metadata.get("deprecated_reason") in _DEPRECATED_REASONS,
            record.id,
            "invalid deprecated_reason",
        )

    doc_type = ir.doc_type
    is_vlm = source == "vlm"
    if doc_type == "pdf":
        _require(
            ref.page is not None and ref.bbox is not None,
            location,
            "PDF requires page and bbox",
        )
        if isinstance(record, Element):
            _require(
                record.page == ref.page, location, "page does not match Element.page"
            )
    elif doc_type == "docx":
        if kind == "page" or record.metadata.get("rendered_from_office") is True:
            _require(
                ref.page is not None and ref.bbox is not None,
                location,
                "rendered DOCX requires page and bbox",
            )
            if isinstance(record, Element):
                _require(
                    record.metadata.get("rendered_from_office") is True,
                    record.id,
                    "missing rendered_from_office",
                )
        else:
            _require(
                ref.paragraph_idx is not None or _nonempty(ref.shape_name),
                location,
                "DOCX requires paragraph_idx or shape_name",
            )
            if isinstance(record, Table):
                _require(
                    ref.paragraph_idx is not None,
                    location,
                    "native DOCX table requires paragraph_idx",
                )
    elif doc_type == "xlsx":
        _require(_nonempty(ref.sheet), location, "XLSX requires sheet")
        if is_vlm:
            _require(
                ref.page is not None and ref.bbox is not None,
                location,
                "rendered XLSX requires page and bbox",
            )
    else:
        _require(ref.slide is not None, location, "PPTX requires slide")
        _require(
            ref.page is None or ref.page == ref.slide,
            location,
            "PPTX page must match slide",
        )
        if is_vlm:
            _require(ref.bbox is not None, location, "rendered PPTX requires bbox")
        elif not record.metadata.get("is_speaker_note"):
            _require(
                _nonempty(ref.shape_name) or _nonempty(ref.connector_id),
                location,
                "native PPTX requires shape_name or connector_id",
            )

    bounds = (
        page_bounds.get(ref.page)
        if doc_type == "pdf" or (doc_type == "docx" and kind == "page")
        else None
    )
    if ref.bbox is not None:
        _validate_bbox(ref.bbox, location, doc_type == "pptx" and not is_vlm, bounds)
    if record.bbox is not None:
        _validate_bbox(
            record.bbox, f"{record.id}.bbox", doc_type == "pptx" and not is_vlm, bounds
        )


def _validate_table(table: Table, source: str) -> None:
    _require(
        table.num_rows > 0 and table.num_cols > 0 and bool(table.cells),
        table.id,
        "table grid is empty",
    )
    by_row = defaultdict(list)
    for cell in table.cells:
        row_end, col_end = cell.row + cell.rowspan, cell.col + cell.colspan
        _require(
            0 <= cell.row < row_end <= table.num_rows
            and 0 <= cell.col < col_end <= table.num_cols,
            table.id,
            "invalid 0-based cell span",
        )
        _require(
            cell.is_merged == (cell.rowspan > 1 or cell.colspan > 1),
            table.id,
            "is_merged does not match cell span",
        )
        by_row[cell.row].append((cell.col, col_end, row_end))
    active = []
    for row, spans in sorted(by_row.items()):
        active = sorted([span for span in active if span[2] > row] + spans)
        _require(
            all(left[1] <= right[0] for left, right in pairwise(active)),
            table.id,
            "overlapping origin cells",
        )

    if "repeated_header_rows" in table.metadata:
        rows = table.metadata["repeated_header_rows"]
        _require(
            isinstance(rows, list)
            and all(_integer(row) and row < table.num_rows for row in rows),
            table.id,
            "invalid repeated_header_rows",
        )
    origin_row = table.metadata.get("origin_row", 1)
    origin_col = table.metadata.get("origin_col", 1)
    _require(
        _integer(origin_row, 1) and _integer(origin_col, 1),
        table.id,
        "invalid Excel table origin",
    )
    ref = table.source_ref
    if (
        ref.sheet
        and source != "vlm"
        and (ref.cell or (origin_row, origin_col) != (1, 1))
    ):
        cell = _CELL_REF.fullmatch(ref.cell or "")
        _require(cell is not None, table.id, "offset table requires a cell range")
        column, row = cell.groups()
        column_number = 0
        for letter in column:
            column_number = column_number * 26 + ord(letter) - ord("A") + 1
        if (int(row), column_number) != (1, 1) or (origin_row, origin_col) != (1, 1):
            _require(
                ":" in ref.cell
                and {"origin_row", "origin_col"} <= table.metadata.keys(),
                table.id,
                "offset table requires origin_row, origin_col and a cell range",
            )
            _require(
                (origin_row, origin_col) == (int(row), column_number),
                table.id,
                "Excel cell range does not match table origin",
            )

    _require(_nonempty(table.html), table.id, "missing table HTML")
    try:
        root = html.fragment_fromstring(
            table.html, parser=html.HTMLParser(recover=False)
        )
    except (etree.Error, ValueError) as error:
        raise ValueError(f"{table.id}: invalid table HTML") from error
    rows = root.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
    _require(
        root.tag == "table" and bool(rows) and not root.xpath(".//table"),
        table.id,
        "expected one HTML table with rows",
    )
    for row in rows:
        cells = row.xpath("./th | ./td")
        _require(
            len(cells) == len(row.xpath("./*")), table.id, "invalid HTML table row"
        )
        for cell in cells:
            for span in ("rowspan", "colspan"):
                _require(
                    re.fullmatch(r"[1-9][0-9]*", cell.get(span, "1")) is not None,
                    table.id,
                    f"invalid HTML {span}",
                )
    _require(bool(root.xpath(".//th | .//td")), table.id, "HTML table has no cells")


def _validate_element(element: Element, elements: dict[str, Element]) -> None:
    kind, metadata = element.type, element.metadata
    _require(kind in ALLOWED_ELEMENT_TYPES, element.id, "unknown Element.type")
    _require(
        metadata.get("source") in _ELEMENT_SOURCES, element.id, "invalid element source"
    )
    if element.parent_id is None:
        _require(element.level == 1, element.id, "root element must have level 1")
    else:
        parent = elements.get(element.parent_id)
        _require(
            parent is not None and element.level == parent.level + 1,
            element.id,
            "invalid parent_id or level",
        )
    if kind in ("title", "section_header"):
        heading_level = metadata.get("heading_level")
        levels = range(2) if kind == "title" else range(1, 7)
        _require(
            type(heading_level) is int and heading_level in levels,
            element.id,
            "invalid heading_level",
        )
    if kind in ("callout", "formula"):
        key = "callout_kind" if kind == "callout" else "latex"
        _require(_nonempty(metadata.get(key)), element.id, f"missing {key}")
    if kind in ("page_header", "page_footer"):
        _require(
            metadata.get("is_running_furniture") is True,
            element.id,
            "missing is_running_furniture",
        )
    _require(
        (kind == "table") == (element.table_id is not None),
        element.id,
        "table_id requires a table element",
    )


def validate_ir_contract(ir: UnifiedDocumentIR) -> UnifiedDocumentIR:
    _require(ir.doc_type in _FORMAT_UNITS, "doc_type", "unsupported document type")
    source_file = ir.source_file or ""
    path = PureWindowsPath(source_file)
    _require(
        path.name == source_file and path.suffix.lower() == f".{ir.doc_type}",
        "source_file",
        "expected original basename with matching extension",
    )
    _require(
        bool(ir.doc_id) and ir.doc_id == path.stem.strip(),
        "doc_id",
        "must match the trimmed source stem",
    )
    _require("formulas" not in ir.model_extra, "formulas", "store formulas as elements")

    elements = {element.id: element for element in ir.elements}
    kind = _validate_metadata(ir, set(elements))
    page_bounds = _page_bounds(ir)
    anchor_sources: dict[str, object] = {}
    for element in ir.elements:
        for owned_id in (element.table_id, element.metadata.get("diagram_id")):
            if isinstance(owned_id, str):
                anchor_sources[owned_id] = element.metadata.get("source")
    for prefix, records in (
        ("elem", ir.elements),
        ("tbl", ir.tables),
        ("diag", ir.diagrams),
    ):
        for index, record in enumerate(records, start=1):
            _require(
                record.id == f"{prefix}_{index:04d}",
                record.id,
                "unexpected or duplicate ID",
            )
            source = record.metadata.get("source")
            if not isinstance(record, Element) and record.id in anchor_sources:
                anchor_source = anchor_sources[record.id]
                is_pdf_vector_graph = (
                    ir.doc_type == "pdf"
                    and isinstance(record, Diagram)
                    and source == "vector_graph"
                )
                _require(
                    source is None or source == anchor_source or is_pdf_vector_graph,
                    record.id,
                    "source does not match its anchor element",
                )
                if source is None:
                    source = anchor_source
            _validate_source(record, ir, kind, page_bounds, source)

    reading_orders: dict[str | int | None, int] = defaultdict(int)
    for element in ir.elements:
        _validate_element(element, elements)
        ref = element.source_ref
        unit = getattr(ref, kind) if kind != "document" else None
        _require(
            element.reading_order == reading_orders[unit],
            element.id,
            "reading_order must increase from 0 within each unit",
        )
        reading_orders[unit] += 1

    anchors = {
        element.table_id: element
        for element in ir.elements
        if element.table_id is not None
    }
    links = Counter(
        element.table_id for element in ir.elements if element.table_id is not None
    )
    _require(
        links == Counter(table.id for table in ir.tables),
        "tables",
        "expected exactly one element per table",
    )
    for table in ir.tables:
        _validate_table(table, anchors[table.id].metadata["source"])
    for diagram in ir.diagrams:
        node_ids = {node.id for node in diagram.nodes}
        _require(
            len(node_ids) == len(diagram.nodes), diagram.id, "duplicate diagram node ID"
        )
        _require(
            all(
                edge.src in node_ids and edge.dst in node_ids for edge in diagram.edges
            ),
            diagram.id,
            "edge refers to an unknown diagram node",
        )
    return ir
