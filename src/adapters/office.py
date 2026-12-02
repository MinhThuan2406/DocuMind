from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

from geometry import emu_to_pt
from parsers.pptx_extractor import extract_presentation
from src.adapters.ooxml import (
    DocumentCorruptedError,
    qname,
    related_parts,
    required_targets,
    select_alternate_content,
    xml_part,
    xpath,
)
from src.adapters.routing import (
    DEFAULT_THRESHOLDS,
    RoutingPlan,
    RoutingThresholds,
    RoutingUnit,
)

DOCX_PART = "word/document.xml"
XLSX_PART = "xl/workbook.xml"
PPTX_PART = "ppt/presentation.xml"
_CELL = re.compile(r"([A-Z]+)([1-9][0-9]*)")
_FALSE = {"0", "false"}


def _numbers(node: etree._Element, *attrs: str) -> tuple[int, ...]:
    return tuple(int(node.get(attr, "0")) for attr in attrs)


def _xml_value(node: etree._Element, name: str, default: int) -> int:
    target = node.find(qname(name))
    return default if target is None else int(target.get(qname("w:val"), str(default)))


def _uncached_charts(
    package: ZipFile, part: str, root: etree._Element
) -> tuple[str, ...]:
    related = related_parts(package, part)
    result = []
    for index, chart in enumerate(xpath(root, ".//c:chart[@r:id]"), start=1):
        rel_id = chart.get(qname("r:id"))
        if rel_id not in related:
            continue
        chart_root = xml_part(package, related[rel_id][1])
        series = xpath(chart_root, ".//c:ser")
        value_cache = (
            "./c:val//c:pt/c:v | ./c:yVal//c:pt/c:v | ./c:bubbleSize//c:pt/c:v"
        )
        if not series or any(
            not any(value.text for value in xpath(item, value_cache)) for item in series
        ):
            result.append(f"chart:{index}")
    return tuple(result)


def _picture_size(picture: etree._Element) -> tuple[float, float]:
    nodes = xpath(picture, "./wp:extent | ./xdr:ext | .//a:xfrm/a:ext")
    if nodes:
        cx, cy = _numbers(nodes[0], "cx", "cy")
        if cx > 0 and cy > 0:
            return emu_to_pt(cx), emu_to_pt(cy)
    return 0.0, 0.0


def _really_broken_table(table: etree._Element) -> bool:
    columns = len(xpath(table, "./w:tblGrid/w:gridCol"))
    previous_merges: set[tuple[int, int]] = set()
    for row in xpath(table, "./w:tr"):
        props = row.find(qname("w:trPr"))
        col = _xml_value(props, "w:gridBefore", 0) if props is not None else 0
        merged = set()
        for cell in xpath(row, "./w:tc"):
            props_cell = cell.find(qname("w:tcPr"))
            span = (
                _xml_value(props_cell, "w:gridSpan", 1) if props_cell is not None else 1
            )
            if span < 1:
                return True
            merge = (
                props_cell.find(qname("w:vMerge")) if props_cell is not None else None
            )
            if merge is not None:
                segment = (col, span)
                if (
                    merge.get(qname("w:val")) != "restart"
                    and segment not in previous_merges
                ):
                    return True
                merged.add(segment)
            col += span
        col += _xml_value(props, "w:gridAfter", 0) if props is not None else 0
        if columns and col != columns:
            return True
        columns = col
        previous_merges = merged
    return False


def _docx_route(
    package: ZipFile, thresholds: RoutingThresholds = DEFAULT_THRESHOLDS
) -> RoutingUnit:
    root = xml_part(package, DOCX_PART)
    select_alternate_content(root)
    page = next(iter(xpath(root, ".//w:sectPr/w:pgSz")), None)
    page_area = 595 * 842
    if page is not None:
        width, height = _numbers(page, qname("w:w"), qname("w:h"))
        page_area = width * height / 400 or page_area
    regions = []
    for index, image in enumerate(
        xpath(
            root,
            ".//wp:inline[.//a:blip] | .//wp:anchor[.//a:blip] | .//v:shape[v:imagedata]",
        ),
        start=1,
    ):
        width, height = _picture_size(image)
        if image.tag == qname("v:shape"):
            sizes = dict(
                re.findall(
                    r"(?:^|;)\s*(width|height):\s*([\d.]+)pt", image.get("style", "")
                )
            )
            width, height = float(sizes.get("width", 0)), float(sizes.get("height", 0))
        if (
            width >= thresholds.docx_image_min_width_pt
            and height >= thresholds.docx_image_min_height_pt
        ) or width * height >= thresholds.docx_image_min_area_ratio * page_area:
            regions.append(f"picture:{index}")
    regions.extend(
        f"smartart:{index}"
        for index, _ in enumerate(xpath(root, ".//dgm:relIds"), start=1)
    )
    regions.extend(
        f"ole:{index}" for index, _ in enumerate(xpath(root, ".//w:object"), start=1)
    )
    regions.extend(_uncached_charts(package, DOCX_PART, root))

    textboxes = xpath(
        root,
        ".//w:txbxContent[ancestor::wp:anchor or ancestor::v:shape[contains(@style, 'absolute')]]",
    )
    chars = sum(
        len(text) for text in xpath(root, ".//w:t/text() | .//w:delText/text()")
    )
    textbox_chars = sum(
        len(text) for box in textboxes for text in xpath(box, ".//w:t/text()")
    )
    connector_nodes = xpath(root, ".//a:stCxn | .//a:endCxn")
    connected_shapes = {node.get("id") for node in connector_nodes if node.get("id")}
    nested = xpath(root, ".//w:tbl[ancestor::w:tbl or descendant::w:tbl]")
    broken_grid = any(_really_broken_table(table) for table in nested)
    track_changes = bool(xpath(root, ".//w:ins | .//w:del"))
    full_reasons = tuple(
        reason
        for condition, reason in (
            (broken_grid, "nested_table_broken_grid"),
            (
                len(connected_shapes) >= thresholds.docx_connected_shapes_min,
                "connected_drawingml_shapes",
            ),
            (
                len(textboxes) >= thresholds.docx_floating_textboxes_min
                and textbox_chars / max(1, chars)
                >= thresholds.docx_textbox_char_ratio_min,
                "dense_floating_textboxes",
            ),
        )
        if condition
    )
    signals = {
        "track_changes": track_changes,
        "floating_textbox_count": len(textboxes),
        "textbox_chars": textbox_chars,
        "total_chars": chars,
    }
    if full_reasons and not track_changes:
        return RoutingUnit(1, "vlm_sangfor", full_reasons, signals=signals)
    if regions:
        reasons = (
            ("delegated_office_media", "track_changes_preserved")
            if track_changes
            else ("delegated_office_media",)
        )
        return RoutingUnit(
            1,
            "hybrid_xml_vlm",
            reasons,
            delegated_region_ids=tuple(regions),
            signals=signals,
        )
    if track_changes:
        return RoutingUnit(
            1, "xml_docling", ("track_changes_preserved",), signals=signals
        )
    if not chars and not xpath(
        root, ".//w:tbl | .//w:drawing | .//w:pict | .//w:object"
    ):
        return RoutingUnit(1, "skipped", ("blank_document",), signals=signals)
    return RoutingUnit(
        1, "xml_docling", ("native_document_structure",), signals=signals
    )


def _coordinates(reference: str) -> tuple[int, int]:
    match = _CELL.fullmatch(reference.replace("$", ""))
    if match is None:
        raise DocumentCorruptedError(f"Invalid Excel cell reference: {reference!r}")
    letters, row = match.groups()
    col = 0
    for letter in letters:
        col = col * 26 + ord(letter) - ord("A") + 1
    return int(row), col


def _sheet_cells(root: etree._Element):
    from openpyxl.utils import get_column_letter

    # Row and cell references are optional in OOXML; missing ones follow the previous position.
    next_row = 1
    for row in xpath(root, "./x:sheetData/x:row"):
        row_number = int(row.get("r") or next_row)
        next_row, next_col = row_number + 1, 1
        for cell in xpath(row, "./x:c"):
            reference = cell.get("r")
            cell_row, col = (
                _coordinates(reference) if reference else (row_number, next_col)
            )
            next_col = col + 1
            yield cell, f"{get_column_letter(col)}{cell_row}", cell_row, col


def _sheet_regions(
    package: ZipFile,
    part: str,
    root: etree._Element,
    col_widths: dict[int, float],
    default_width: float,
    thresholds: RoutingThresholds = DEFAULT_THRESHOLDS,
):
    relationships = related_parts(package, part)
    shapes = []
    large_images = []
    image_count = 0
    for draw in xpath(root, "./x:drawing[@r:id]"):
        rel_id = draw.get(qname("r:id"))
        if rel_id not in relationships:
            raise DocumentCorruptedError(f"Missing Excel drawing relationship {rel_id}")
        drawing = xml_part(package, relationships[rel_id][1])
        shapes.extend(
            xpath(
                drawing, ".//xdr:sp | .//xdr:cxnSp | .//xdr:grpSp | .//xdr:graphicFrame"
            )
        )
        for image in xpath(drawing, ".//xdr:pic"):
            image_count += 1
            anchor = image.getparent()
            width, height = _picture_size(anchor)
            points = xpath(anchor, "./xdr:from | ./xdr:to")
            if not (width and height) and len(points) == 2:
                start, end = points
                left, right = (
                    int(point.findtext(qname("xdr:col"), "0")) for point in points
                )
                top, bottom = (
                    int(point.findtext(qname("xdr:row"), "0")) for point in points
                )
                width = sum(
                    col_widths.get(index + 1, default_width) * 5.25
                    for index in range(left, right)
                )
                height = max(0, bottom - top) * 15
                for key, dim in (("xdr:colOff", "width"), ("xdr:rowOff", "height")):
                    offset = emu_to_pt(
                        int(end.findtext(qname(key), "0"))
                        - int(start.findtext(qname(key), "0"))
                    )
                    if dim == "width":
                        width += offset
                    else:
                        height += offset
            if (
                width >= thresholds.xlsx_image_min_width_pt
                and height >= thresholds.xlsx_image_min_height_pt
            ):
                large_images.append(f"picture:{image_count}")
    return shapes, image_count, large_images


def _chartsheet_route(
    package: ZipFile, part: str, name: str | None, number: int, hidden: bool
) -> RoutingUnit:
    relationships = related_parts(package, part)
    uncached = []
    for kind, target in relationships.values():
        if kind == "drawing":
            uncached.extend(_uncached_charts(package, target, xml_part(package, target)))
    route = "hybrid_xml_vlm" if uncached else "xml_native"
    reason = "chartsheet_uncached_chart" if uncached else "chartsheet_native"
    return RoutingUnit(
        number,
        route,
        (reason,),
        name=name,
        hidden=hidden,
        delegated_region_ids=tuple(uncached),
        signals={"chartsheet": True, "formula_count": 0},
    )


def _sheet_route(
    package: ZipFile,
    part: str,
    node: etree._Element,
    number: int,
    strings: list[str],
    thresholds: RoutingThresholds = DEFAULT_THRESHOLDS,
) -> RoutingUnit:
    root = xml_part(package, part)
    name = node.get("name")
    hidden = node.get("state") in {"hidden", "veryHidden"}
    if root.tag == qname("x:chartsheet"):
        return _chartsheet_route(package, part, name, number, hidden)
    used = []
    formula_count, cell_chars, cell_count = 0, 0, 0
    for cell, _, cell_row, col in _sheet_cells(root):
        value = cell.findtext(qname("x:v"), "")
        formula = cell.find(qname("x:f"))
        if cell.get("t") == "s" and value:
            value = strings[int(value)]
        elif cell.get("t") == "inlineStr":
            value = "".join(xpath(cell, "./x:is/x:t/text() | ./x:is/x:r/x:t/text()"))
        if not value.strip() and formula is None:
            continue
        formula_count += formula is not None
        cell_chars += len(value)
        cell_count += 1
        used.append((cell_row, col))
    merge_area = 0
    merges = xpath(root, "./x:mergeCells/x:mergeCell/@ref")
    for reference in merges:
        start, _, end = reference.partition(":")
        row1, col1 = _coordinates(start)
        row2, col2 = _coordinates(end or start)
        used.extend(((row1, col1), (row2, col2)))
        merge_area += (row2 - row1 + 1) * (col2 - col1 + 1)
    widths = {}
    for column in xpath(root, "./x:cols/x:col[@width]"):
        first, last = _numbers(column, "min", "max")
        widths.update(
            dict.fromkeys(
                range(first, min(last, 16384) + 1), float(column.get("width"))
            )
        )
    format_props = next(iter(xpath(root, "./x:sheetFormatPr")), None)
    default_width = (
        float(format_props.get("defaultColWidth", "8.43"))
        if format_props is not None
        else 8.43
    )
    avg_width, merged_ratio = default_width, 0.0
    if used:
        rows, cols = zip(*used, strict=True)
        first, last = min(cols), max(cols)
        avg_width = sum(
            widths.get(col, default_width) for col in range(first, last + 1)
        ) / (last - first + 1)
        merged_ratio = min(
            1.0, merge_area / ((max(rows) - min(rows) + 1) * (last - first + 1))
        )
    shapes, image_count, regions = _sheet_regions(
        package, part, root, widths, default_width, thresholds
    )
    connectors = sum(shape.tag == qname("xdr:cxnSp") for shape in shapes)
    shape_chars = sum(
        len(text)
        for shape in shapes
        if shape.tag != qname("xdr:grpSp")
        for text in xpath(shape, ".//a:t/text()")
    )
    signals = {
        "cell_text_count": cell_count,
        "formula_count": formula_count,
        "merged_range_count": len(merges),
        "merged_cell_ratio": merged_ratio,
        "avg_col_width_chars": avg_width,
        "drawing_shape_count": len(shapes),
        "connector_count": connectors,
        "image_count": image_count,
        "shape_text_chars": shape_chars,
        "cell_text_chars": cell_chars,
    }
    route = "xml_native"
    reasons: tuple[str, ...] = ("native_sheet_structure",)
    if not cell_count and not shapes and not image_count:
        route, reasons = "skipped", ("blank_sheet",)
    elif formula_count:
        signals["xml_formulas"] = _sheet_formulas(root)
        if regions:
            route = "hybrid_xml_vlm"
            reasons = ("preserve_excel_formulas", "mixed_sheet_drawings")
        else:
            reasons = ("preserve_excel_formulas",)
    elif (
        avg_width <= thresholds.xlsx_houganshi_max_col_width
        and len(merges) >= thresholds.xlsx_houganshi_min_merges
    ) or (
        merged_ratio >= thresholds.xlsx_merged_ratio_min
        and len(merges) >= thresholds.xlsx_merged_ratio_min_merges
    ):
        route, reasons = "vlm_sangfor", ("houganshi_grid",)
    elif connectors >= thresholds.xlsx_connectors_min or (
        len(shapes) >= thresholds.xlsx_dense_shapes_min
        and shape_chars / max(1, cell_chars + shape_chars)
        >= thresholds.xlsx_shape_char_ratio_min
    ):
        route, reasons = "vlm_sangfor", ("dense_sheet_drawings",)
    elif (cell_count and regions) or (
        0 < len(shapes) < thresholds.xlsx_dense_shapes_min and shape_chars
    ):
        route, reasons = "hybrid_xml_vlm", ("mixed_sheet_drawings",)
    return RoutingUnit(
        number,
        route,
        reasons,
        name=name,
        hidden=hidden,
        delegated_region_ids=tuple(regions) if route == "hybrid_xml_vlm" else (),
        signals=signals,
    )


def _sheet_formulas(root: etree._Element) -> list[dict]:
    from openpyxl.formula.translate import Translator

    cells = [
        (cell, address)
        for cell, address, _, _ in _sheet_cells(root)
        if cell.find(qname("x:f")) is not None
    ]
    shared = {}
    for cell, address in cells:
        formula = cell.find(qname("x:f"))
        if formula.get("t") == "shared" and formula.text:
            shared[formula.get("si")] = Translator(f"={formula.text}", origin=address)
    result = []
    for cell, address in cells:
        formula = cell.find(qname("x:f"))
        if formula.text:
            expression = f"={formula.text}"
        elif formula.get("t") == "shared" and formula.get("si") in shared:
            expression = shared[formula.get("si")].translate_formula(address)
        else:
            expression = None
        value = cell.findtext(qname("x:v")) or None
        error = (
            value
            if cell.get("t") == "e"
            else ("missing_cached_value" if value is None else None)
        )
        result.append(
            {
                "cell": address,
                "formula": expression,
                "cached_value": value if error is None else None,
                "error": error,
            }
        )
    return result


def _xlsx_routes(
    package: ZipFile, thresholds: RoutingThresholds = DEFAULT_THRESHOLDS
) -> tuple[RoutingUnit, ...]:
    parts = related_parts(package, XLSX_PART)
    strings = []
    for kind, path in parts.values():
        if kind == "sharedStrings":
            strings = [
                "".join(xpath(item, "./x:t/text() | ./x:r/x:t/text()"))
                for item in xpath(xml_part(package, path), "./x:si")
            ]
            break
    return tuple(
        _sheet_route(package, path, node, index, strings, thresholds)
        for index, (node, path) in enumerate(
            required_targets(package, XLSX_PART, "./x:sheets/x:sheet"), start=1
        )
    )


def _pptx_routes(
    path: Path, package: ZipFile, thresholds: RoutingThresholds = DEFAULT_THRESHOLDS
) -> tuple[RoutingUnit, ...]:
    presentation = extract_presentation(path)
    parts = tuple(
        part for _, part in required_targets(package, PPTX_PART, "./p:sldIdLst/p:sldId")
    )
    width, height = presentation.width_pt or 0.0, presentation.height_pt or 0.0
    units = []
    for slide, part in zip(presentation.slides, parts, strict=True):
        root = xml_part(package, part)
        select_alternate_content(root)
        notes = any(
            kind == "notesSlide" for kind, _ in related_parts(package, part).values()
        )
        refs = [
            f"smartart:{index}"
            for index, _ in enumerate(xpath(root, ".//dgm:relIds"), start=1)
        ]
        refs.extend(
            f"ole:{index}"
            for index, _ in enumerate(xpath(root, ".//p:oleObj"), start=1)
        )
        refs.extend(_uncached_charts(package, part, root))
        picture_cover = 0.0
        for shape in slide.shapes:
            if shape.tag == "pic" and shape.geometry is not None and width and height:
                left, top, right, bottom = shape.geometry.bbox
                cover = (
                    max(0, min(right, width) - max(left, 0))
                    * max(0, min(bottom, height) - max(top, 0))
                    / (width * height)
                )
                picture_cover = max(picture_cover, cover)
                if cover >= thresholds.pptx_delegated_picture_cover_min:
                    refs.append(f"picture:{shape.z_order}")
        vertical = xpath(
            root,
            ".//p:sp[p:txBody/a:bodyPr[@vert='vert' or @vert='vert270' or @vert='eaVert' or @vert='wordArtVert'] and normalize-space(p:txBody//a:t)]",
        )
        if len(vertical) >= thresholds.pptx_vertical_text_shapes_min:
            refs.extend(
                f"vertical_text:{index}" for index in range(1, len(vertical) + 1)
            )
        text_chars = sum(
            len(shape.text or "") for shape in slide.shapes if shape.tag != "pic"
        )
        connectors = sum(shape.tag == "cxnSp" for shape in slide.shapes)
        route, reason = "xml_native", "native_slide_structure"
        if not slide.shapes and not notes:
            route, reason = "skipped", "blank_slide"
        elif (
            picture_cover >= thresholds.pptx_scan_picture_cover_min
            and text_chars < thresholds.pptx_scan_max_text_chars
        ):
            route, reason = "vlm_sangfor", "predominantly_scanned_slide"
        elif refs:
            route, reason = "hybrid_xml_vlm", "delegated_slide_media"
        elif (
            len(slide.shapes) >= thresholds.pptx_flowchart_shapes_min
            and connectors >= thresholds.pptx_flowchart_connectors_min
        ):
            route, reason = "hybrid_xml_vlm", "dense_flowchart_preview"
            refs.append("preview:1")
        signals = {
            "shape_count": len(slide.shapes),
            "connector_count": connectors,
            "picture_cover": picture_cover,
            "vertical_text_shapes": len(vertical),
            "text_chars": text_chars,
            "has_notes": notes,
        }
        units.append(
            RoutingUnit(
                slide.number,
                route,
                (reason,),
                width_pt=width or None,
                height_pt=height or None,
                hidden=slide.hidden,
                delegated_region_ids=tuple(refs) if route == "hybrid_xml_vlm" else (),
                signals=signals,
            )
        )
    return tuple(units)


def route_office(
    path: Path,
    package: ZipFile,
    doc_type: str,
    thresholds: RoutingThresholds = DEFAULT_THRESHOLDS,
) -> RoutingPlan:
    if doc_type == "docx":
        return RoutingPlan(doc_type, "document", (_docx_route(package, thresholds),))
    if doc_type == "xlsx":
        units = _xlsx_routes(package, thresholds)
        warnings = []
        for unit in units:
            failed = [
                f"{formula['cell']} ({formula['error']})"
                for formula in unit.signals.get("xml_formulas", ())
                if formula["error"] is not None
            ]
            if failed:
                listed = ", ".join(failed[:10])
                more = f" and {len(failed) - 10} more" if len(failed) > 10 else ""
                warnings.append(
                    {
                        "code": "formula_cached_missing",
                        "severity": "warning",
                        "unit": f"sheet:{unit.name}",
                        "element_id": None,
                        "message": f"{len(failed)} Excel formulas without a usable "
                        f"cached value: {listed}{more}",
                    }
                )
        return RoutingPlan(doc_type, "sheet", units, tuple(warnings))
    return RoutingPlan(doc_type, "slide", _pptx_routes(path, package, thresholds))
