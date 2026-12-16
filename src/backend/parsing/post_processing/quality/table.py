from __future__ import annotations

from lxml import etree, html

from .schema import Location


def check_table(markup: str, loc: Location, field: str) -> None:
    try:
        root = html.fragment_fromstring(markup, create_parent="div")
    except (etree.ParserError, ValueError):
        loc.add("invalid_table", field, "Could not parse table HTML.")
        return
    tables = root.findall(".//table")
    if not tables:
        loc.add("invalid_table", field, "Expected an HTML table.")
    for table in tables:
        rows = table.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
        if not rows:
            loc.add("empty_table", field, "Table has no rows.", "warning")
            continue
        # Keep occupied column intervals instead of expanding untrusted span sizes into a grid.
        active = []
        widths = set()
        for i, row in enumerate(rows):
            active = sorted(span for span in active if span[2] > i)
            column = 0
            pending = []
            for cell in row.xpath("./th | ./td"):
                spans = []
                for attr in ("rowspan", "colspan"):
                    raw = cell.get(attr, "1").strip()
                    if not raw.isascii() or not raw.isdecimal() or len(raw) > 6 or int(raw) < 1:
                        loc.add("invalid_table_span", field, f"Row {i + 1} has an invalid {attr}.")
                        return
                    spans.append(int(raw))
                height, width = spans
                if i + height > len(rows):
                    loc.add("invalid_table_span", field, f"Row {i + 1} extends beyond the last row.")
                    return
                for start, end, _ in active:
                    if start <= column < end:
                        column = end
                    elif column < start < column + width:
                        loc.add("overlapping_cells", field, f"Row {i + 1} overlaps a merged cell.")
                        return
                if height > 1:
                    pending.append((column, column + width, i + height))
                column += width
            widths.add(column + sum(end - start for start, end, _ in active if start >= column))
            active.extend(pending)
        if len(widths) > 1:
            loc.add("uneven_table_rows", field, "Logical column counts differ between rows.", "warning")
