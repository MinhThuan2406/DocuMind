from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from html import escape

from lxml import etree, html

from src.markdown import _table_markdown
from src.models import Table, TableCell

_CJK = r"[\u2e80-\u2fff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]"
_MATH = re.compile(
    r"(?<!\\)(\$\$[\s\S]+?\$\$|\$[^\n$]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\])"
)
_GLYPH = re.compile(r"\(cid:\d+\)|[\ue000-\uf8ff\U000f0000-\U0010fffd]", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f]")
_DITTO = frozenset({"↑", "〃", "同上", "同左", '"', "”"})
_CONTINUED = re.compile(r"[（(]\s*(?:続き?|continued)\s*[)）]", re.IGNORECASE)
_OTSL_CELL = re.compile(r"<[felux]cel>")


def has_unmapped_glyph(text: str) -> bool:
    return bool(_GLYPH.search(text))


def normalize_text(text: str, *, code: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if code:
        return text

    parts = _MATH.split(text)
    for index in range(0, len(parts), 2):
        part = unicodedata.normalize("NFKC", _CONTROL.sub("", parts[index])).replace(
            "−", "-"
        )
        part = re.sub(
            r"(?<![\w-])([a-z]+)-[ \t]*\n[ \t]*([a-z]+)(?![\w-])", r"\1\2", part
        )
        part = re.sub(r"(?<=-)[ \t]*\n[ \t]*(?=\w)", "", part)
        part = re.sub(rf"(?<={_CJK})\s+(?={_CJK})", "", part)
        parts[index] = re.sub(r"[ \t]*\n[ \t]*", " ", part)
    return "".join(parts).strip()


def normalize_list(text: str) -> str:
    bullet = re.match(r"^[•●・▪◦‣-]\s*", text)
    if bullet:
        return "- " + text[bullet.end() :]
    return re.sub(r"^(\d+)[.)]\s*(?=[^\d\s])", r"\1. ", text, count=1)


def join_text(left: str, right: str) -> str:
    return normalize_text(f"{left}\n{right}")


def parse_latex(text: str) -> str | None:
    text = text.strip()
    for start, end in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if (
            text.startswith(start)
            and text.endswith(end)
            and len(text) >= len(start) + len(end)
        ):
            text = text[len(start) : -len(end)].strip()
            break
    depth = 0
    for token in re.findall(r"\\[\s\S]|[{}]", text):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth < 0:
                return None
    return text if text and depth == 0 else None


def _span(value: str | None, maximum: int) -> int:
    return (
        min(int(value), maximum)
        if value and re.fullmatch(r"[1-9][0-9]{0,5}", value)
        else 1
    )


def _cell_text(cell: html.HtmlElement) -> str:
    for node in cell.xpath(".//math"):
        latex = node.get("alttext") or node.xpath(
            "string(.//annotation[@encoding='application/x-tex'])"
        )
        latex = latex or node.text_content().strip()
        if latex:
            node.tail = "$" + latex + "$" + (node.tail or "")
        node.drop_tree()
    for node in cell.xpath(".//br"):
        node.tail = "\n" + (node.tail or "")
        node.drop_tree()
    text = re.sub(
        r"\\\((.+?)\\\)",
        lambda m: "$" + m[1] + "$",
        cell.text_content(),
        flags=re.DOTALL,
    )
    return normalize_text(text)


def parse_table(text: str, *, table_id: str = "") -> Table | None:
    if "<table" not in text.casefold() and (start := _OTSL_CELL.search(text)):
        try:
            from mineru_vl_utils.post_process.otsl2html import convert_otsl_to_html

            payload = re.split(
                r"</otsl>|<\|[^|]+\|>", text[start.start() :], maxsplit=1
            )[0]
            text = convert_otsl_to_html(payload)
        except (ImportError, IndexError, TypeError, ValueError):
            return None
    try:
        root = html.fragment_fromstring(text, create_parent=True)
    except (etree.Error, ValueError):
        return None
    matches = root.xpath(".//table[not(ancestor::table)]")
    if not matches:
        return None
    grid = matches[0]
    for node in grid.xpath(".//script | .//style | .//table"):
        node.drop_tree()
    rows = grid.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
    cells: list[TableCell] = []
    occupied: dict[int, int] = {}
    for row_index, row in enumerate(rows):
        column = 0
        for node in row.xpath("./td | ./th"):
            rowspan = _span(node.get("rowspan"), len(rows) - row_index)
            colspan = _span(node.get("colspan"), 1000)
            while any(
                occupied.get(col, 0) > row_index
                for col in range(column, column + colspan)
            ):
                column += 1
            for col in range(column, column + colspan):
                occupied[col] = row_index + rowspan
            cells.append(
                TableCell(
                    row=row_index,
                    col=column,
                    rowspan=rowspan,
                    colspan=colspan,
                    text=_cell_text(node),
                    is_header=node.tag == "th" or row.getparent().tag == "thead",
                    is_merged=rowspan > 1 or colspan > 1,
                )
            )
            column += colspan
    if not any(cell.text for cell in cells):
        return None

    headers: dict[int, list[TableCell]] = defaultdict(list)
    rows_html: dict[int, list[str]] = defaultdict(list)
    for cell in cells:
        if cell.is_header and cell.text:
            for col in range(cell.col, cell.col + cell.colspan):
                headers[col].append(cell)
        elif not cell.is_header:
            for header in headers[cell.col]:
                if header.row < cell.row and (
                    not cell.header_path or cell.header_path[-1] != header.text
                ):
                    cell.header_path.append(header.text)

        tag = "th" if cell.is_header else "td"
        spans = "".join(
            f' {key}="{value}"'
            for key, value in (("rowspan", cell.rowspan), ("colspan", cell.colspan))
            if value > 1
        )
        rows_html[cell.row].append(f"<{tag}{spans}>{escape(cell.text)}</{tag}>")

    header_end = 0
    for row_index in range(len(rows)):
        if not rows_html[row_index] or not all(
            node.startswith("<th") for node in rows_html[row_index]
        ):
            break
        header_end += 1
    markup = [
        "<tr>" + "".join(rows_html[index]) + "</tr>" for index in range(len(rows))
    ]
    head = "<thead>" + "".join(markup[:header_end]) + "</thead>" if header_end else ""
    result = Table(
        id=table_id,
        num_rows=len(rows),
        num_cols=max(occupied) + 1,
        cells=cells,
        html="<table>"
        + head
        + "<tbody>"
        + "".join(markup[header_end:])
        + "</tbody></table>",
    )
    result.markdown = _table_markdown(result)
    return result


def resolve_ditto(table: Table) -> None:
    active: dict[tuple[int, int], TableCell] = {}
    for cell in sorted(table.cells, key=lambda value: (value.row, value.col)):
        if cell.text in _DITTO:
            location = (
                (cell.row, cell.col - 1)
                if cell.text == "同左"
                else (cell.row - 1, cell.col)
            )
            previous = active.get(location)
            if previous and not previous.is_header:
                inherited = previous.metadata.get("resolved_text", previous.text)
                if inherited and inherited not in _DITTO:
                    cell.metadata["resolved_text"] = inherited
        for row in range(cell.row, cell.row + cell.rowspan):
            for col in range(cell.col, cell.col + cell.colspan):
                active[row, col] = cell
    table.markdown = _table_markdown(table)


def is_continued_caption(text: str) -> bool:
    return bool(_CONTINUED.search(text))
