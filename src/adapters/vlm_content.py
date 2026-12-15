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
_OTSL_CELL = re.compile(r"<(?:[felux]cel|ched|rhed|srow)\s*/?>", re.IGNORECASE)
_OTSL_TOKEN = re.compile(
    r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)\s*/?>", re.IGNORECASE
)
_LATEX_TABULAR = re.compile(
    r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{[^}]*\}([\s\S]*?)\\end\{tabular\*?\}"
)
_LATEX_MULTICOL = re.compile(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{([\s\S]*)\}")
_LATEX_MULTIROW = re.compile(r"\\multirow\{(\d+)\}\{[^}]*\}\{([\s\S]*)\}")
_LATEX_RULE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\})"
)
_LATEX_ALIGN = re.compile(r"\\(begin|end)\{(?:align|eqnarray|flalign)\*?\}")
_LATEX_GATHER = re.compile(r"\\(begin|end)\{(?:gather|multline)\*?\}")
_LATEX_EQUATION = re.compile(r"\\(?:begin|end)\{(?:equation\*?|displaymath)\}")
_LATEX_DROP = re.compile(r"\\(?:label\{[^{}]*\}|nonumber\b|notag\b)")
_LATEX_STRAY_DIGIT = re.compile(r"(?<!\\)\\(?=\d)")
_LATEX_OPNAME = re.compile(r"\\operatorname\*?\{([^{}]*)\}")
_LATEX_ARG_OP = re.compile(
    r"\\(?:operatorname\*?\{\s*arg\s*(max|min)\s*\}|arg(max|min)(?![a-zA-Z]))"
)
_LATEX_NAMED_OPS = frozenset(
    {
        "max",
        "min",
        "sup",
        "inf",
        "lim",
        "det",
        "exp",
        "log",
        "ln",
        "limsup",
        "liminf",
        "sin",
        "cos",
        "tan",
    }
)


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


def math_steps(text: str) -> str | None:
    if "\n" not in text or r"\textcircled" in text or text.count(r"\(") < 2:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(line.startswith((r"\(^", r"\(\underline{\text{")) for line in lines):
        return None
    if any(re.search(r"\\\)\s+(?:\d+\s+){2,}\d+", line) for line in lines):
        return None
    options = re.findall(r"(?m)^[ \t]*[(（]([A-Da-d])[)）]", text)
    if len(options) < 2 and sum(line.startswith(r"\(") for line in lines) < 2:
        return None
    if options and "".join(options).upper() not in "ABCD":
        return None
    prefixes = [
        line.split(r"\(", 1)[0].strip() for line in lines if not line.startswith(r"\(")
    ]
    repeated = [p for p in prefixes if len(p) >= 3]
    if len(repeated) != len(set(repeated)):
        return None
    for line in lines:
        if (
            any(
                line.count(left) != line.count(right)
                for left, right in (
                    (r"\(", r"\)"),
                    (r"\[", r"\]"),
                    (r"\begin{", r"\end{"),
                    ("{", "}"),
                )
            )
            or line.count("$") % 2
        ):
            return None
    result = "\n\n".join(normalize_text(line) for line in lines)
    return (
        result
        if re.sub(r"\s+", "", result) == re.sub(r"\s+", "", normalize_text(text))
        else None
    )


def normalize_list(text: str) -> str:
    bullet = re.match(r"^[•●・▪◦‣-]\s*", text)
    if bullet:
        return "- " + text[bullet.end() :]
    return re.sub(r"^(\d+)[.)]\s*(?=[^\d\s])", r"\1. ", text, count=1)


def join_text(left: str, right: str) -> str:
    prefix, _, last = left.rpartition("\n\n")
    first, _, suffix = right.partition("\n\n")
    joined = normalize_text(f"{last}\n{first}")
    return "\n\n".join(filter(None, (prefix, joined, suffix)))


def repair_latex(text: str) -> str:
    text = text.replace(r"\\(", r"\\ (")
    text = text.strip().replace(r"\[\[", r"\[").replace(r"\]\]", r"\]")
    for start, end in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if (
            text.startswith(start)
            and text.endswith(end)
            and len(text) >= len(start) + len(end)
        ):
            text = text[len(start) : -len(end)].strip()
            break
    text = _LATEX_DROP.sub("", text)
    text = _LATEX_RULE.sub("", text)
    text = _LATEX_EQUATION.sub("", text)
    text = _LATEX_ALIGN.sub(r"\\\1{aligned}", text)
    text = _LATEX_GATHER.sub(r"\\\1{gathered}", text)
    text = re.sub(r"\\mathscr(?![a-zA-Z])", r"\\mathcal", text)
    text = _LATEX_STRAY_DIGIT.sub("", text)
    text = _LATEX_ARG_OP.sub(
        lambda m: r"\operatorname*{arg\," + (m[1] or m[2]) + "}", text
    )
    text = _LATEX_OPNAME.sub(
        lambda m: (
            "\\" + compact
            if (compact := "".join(m[1].split())) in _LATEX_NAMED_OPS
            else m[0]
        ),
        text,
    )
    return text.strip()


def _balanced_latex(text: str) -> str | None:
    depth = 0
    for token in re.findall(r"\\[\s\S]|[{}]", text):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth < 0:
                return None
    return text if text and depth == 0 else None


def parse_latex(text: str) -> str | None:
    return _balanced_latex(repair_latex(text))


def recover_latex(text: str, *, truncated: bool) -> str | None:
    body = repair_latex(text).removeprefix(r"\[").strip()
    start = re.match(r"\\begin\{array\}\{[lcr]\}", body)
    end = r"\end{array}"
    if not start or not (body.endswith(end) or truncated):
        return None
    complete = body.endswith(end)
    rows = body[start.end() :].removesuffix(end)
    depth = last_break = 0
    nested = []
    extra = None
    for m in re.finditer(r"\\(begin|end)\{([^{}]+)\}|\\[\s\S]|[{}]", rows):
        if m[1] == "begin":
            nested.append(m[2])
        elif m[1] == "end":
            if not nested or nested.pop() != m[2]:
                return None
        elif m[0] == "{":
            depth += 1
        elif m[0] == "}":
            if depth:
                depth -= 1
            elif (
                complete
                and extra is None
                and not nested
                and rows[m.end() :].lstrip().startswith(r"\\")
            ):
                extra = m.start()
            else:
                return None
        elif m[0] == r"\\" and not depth and not nested:
            last_break = m.start()
    if complete:
        if extra is None or depth or nested:
            return None
        rows = rows[:extra] + rows[extra + 1 :]
    else:
        rows = rows[:last_break]
    if not rows.strip():
        return None
    return _balanced_latex(start[0] + rows + end)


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


def _otsl_to_html(text: str) -> str:
    payload = re.split(r"</otsl>|<\|[^|]+\|>", text, maxsplit=1)[0]
    matches = list(_OTSL_TOKEN.finditer(payload))
    if not matches:
        return ""
    rows: list[list[tuple[str, str]]] = [[]]
    for index, match in enumerate(matches):
        token = match[1].lower()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(payload)
        if token == "nl":
            if rows[-1]:
                rows.append([])
            continue
        cell_text = payload[match.end() : end].strip()
        rows[-1].append((token, "" if token == "ecel" else cell_text))
    rows = [row for row in rows if row]
    if not rows:
        return ""

    content_tokens = {"fcel", "ched", "rhed", "srow"}
    min_widths = [
        max(
            (
                col + 1
                for col, (token, content) in enumerate(row)
                if token in content_tokens or content
            ),
            default=0,
        )
        for row in rows
    ]
    min_cols = max(1, max(min_widths))
    max_cols = max(len(row) for row in rows)
    num_cols = min(
        range(min_cols, max(min_cols, max_cols) + 1),
        key=lambda width: sum(abs(len(row) - width) for row in rows),
    )
    grid = [
        row[:num_cols] + [("ecel", "")] * max(0, num_cols - len(row)) for row in rows
    ]
    origin_tokens = {"fcel", "ecel", "ched", "rhed", "srow"}
    html_rows: list[str] = []
    for r, row in enumerate(grid):
        cells_html: list[str] = []
        for c, (token, content) in enumerate(row):
            if token not in origin_tokens:
                continue
            colspan = 1
            while c + colspan < num_cols and row[c + colspan][0] == "lcel":
                colspan += 1
            rowspan = 1
            while r + rowspan < len(grid) and grid[r + rowspan][c][0] == "ucel":
                rowspan += 1
            tag = "th" if token in {"ched", "rhed", "srow"} else "td"
            attrs = ""
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            cells_html.append(f"<{tag}{attrs}>{escape(content)}</{tag}>")
        if cells_html:
            html_rows.append("<tr>" + "".join(cells_html) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>" if html_rows else ""


def _latex_table_to_html(text: str) -> str:
    match = _LATEX_TABULAR.search(text)
    if not match:
        return ""
    body = _LATEX_RULE.sub("", match[1]).strip()
    raw_rows = [row.strip() for row in re.split(r"\\\\", body) if row.strip()]
    html_rows: list[str] = []
    for row_index, raw_row in enumerate(raw_rows):
        cols = [col.strip() for col in re.split(r"(?<!\\)&", raw_row)]
        tag = "th" if row_index == 0 else "td"
        cells_html: list[str] = []
        for col in cols:
            colspan, rowspan = 1, 1
            cell_text = col
            if m_col := _LATEX_MULTICOL.fullmatch(cell_text):
                colspan, cell_text = int(m_col[1]), m_col[2].strip()
            if m_row := _LATEX_MULTIROW.fullmatch(cell_text):
                rowspan, cell_text = int(m_row[1]), m_row[2].strip()
            attrs = ""
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            cells_html.append(f"<{tag}{attrs}>{escape(cell_text)}</{tag}>")
        if cells_html:
            html_rows.append("<tr>" + "".join(cells_html) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>" if html_rows else ""


def parse_table(text: str, *, table_id: str = "") -> Table | None:
    lowered = text.casefold()
    if "<table" not in lowered:
        if start := _OTSL_CELL.search(text):
            text = _otsl_to_html(text[start.start() :])
        elif r"\begin{tabular" in text:
            text = _latex_table_to_html(text)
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


_CHART_SEP_ROW = re.compile(r"^[\s|:-]+$")


def _chart_pipe_block(rows: list[str]) -> str:
    parsed_rows: list[list[str]] = []
    for line in rows:
        raw_cells = (
            line[1:-1].split("|")
            if line.startswith("|") and line.endswith("|")
            else line.split("|")
        )
        parsed_rows.append(
            [re.sub(r"(?<!\\)\|", r"\|", normalize_text(cell)) for cell in raw_cells]
        )
    num_cols = max(len(row) for row in parsed_rows)
    if (
        len(parsed_rows) >= 2
        and len(parsed_rows[0]) == num_cols - 1
        and all(len(row) == num_cols for row in parsed_rows[1:])
    ):
        parsed_rows[0] = ["", *parsed_rows[0]]
    padded = [row + [""] * (num_cols - len(row)) for row in parsed_rows]
    separator = "| " + " | ".join(["---"] * num_cols) + " |"
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        separator,
        *("| " + " | ".join(row) + " |" for row in padded[1:]),
    ]
    return "\n".join(lines)


def format_chart_table(text: str) -> str:
    cleaned = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not cleaned:
        return ""
    if "<table" in cleaned.casefold() or _OTSL_CELL.search(cleaned):
        parsed = parse_table(cleaned)
        if parsed is not None and parsed.markdown:
            return parsed.markdown

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    pipe_rows = [
        line for line in lines if "|" in line and not _CHART_SEP_ROW.fullmatch(line)
    ]
    if len(pipe_rows) < 2:
        return "\n".join(filter(None, (normalize_text(line) for line in lines)))

    blocks: list[str] = []
    current_pipe: list[str] = []
    current_text: list[str] = []
    for line in lines:
        if _CHART_SEP_ROW.fullmatch(line):
            continue
        if "|" in line:
            if current_text:
                blocks.append("\n".join(current_text))
                current_text = []
            current_pipe.append(line)
        else:
            if len(current_pipe) >= 2:
                blocks.append(_chart_pipe_block(current_pipe))
            elif current_pipe:
                current_text.extend(
                    filter(None, (normalize_text(r) for r in current_pipe))
                )
            current_pipe = []
            normalized = normalize_text(line)
            if normalized:
                current_text.append(normalized)
    if len(current_pipe) >= 2:
        blocks.append(_chart_pipe_block(current_pipe))
    elif current_pipe:
        current_text.extend(filter(None, (normalize_text(r) for r in current_pipe)))
    if current_text:
        blocks.append("\n".join(current_text))
    return "\n\n".join(blocks)
