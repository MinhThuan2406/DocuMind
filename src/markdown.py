from __future__ import annotations

import argparse
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote

import yaml

from src.models import (
    Diagram,
    Element,
    Table,
    TableCell,
    UnifiedDocumentIR,
    validate_ir_contract,
)

_HEADINGS = {"title", "section_header"}
_REPEAT_MARKERS = {"↑", "〃", "同上", "同左", '"', "”"}
_CJK = r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
_CJK_SPACE = re.compile(rf"(?<={_CJK})[^\S\n]+(?={_CJK})")
_CJK_LINE_BREAK = re.compile(rf"(?<={_CJK})[ \t]*\n[ \t]*(?={_CJK})")
_LATEX = re.compile(
    r"(?<!\\)(\$\$.*?\$\$|\$[^$\n]+\$|\\\(.*?\\\)|\\\[.*?\\\])", re.DOTALL
)
_CONTROL = re.compile(r"[\x00-\x08\x0c\x0e-\x1f\x7f-\x9f]")
_NUMBERED_ITEM = re.compile(r"^(\d+)(?:\.(?!\d)|\))\s*(.*)$")
_BULLET = re.compile(r"^(?:[-*+]\s+|[•●・▪]\s*)")


def _newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n")


def _normalize_text(text: str, *, join_lines: bool = False) -> str:
    parts = _LATEX.split(_CONTROL.sub("", _newlines(text)))
    for index in range(0, len(parts), 2):
        fragment = unicodedata.normalize("NFKC", parts[index]).replace("−", "-")
        if join_lines:
            fragment = re.sub(r"(?<![\w-])([a-z]+)-\n(?=[a-z]+\b)", r"\1", fragment)
            fragment = re.sub(
                r"(?<=[a-zA-Z0-9])[ \t]*\n[ \t]*(?=[a-zA-Z0-9])", " ", fragment
            )
            fragment = _CJK_LINE_BREAK.sub("", fragment)
        parts[index] = _CJK_SPACE.sub("", fragment)
    return "".join(parts).strip()


def _with_refs(text: str, refs: list | None) -> str:
    for start, end, label in sorted(refs or (), reverse=True):
        text = f"{text[:start]}[^{label}]{text[end:]}"
    return text


def _footnote(note: dict) -> str:
    text = _normalize_text(note["text"], join_lines=True)
    return f"[^{note['id']}]: " + text.replace("\n", "\n    ") if note["id"] else text


def _cell_text(cell: TableCell) -> str:
    resolved = cell.metadata.get("resolved_text", cell.text)
    text = resolved if isinstance(resolved, str) else cell.text
    return _normalize_text(_with_refs(text, cell.metadata.get("footnote_refs")))


def _gfm_cell(text: str) -> str:
    return re.sub(r"(?<!\\)\|", r"\|", text.replace("\n", "<br>"))


def _deprecated(item: Element | Table | TableCell | Diagram) -> bool:
    return item.metadata.get("deprecated") is True


def _table_markdown(table: Table) -> str:
    repeated = set(table.metadata.get("repeated_header_rows") or ())
    cells_by_row: dict[int, list[TableCell]] = {}
    for cell in sorted(table.cells, key=lambda cell: (cell.row, cell.col)):
        if cell.row not in repeated and not _deprecated(cell):
            cells_by_row.setdefault(cell.row, []).append(cell)
    if any(
        cell.rowspan > 1 or cell.colspan > 1 or cell.text.strip() in _REPEAT_MARKERS
        for cell in table.cells
    ):
        lines = []
        previous_label, label_end = "", 0
        for row, cells in cells_by_row.items():
            values = [(cell, _cell_text(cell)) for cell in cells if not cell.is_header]
            values = [(cell, value) for cell, value in values if value]
            if not values:
                continue
            label = previous_label if row < label_end else ""
            first_cell, first_value = values[0]
            if first_cell.col == 0 and (len(values) > 1 or first_cell.rowspan > 1):
                label = previous_label = first_value
                label_end = row + first_cell.rowspan
                values = values[1:]
            for cell, value in values:
                path = [_normalize_text(header) for header in cell.header_path]
                fields = [*path, label, value]
                lines.append(
                    "- " + " | ".join(_gfm_cell(field) for field in fields if field)
                )
        return "\n".join(lines)

    def row_markdown(cells: list[TableCell]) -> str:
        texts = {cell.col: _gfm_cell(_cell_text(cell)) for cell in cells}
        return (
            "| "
            + " | ".join(texts.get(col, "") for col in range(table.num_cols))
            + " |"
        )

    first_row = next(iter(cells_by_row), None)
    if first_row is None:
        return ""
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


def _image(alt: str, asset: str | None, references: set[PurePosixPath]) -> str:
    if not asset:
        return ""
    path = PurePosixPath(asset)
    windows_path = PureWindowsPath(asset)
    if (
        windows_path.drive
        or "\\" in asset
        or path.parts[:1] != ("assets",)
        or ".." in path.parts
        or path.suffix.lower() != ".png"
    ):
        raise ValueError(f"invalid PNG asset path: {asset!r}")
    references.add(path)
    safe_alt = (
        " ".join(alt.split())
        .replace("\\", "\\\\")
        .replace("[", r"\[")
        .replace("]", r"\]")
    )
    return f"![{safe_alt}]({quote(path.as_posix(), safe='/')})"


def _check_assets(root: Path, references: set[PurePosixPath]) -> None:
    asset_dir = root / "assets"
    actual = {
        PurePosixPath(path.relative_to(root).as_posix())
        for path in asset_dir.rglob("*")
        if path.is_file()
    }
    missing = references - actual
    orphaned = actual - references
    if missing or orphaned:
        raise ValueError(
            f"asset mismatch: missing {sorted(map(str, missing))}, unreferenced {sorted(map(str, orphaned))}"
        )
    for relative in references:
        path = root.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"asset outside output directory: {relative}")


def _element_block(
    element: Element,
    tables: dict[str, Table],
    diagrams: dict[str, Diagram],
    references: set[PurePosixPath],
) -> str:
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
    if kind == "formula" and metadata.get("latex"):
        return f"$$\n{metadata['latex']}\n$$"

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
        if table is None:
            return ""
        image = _image(
            "表",
            table.metadata.get("asset_path") or metadata.get("asset_path"),
            references,
        )
        return "\n\n".join(block for block in (_table_markdown(table), image) if block)
    if kind in ("figure", "chart"):
        diagram = diagrams.get(metadata.get("diagram_id"))
        asset = metadata.get("asset_path") or (
            diagram.cropped_image if diagram else None
        )
        caption = _normalize_text(metadata.get("caption_text") or "")
        labels = list(
            dict.fromkeys(
                [
                    caption if kind == "chart" else (caption or text),
                    *(metadata.get("inline_labels") or ()),
                ]
            )
        )
        alt = " / ".join(_normalize_text(item) for item in labels if item)
        image = _image(f"図: {alt}" if alt else "図", asset, references)
        if kind == "chart":
            return "\n\n".join(block for block in (text, image) if block)
        return image or text
    return text


def _page_number(element: Element) -> int | None:
    ref = element.source_ref
    return (ref.page or ref.slide or element.page) if ref else element.page


def _sections(elements: Iterable[Element]) -> Iterator[list[Element]]:
    section: list[Element] = []
    for element in elements:
        if element.type in _HEADINGS and section:
            yield section
            section = []
        section.append(element)
    if section:
        yield section


def _provenance(section: list[Element], page_metadata: dict[int, dict]) -> str:
    pages = []
    printed_pages = []
    section_ids = []
    for element in section:
        number = _page_number(element)
        for page in (number, *(element.metadata.get("continued_on_pages") or ())):
            if page is None:
                continue
            pages.append(page)
            info = page_metadata.get(page, {})
            if info.get("printed_page") is not None:
                printed_pages.append(info["printed_page"])
            section_ids.extend(info.get("section_ids") or [])
        printed = element.metadata.get("printed_page")
        if printed is not None:
            printed_pages.append(printed)
        section_ids.extend(element.metadata.get("section_ids") or [])
    fields = {
        "pages": pages,
        "printed_pages": printed_pages,
        "section_ids": section_ids,
    }
    parts = []
    for key, values in fields.items():
        if values:
            joined = ", ".join(
                dict.fromkeys(
                    " ".join(str(value).split()).replace("--", "—") for value in values
                )
            )
            parts.append(f"{key}: {joined}")
    return f"<!-- {' | '.join(parts)} -->" if parts else ""


def ir_to_markdown(
    ir: UnifiedDocumentIR,
    include_meta: bool = True,
    include_furniture: bool = False,
    *,
    asset_root: str | Path | None = None,
) -> str:
    metadata = ir.metadata.model_extra
    pages = metadata.get("pages") or []
    units = (
        metadata.get(
            {"slide": "slides", "sheet": "sheets"}.get(
                metadata.get("routing_unit_kind"), "pages"
            )
        )
        or []
    )
    physical_count = ir.metadata.pages_or_slides
    if physical_count is None:
        physical_count = (
            len(units)
            or max((_page_number(element) or 0 for element in ir.elements), default=0)
            or 1
        )
    frontmatter = yaml.safe_dump(
        {
            "doc_id": ir.doc_id,
            "title": ir.metadata.title
            or next(
                (element.text for element in ir.elements if element.type == "title"),
                ir.doc_id,
            ),
            "source_file": ir.source_file,
            "language": metadata.get("language", "unknown"),
            "pages": physical_count,
        },
        allow_unicode=True,
        sort_keys=False,
    ).rstrip()

    page_metadata = {
        page.get("number", index): page for index, page in enumerate(pages, start=1)
    }
    elements = (
        element
        for element in ir.elements
        if not _deprecated(element)
        and not page_metadata.get(_page_number(element), {}).get(
            "is_non_technical_page"
        )
        and (
            include_furniture
            or not (
                element.type in ("page_header", "page_footer")
                or element.metadata.get("is_running_furniture")
            )
        )
    )
    tables = {table.id: table for table in ir.tables if not _deprecated(table)}
    diagrams = {
        diagram.id: diagram for diagram in ir.diagrams if not _deprecated(diagram)
    }
    references: set[PurePosixPath] = set()
    blocks = [f"---\n{frontmatter}\n---"]
    for section in _sections(elements):
        for index, element in enumerate(section):
            block = _element_block(element, tables, diagrams, references)
            if not block:
                continue
            if index == 0 and include_meta and element.type in _HEADINGS:
                provenance = _provenance(section, page_metadata)
                if provenance:
                    block += f"\n{provenance}"
            blocks.append(block)
    if asset_root is not None:
        _check_assets(Path(asset_root), references)
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render UnifiedDocumentIR as Markdown."
    )
    parser.add_argument("ir", type=Path, help="UnifiedDocumentIR JSON file")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--no-meta", action="store_true", help="Omit HTML provenance comments"
    )
    parser.add_argument(
        "--include-furniture",
        action="store_true",
        help="Include running headers and footers",
    )
    args = parser.parse_args()
    try:
        if args.ir.resolve() == args.output.resolve():
            raise ValueError("input and output paths must differ")
        ir = validate_ir_contract(
            UnifiedDocumentIR.model_validate_json(args.ir.read_bytes())
        )
        markdown = ir_to_markdown(
            ir, not args.no_meta, args.include_furniture, asset_root=args.output.parent
        )
        args.output.write_text(markdown, encoding="utf-8", newline="\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
