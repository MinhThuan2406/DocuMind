"""Project explicit source strikes onto existing OCR text without replacing its spelling."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pymupdf
from lxml import etree as ET
from lxml import html

from backend.parsing.post_processing.annotate.notes import pptx, xlsx
from backend.parsing.post_processing.annotate.strikethrough.xml import (
    DEL_END,
    DEL_START,
    prepare_office_with_strike_markers,
)

_MARKED = re.compile(re.escape(DEL_START) + "(.*?)" + re.escape(DEL_END), re.S)


def _normalized(text: str) -> tuple[str, list[int]]:
    chars, offsets = [], []
    for i, char in enumerate(text):
        for value in unicodedata.normalize("NFKC", char).lower():
            if not value.isspace() and value not in "•●・-‐‑":
                chars.append(value)
                offsets.append(i)
    return "".join(chars), offsets


def _span(text: str, phrase: str) -> tuple[int, int] | None:
    needle, _ = _normalized(phrase)
    body, positions = _normalized(text)
    if not needle or needle not in body:
        return None
    start = body.index(needle)
    if start != body.rfind(needle):
        return None
    return positions[start], positions[start + len(needle) - 1] + 1


def _wrap(text: str, phrase: str) -> str:
    region = _span(text, phrase)
    if not region:
        return text
    start, end = region
    if text[:start].count("~~") % 2 or "~~" in text[start:end] or "$" in text[start:end]:
        return text
    return text[:start] + "~~" + text[start:end] + "~~" + text[end:]


def _mark_cell(cell, start: int, end: int) -> bool:
    if len(cell) or not cell.text or "~~" in cell.text or start >= end:
        return False
    text = cell.text
    cell.text = text[:start]
    mark = ET.SubElement(cell, "del")
    mark.text, mark.tail = text[start:end], text[end:]
    return True


def _row_score(source: list[str], cells: list) -> int:
    if len(source) != len(cells):
        return 0
    exact = 0
    for value, cell in zip(source, cells):
        original = _MARKED.sub(r"\1", value)
        actual = cell.text_content()
        left, right = _normalized(original)[0], _normalized(actual)[0]
        if original.strip() and left == right and original.strip().startswith("-") == actual.strip().startswith("-"):
            exact += 1
        elif any(c.isdigit() for c in original + actual):
            try:
                if not math.isclose(float(original), float(actual), rel_tol=1e-12):
                    return 0
                exact += 1
            except ValueError:
                return 0
        elif DEL_START in value:
            if len(left) < 4 or len(left) != len(right) or sum(a != b for a, b in zip(left, right)) != 1:
                return 0
    return exact if exact >= 2 and exact >= len(source) - 1 else 0


def _table_strikes(rows: list[list[str]], tables: list) -> set[int]:
    changed = set()
    candidates = [(i, tr.xpath("./td|./th")) for i, (_, table) in enumerate(tables) for tr in table.iter("tr")]
    for row in rows:
        if not any(DEL_START in value for value in row):
            continue
        scores = [_row_score(row, cells) for _, cells in candidates]
        best = max(scores, default=0)
        if not best or scores.count(best) != 1:
            continue
        index, cells = candidates[scores.index(best)]
        for value, cell in zip(row, cells):
            if not cell.text or len(cell):
                continue
            marked = list(_MARKED.finditer(value))
            if not marked:
                continue
            if not _MARKED.sub("", value).strip():
                region = (0, len(cell.text))
            else:
                region = _span(cell.text, marked[0][1]) if len(marked) == 1 else None
            if region and _mark_cell(cell, *region):
                changed.add(index)
    return changed


def _apply(blocks: list[dict], phrases: list[str], rows: list[list[str]], *, pdf=False) -> set[str]:
    changed = set()
    fields, tables = [], []
    for block in blocks:
        payload = block.get("payload") or {}
        if block["type"] == "table" and payload.get("html"):
            tables.append((block, html.fragment_fromstring(payload["html"])))
        elif block["type"] == "list":
            fields.extend((block, item) for item in payload.get("items", []) if isinstance(item, dict))
        elif block["type"] in {"paragraph", "heading", "caption", "figure", "footnote"} and block.get("text"):
            fields.append((block, block))
    edited = _table_strikes(rows, tables)
    for phrase in phrases:
        if len(_normalized(phrase)[0]) < 3:
            continue
        hits = [(block, field) for block, field in fields if _span(field.get("text", ""), phrase)]
        cells = []
        if pdf:
            for idx, (_, table) in enumerate(tables):
                for cell in table.xpath(".//td|.//th"):
                    if cell.text and (region := _span(cell.text, phrase)):
                        cells.append((idx, cell, region))
        if len(hits) + len(cells) != 1:
            continue
        if cells:
            idx, cell, region = cells[0]
            if _mark_cell(cell, *region):
                edited.add(idx)
        else:
            block, field = hits[0]
            updated = _wrap(field["text"], phrase)
            if updated != field["text"]:
                field["text"] = updated
                changed.add(block["id"])
    for idx in edited:
        block, table = tables[idx]
        block["payload"]["html"] = html.tostring(table, encoding="unicode")
        changed.add(block["id"])
    return changed


def _office_part(data: bytes, blocks: list[dict]) -> set[str]:
    if DEL_START.encode() not in data:
        return set()
    root = ET.fromstring(data, parser=ET.XMLParser(resolve_entities=False))
    rows = []
    for tr in root.findall(".//{*}tr"):
        cells = [c for c in tr.findall("./{*}tc") if c.get("vMerge") != "1"]
        rows.append(["".join(c.itertext("{*}t")) for c in cells])
    phrases = []
    for p in root.findall(".//{*}p"):
        if any(ET.QName(parent).localname == "tc" for parent in p.iterancestors()):
            continue
        phrases.extend(_MARKED.findall("".join(p.itertext("{*}t"))))
    return _apply(blocks, phrases, rows)


def _excel(archive: ZipFile, blocks: list[dict]) -> set[str]:
    book = "xl/workbook.xml"
    rels = xlsx._resolve_rels(archive, book)
    strings = xlsx._load_shared_strings(archive)
    changed = set()
    for sheet in ET.fromstring(archive.read(book)).findall("./{*}sheets/{*}sheet"):
        rid = sheet.get(f"{{{xlsx._R_NS}}}id")
        local = [b for b in blocks if (b.get("heading_path") or [None])[0] == sheet.get("name")]
        if not local or rid not in rels:
            continue
        cells, _ = xlsx._load_sheet_cells(archive, rels[rid][1], strings)
        rows = defaultdict(list)
        for ref, value in cells.items():
            if parsed := xlsx._parse_cell_ref(ref):
                rows[parsed[2]].append(value)
        changed.update(_apply(local, [], list(rows.values())))
    return changed


def project_strikes(source: Path, blocks: list[dict]) -> int:
    pages = defaultdict(list)
    for block in blocks:
        page_no = (block.get("provenance") or {}).get("page_no")
        if page_no:
            pages[page_no].append(block)
    changed = set()
    ext = source.suffix.lower()
    try:
        if ext == ".pdf":
            with pymupdf.open(source) as pdf:
                for page in pdf:
                    phrases = []
                    for annot in page.annots(types=[pymupdf.PDF_ANNOT_STRIKE_OUT]):
                        vertices = annot.vertices or []
                        for i in range(0, len(vertices) - 3, 4):
                            rect = pymupdf.Quad(vertices[i:i + 4]).rect
                            phrases.append(page.get_text("text", clip=rect).strip())
                    if phrases:
                        changed.update(_apply(pages[page.number + 1], phrases, [], pdf=True))
        elif ext in {".docx", ".pptx", ".xlsx"}:
            with prepare_office_with_strike_markers(source, single_diagonal=False) as marked, ZipFile(marked) as archive:
                if marked == source:
                    return 0
                if ext == ".docx":
                    changed = _office_part(archive.read("word/document.xml"), blocks)
                elif ext == ".pptx":
                    slides, _ = pptx._visible_slides_and_size(archive)
                    for number, path in slides:
                        changed.update(_office_part(archive.read(path), pages[number]))
                else:
                    changed = _excel(archive, blocks)
    except (BadZipFile, OSError, KeyError, ValueError, ET.LxmlError, SyntaxError):
        logging.getLogger(__name__).warning("Could not align source strikes for %s", source.name, exc_info=True)
    return len(changed)
