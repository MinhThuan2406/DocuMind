"""Recover Word table grids when OCR splits vertical paragraphs into columns."""

from __future__ import annotations

import unicodedata
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from lxml import etree, html

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_vertical_tables(path: Path) -> list[ET.Element]:
    try:
        with ZipFile(path) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
    except (OSError, BadZipFile, KeyError, ET.ParseError):
        return []
    unsupported = {
        "tbl", "gridSpan", "vMerge", "hMerge", "drawing", "object", "del", "strike", "dstrike",
        "pict", "oMath", "fldSimple", "instrText",
    }
    return [
        table for table in root.findall(f"{_W}body/{_W}tbl")
        if table.find(f".//{_W}textDirection") is not None
        and not any(node.tag.split("}")[-1] in unsupported for node in table.iter() if node is not table)
    ]


def _plain_rows(markup: str) -> list[list[str]]:
    try:
        table = html.fragment_fromstring(markup)
    except (etree.ParserError, ValueError):
        return []
    if table.tag != "table" or table.xpath(".//table | .//*[@rowspan or @colspan] | .//td/* | .//th/*"):
        return []
    return [[cell.text or "" for cell in row.xpath("./td | ./th")] for row in table.iter("tr")]


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _restore_row(row: ET.Element, observed: list[str], width: int) -> str | None:
    cells = row.findall(f"{_W}tc")
    if len(cells) != width or len(observed) < width:
        return None
    pos = 0
    result = []
    for cell in cells:
        paragraphs = [
            "".join(t.text or "" for t in para.iter(f"{_W}t"))
            for para in cell.findall(f"{_W}p")
        ]
        direction = cell.find(f"{_W}tcPr/{_W}textDirection")
        vertical = direction is not None and direction.get(f"{_W}val") in {"tbRl", "tbRlV", "btLr", "tbLrV"}
        count = max(1, len(paragraphs)) if vertical and len(observed) > width else 1
        parts = observed[pos:pos + count]
        pos += count
        if len(parts) != count:
            return None
        value = _compact("".join(parts))
        if value != _compact("".join(paragraphs)):
            if not vertical:
                return None
            reversed_text = _compact("".join(reversed(paragraphs)))
            if len(value) != len(reversed_text):
                return None
            # Tolerate a single misread letter only in a long, split vertical label.
            if value != reversed_text:
                if count < 2 or len(value) < 10:
                    return None
                differences = [(a, b) for a, b in zip(value, reversed_text) if a != b]
                if len(differences) != 1 or not all(c.isalpha() for c in differences[0]):
                    return None
        result.append("<td>" + escape(" ".join(paragraphs)) + "</td>")
    return "<tr>" + "".join(result) + "</tr>" if pos == len(observed) else None


def restore_split_table(tables: list[ET.Element], first: str, second: str) -> str | None:
    top, bottom = _plain_rows(first), _plain_rows(second)
    if not top or not bottom:
        return None
    observed = top + bottom
    match = None
    for table in tables:
        width = len(table.findall(f"{_W}tblGrid/{_W}gridCol"))
        rows = table.findall(f"{_W}tr")
        if not width or width != min(len(top[0]), len(bottom[0])) or len(rows) != len(observed):
            continue
        rendered = []
        for row, values in zip(rows, observed):
            restored = _restore_row(row, values, width)
            if not restored:
                break
            rendered.append(restored)
        else:
            if match is not None:
                return None
            match = "<table>" + "".join(rendered) + "</table>"
    return match
