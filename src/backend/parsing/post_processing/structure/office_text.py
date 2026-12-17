"""Align OCR text and repeated row labels with native Office content."""

import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from lxml import etree as ET
from lxml import html

from backend.parsing.post_processing.annotate.notes import pptx, xlsx


def _key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("¥", "\\")


def _text(node) -> str:
    return "".join(t.text or "" for t in node.iter("{*}t"))


def _index(values):
    groups = defaultdict(set)
    for value in values:
        key = _key(value)
        if len(key) >= 5 and re.search(r"[一-龯]", key):
            groups[len(key)].add("".join(unicodedata.normalize("NFKC", value).split()))
    return groups


def _correct(text: str, groups: dict) -> str:
    key = _key(text)
    candidates = groups.get(len(key))
    if not candidates or any(_key(c) == key for c in candidates):
        return text
    matches = []
    for candidate in candidates:
        diff = [i for i, (a, b) in enumerate(zip(key, _key(candidate))) if a != b]
        if len(diff) == 1 and re.fullmatch("[一-龯ー]{2}", key[diff[0]] + candidate[diff[0]]):
            matches.append((diff[0], candidate))
    if len(matches) != 1:
        return text
    pos, source = matches[0]
    offsets = [i for i, char in enumerate(text) if not char.isspace()]
    if len(offsets) != len(key):
        return text
    i = offsets[pos]
    corrected = list(text)
    corrected[i] = source[pos]
    for index, offset in enumerate(offsets):
        if text[offset] == "¥" and source[index] == "\\":
            corrected[offset] = "\\"
    return "".join(corrected)


def _restore_labels(table, originals) -> bool:
    rows = table.xpath("./tr | ./tbody/tr")
    if not rows or any(not len(row) for row in rows):
        return False
    changed = False
    for original in originals:
        source_rows = [r.findall("./{*}tc") for r in original.findall("./{*}tr")]
        if any(not row for row in source_rows):
            continue
        cells = [row[0] for row in source_rows]
        if len(cells) != len(rows) or _key(_text(cells[0])) != _key(rows[0][0].text_content()):
            continue
        merges = [c.find("./{*}tcPr/{*}vMerge") for c in cells]
        for start, merge in enumerate(merges):
            if merge is None or merge.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val") != "restart":
                continue
            end = start + 1
            while end < len(rows) and merges[end] is not None and not _text(cells[end]).strip():
                end += 1
            span = end - start
            labels = [r[0] for r in rows[start:end]]
            label = _key(labels[0].text_content())
            if span < 2 or not label or _key(_text(cells[start])) not in {label, label * span}:
                continue
            if any(len(c) or c.attrib or _key(c.text or "") != label for c in labels):
                continue
            if any(
                len(c) < 2 or len(r) < 2 or _key(_text(c[1])) != _key(r[1].text_content())
                for c, r in zip(source_rows[start:end], rows[start:end])
            ):
                continue
            labels[0].set("rowspan", str(span))
            for cell in labels[1:]:
                cell.getparent().remove(cell)
            changed = True
        if changed:
            break
    return changed


def _restore_cells(table, groups) -> bool:
    changed = False
    for cell in table.xpath(".//td | .//th"):
        if len(cell) or not cell.text:
            continue
        corrected = _correct(cell.text, groups)
        if corrected != cell.text:
            cell.text = corrected
            changed = True
    return changed


def _align(blocks, values, originals=None):
    groups = _index(values)
    for block in blocks:
        if block["type"] == "paragraph" and originals is not None:
            block["text"] = _correct(block["text"], groups)
        if block["type"] != "table":
            continue
        payload = block["payload"]
        markup = payload.get("html")
        if not markup:
            continue
        table = html.fragment_fromstring(markup)
        changed = _restore_labels(table, originals) if originals is not None else _restore_cells(table, groups)
        if changed:
            payload["html"] = html.tostring(table, encoding="unicode")


def restore_office_text(blocks: list[dict], source: Path) -> None:
    ext = source.suffix.lower()
    if ext not in {".docx", ".pptx", ".xlsx"}:
        return
    try:
        with ZipFile(source) as archive:
            if ext == ".docx":
                doc = ET.fromstring(archive.read("word/document.xml"))
                values = [_text(p) for p in doc.findall("./{*}body/{*}p")]
                _align(blocks, values, doc.findall("./{*}body/{*}tbl"))
            elif ext == ".pptx":
                slides, _ = pptx._visible_slides_and_size(archive)
                for page, part in slides:
                    local = [b for b in blocks if b["provenance"].get("page_no") == page]
                    slide = ET.fromstring(archive.read(part))
                    _align(local, (_text(c) for c in slide.iter("{*}tc")))
            else:
                book = "xl/workbook.xml"
                rels = xlsx._resolve_rels(archive, book)
                strings = xlsx._load_shared_strings(archive)
                for sheet in ET.fromstring(archive.read(book)).findall("./{*}sheets/{*}sheet"):
                    rid = sheet.get(f"{{{xlsx._R_NS}}}id")
                    local = [b for b in blocks if (b.get("heading_path") or [None])[0] == sheet.get("name")]
                    if local and rid in rels:
                        cells, _ = xlsx._load_sheet_cells(archive, rels[rid][1], strings)
                        _align(local, cells.values())
    except (BadZipFile, OSError, KeyError, ValueError, ET.LxmlError, SyntaxError):
        logging.getLogger(__name__).warning("Cannot align Office text for %s", source.name, exc_info=True)
