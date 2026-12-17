"""Recover Office equations that could be matched to PDF layout blocks."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from lxml import etree as ET

from backend.parsing.post_processing.annotate.notes import docx, pptx, xlsx
from backend.parsing.post_processing.annotate.notes.schema import clean_ws
from backend.parsing.post_processing.structure.linear_math import linear_latex

_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_LOG = logging.getLogger(__name__)


def _xml(archive: ZipFile, part: str) -> ET._Element:
    return ET.fromstring(archive.read(part), parser=ET.XMLParser(resolve_entities=False))


def _omml(math: ET._Element) -> str | None:
    if all(child.tag == _M + "r" for child in math):
        return linear_latex("".join(math.itertext(_M + "t")))
    try:
        from docling.backend.docx.latex.omml import oMath2Latex

        return str(oMath2Latex(math)).strip() or None
    except (ImportError, AttributeError, LookupError, TypeError, ValueError):
        _LOG.debug("Unsupported Office equation", exc_info=True)
        return None


def _word(archive: ZipFile, blocks: list[dict], strike: bool) -> None:
    document = _xml(archive, "word/document.xml")
    candidates = defaultdict(list)
    for para in document.findall(f"{_W}body/{_W}p"):
        equations = para.findall(_M + "oMath")
        if len(equations) != 1:
            continue
        math = equations[0]
        if any(node.find(".//" + _W + "t") is not None for node in math.itersiblings()):
            continue
        label = clean_ws("".join(para.itertext(_W + "t")))
        if label:
            candidates[label].append((para, math))

    for label, sources in candidates.items():
        if len(sources) != 1:
            continue
        para, math = sources[0]
        matches = [
            b for b in blocks if b["type"] == "paragraph" and clean_ws(b["text"]).startswith(label)
        ]
        if len(matches) != 1:
            continue
        block = matches[0]
        tail = clean_ws(block["text"])[len(label):].replace(" ", "")
        source = clean_ws("".join(math.itertext(_M + "t"))).replace(" ", "")
        if len(tail) < 3 or not source.startswith(tail) or tail == source:
            continue
        latex = _omml(math)
        if latex:
            text = label + " $" + latex + "$"
            runs = para.findall(_W + "r") + math.findall(".//" + _M + "r")
            visible = [r for r in runs if r.find("{*}t") is not None]
            if strike and visible and all(docx._is_run_struck(r) for r in visible):
                text = f"~~{text}~~"
            block["text"] = text


def _inside(block: dict, bounds: tuple, page: dict) -> bool:
    box = block["provenance"].get("bbox")
    if not box or not page.get("width") or not page.get("height"):
        return False
    x0, y0, x1, y1 = bounds
    width, height = page["width"], page["height"]
    overlap_x = min(x1 * width, box[2]) - max(x0 * width, box[0])
    overlap_y = min(y1 * height, box[3]) - max(y0 * height, box[1])
    return overlap_x >= 0.9 * (box[2] - box[0]) and overlap_y >= 0.9 * (box[3] - box[1])


def _powerpoint(archive: ZipFile, doc: dict, pdf_path: Path) -> None:
    canvas = pptx._load_pptx_canvas_meta(pdf_path)
    slides, (sw, sh) = pptx._visible_slides_and_size(archive)
    pages = {p["page_no"]: p for p in doc["pages"]}
    for number, part in slides:
        page = pages.get(number)
        if not page:
            continue
        slide = _xml(archive, part)
        if slide.find(".//" + _M + "oMath") is None:
            continue
        dx, dy, cw, ch = canvas.get(number, (0, 0, sw, sh))
        shapes = pptx._extract_slide_shapes(archive, part, sw, sh, dx=dx, dy=dy, canvas_w=cw, canvas_h=ch)
        blocks = [b for b in doc["blocks"] if b["provenance"]["page_no"] == number]
        pending = defaultdict(list)
        for shape in slide.findall(".//{*}sp"):
            equations = shape.findall(".//" + _M + "oMath")
            info = shape.find("./{*}nvSpPr/{*}cNvPr")
            if len(equations) != 1 or info is None or info.get("id") not in shapes:
                continue
            bounds, label, _ = shapes[info.get("id")]
            hits = [b for b in blocks if _inside(b, bounds, page)]
            if len(hits) == 1 and hits[0]["type"] in {"formula", "figure"}:
                pending[hits[0]["id"]].append((hits[0], label, equations[0]))
        for items in pending.values():
            if len(items) != 1:
                continue
            block, label, math = items[0]
            if block["type"] == "formula" and label:
                continue
            latex = _omml(math)
            if latex:
                block["payload"]["latex"] = latex
                if block["type"] == "figure":
                    block["text"] = label


def _signature(latex: str) -> str:
    value = latex.replace(r"\wedge", "").replace(r"\Sigma", r"\sum").replace("=v(", r"=\sqrt(")
    return re.sub(r"[\s{}()^_~]", "", value.replace(r"\mid", "|"))


def _drawing_equations(archive: ZipFile, sheet: str) -> dict:
    matches = defaultdict(list)
    for kind, part in xlsx._resolve_rels(archive, sheet).values():
        if not kind.endswith("/drawing"):
            continue
        for para in _xml(archive, part).findall(".//{*}txBody/{*}p"):
            text = "".join(node.text or "" for node in para.findall(".//{*}t"))
            for line in text.splitlines():
                if "√" not in line and "^" not in line:
                    continue
                label, _, expr = line.rpartition(":")
                latex = linear_latex(expr)
                if latex and "=" in latex:
                    matches[_signature(latex)].append((label, latex))
    return matches


def _excel(archive: ZipFile, blocks: list[dict]) -> None:
    by_sheet = defaultdict(list)
    for block in blocks:
        if block["type"] == "formula" and block.get("heading_path"):
            latex = block["payload"].get("latex", "")
            if r"\wedge" in latex or "=v(" in latex:
                by_sheet[block["heading_path"][0]].append(block)
    if not by_sheet:
        return
    workbook = "xl/workbook.xml"
    rels = xlsx._resolve_rels(archive, workbook)
    for sheet in _xml(archive, workbook).findall("./{*}sheets/{*}sheet"):
        targets = by_sheet.get(sheet.get("name"))
        rid = sheet.get(f"{{{xlsx._R_NS}}}id")
        if not targets or rid not in rels:
            continue
        matches = _drawing_equations(archive, rels[rid][1])
        signatures = [_signature(block["payload"]["latex"]) for block in targets]
        for block in targets:
            current = block["payload"]["latex"]
            if signatures.count(_signature(current)) != 1:
                continue
            prefix = re.match(r"\\mathrm\{([^{}]*:)\}~*", current)
            body = current[prefix.end():] if prefix else current
            options = matches[_signature(body)]
            if len(options) != 1:
                continue
            label, latex = options[0]
            if (prefix[1][:-1].replace("~", " ") if prefix else "") == label.strip():
                block["payload"]["latex"] = (prefix[0] if prefix else "") + latex


def restore_office_math(doc: dict, source: Path, pdf_path: Path, *, strike: bool) -> None:
    ext = source.suffix.lower()
    if ext not in {".docx", ".pptx", ".xlsx"}:
        return
    try:
        with ZipFile(source) as archive:
            if ext == ".docx":
                _word(archive, doc["blocks"], strike)
            elif ext == ".pptx":
                _powerpoint(archive, doc, pdf_path)
            else:
                _excel(archive, doc["blocks"])
    except (OSError, BadZipFile, KeyError, ET.XMLSyntaxError, ValueError):
        _LOG.warning("Could not recover Office equations from %s", source.name, exc_info=True)
