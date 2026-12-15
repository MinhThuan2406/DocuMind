"""Native OOXML DOCX hybrid parser with lossless text, tables, oMath, footnotes, comments, off-page textboxes & PDF visual cropping.

Why native OOXML hybrid instead of LibreOffice PDF + OCR for DOCX:
1. Word documents with floating shapes, overlapping textboxes, or off-page review notes get clipped or
   garbled when rasterized via LibreOffice PDF + Vision OCR, and CJK/Japanese text suffers OCR typos.
2. OOXML (`word/document.xml`, `footnotes.xml`, `endnotes.xml`, `comments.xml`, `charts/*.xml`, `media/*`)
   stores all text, headings, lists, merged/nested tables, `m:oMath` equations, strikethrough (`w:strike`,
   `w:dstrike`, `w:del`), and overlapping/off-page textboxes 100% losslessly.
3. Embedded raster images are extracted directly from `word/media/*` at full resolution, while native Word
   charts and on-page multi-shape diagrams are cropped from the LibreOffice preview PDF (with XML text/data
   grounding) so downstream `post/enrich` reconstructs structured `ChartData` and `DiagramData`.
"""

from __future__ import annotations

import html
import io
import posixpath
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

from backend.parsing.parser.ooxml_comments import (
    attach_docx_comments,
    extract_external_image_links,
    resolve_external_image_asset,
)
from backend.parsing.parser.pptx_native import _extract_math_text
from backend.parsing.parser.unify import SCHEMA_VERSION
from backend.parsing.parser.xlsx_native import _read_chart
from backend.parsing.post_processing.enrich.utils import json_to_mermaid
from backend.parsing.pre_processing.normalize import convert_with_libreoffice

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_C_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_FALSE_VALS = {"0", "false", "off", "none"}
_PAGE_FIELD = "\ufff9"
_PUNCT_STRIP_RE = re.compile(r"[\s/|:：\-—–·•.,;!?()（）\[\]【】「」『』]+")
_HEADING_STYLE_RE = re.compile(r"^(?:heading|toc)\s*([1-6])$", re.IGNORECASE)


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _compact(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    return _PUNCT_STRIP_RE.sub("", norm)


def _is_enabled_w_flag(elem: ET.Element | None) -> bool:
    if elem is None:
        return False
    val = elem.attrib.get(f"{{{_W_NS}}}val") or elem.attrib.get("val")
    return (val or "1").strip().lower() not in _FALSE_VALS


def _resolve_rels(zf: zipfile.ZipFile, part_path: str) -> dict[str, tuple[str, str]]:
    """Return `{rId: (rel_type, normalized_zip_path)}` for a DOCX XML part."""
    parent = posixpath.dirname(part_path)
    base = posixpath.basename(part_path)
    rels_path = posixpath.join(parent, "_rels", f"{base}.rels")
    if rels_path not in zf.namelist():
        return {}
    out: dict[str, tuple[str, str]] = {}
    try:
        root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return {}
    for rel in root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        rtype = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if not rid or not target or rel.attrib.get("TargetMode") == "External":
            continue
        resolved = posixpath.normpath(posixpath.join(parent, target)) if not target.startswith("/") else target.lstrip("/")
        out[rid] = (rtype, resolved)
    return out


def _load_heading_styles(zf: zipfile.ZipFile) -> dict[str, int]:
    """Map Word `styleId` -> heading level (1..6) from `word/styles.xml`."""
    mapping: dict[str, int] = {}
    if "word/styles.xml" not in zf.namelist():
        return mapping
    try:
        root = ET.fromstring(zf.read("word/styles.xml"))
    except ET.ParseError:
        return mapping

    for st in root.findall(f"{{{_W_NS}}}style"):
        if st.attrib.get(f"{{{_W_NS}}}type") != "paragraph":
            continue
        sid = st.attrib.get(f"{{{_W_NS}}}styleId") or ""
        if not sid:
            continue
        name_el = st.find(f"{{{_W_NS}}}name")
        sname = (name_el.attrib.get(f"{{{_W_NS}}}val", "") if name_el is not None else "").strip()
        ppr = st.find(f"{{{_W_NS}}}pPr")
        outline = ppr.find(f"{{{_W_NS}}}outlineLvl") if ppr is not None else None

        lvl: int | None = None
        if sname.lower() == "title" or sid.lower() == "title":
            lvl = 1
        elif sname.lower() == "subtitle" or sid.lower() == "subtitle":
            lvl = 2
        else:
            m = _HEADING_STYLE_RE.match(sname) or _HEADING_STYLE_RE.match(sid)
            if m:
                lvl = int(m.group(1))
            elif outline is not None:
                raw_lvl = outline.attrib.get(f"{{{_W_NS}}}val", "")
                if raw_lvl.isdigit():
                    val = int(raw_lvl)
                    if 0 <= val <= 5:
                        lvl = val + 1
        if lvl is not None:
            mapping[sid] = lvl
    return mapping


def _load_numbering_ordered(zf: zipfile.ZipFile) -> dict[tuple[str, int], bool]:
    """Map `(numId, ilvl)` -> True if ordered list, False if bulleted."""
    out: dict[tuple[str, int], bool] = {}
    if "word/numbering.xml" not in zf.namelist():
        return out
    try:
        root = ET.fromstring(zf.read("word/numbering.xml"))
    except ET.ParseError:
        return out

    abstract_fmts: dict[tuple[str, int], bool] = {}
    for ab in root.findall(f"{{{_W_NS}}}abstractNum"):
        ab_id = ab.attrib.get(f"{{{_W_NS}}}abstractNumId") or ""
        for lvl in ab.findall(f"{{{_W_NS}}}lvl"):
            ilvl_s = lvl.attrib.get(f"{{{_W_NS}}}ilvl", "0")
            ilvl = int(ilvl_s) if ilvl_s.isdigit() else 0
            nf = lvl.find(f"{{{_W_NS}}}numFmt")
            fmt = (nf.attrib.get(f"{{{_W_NS}}}val", "bullet") if nf is not None else "bullet").lower()
            abstract_fmts[(ab_id, ilvl)] = fmt not in ("bullet", "none")

    for num in root.findall(f"{{{_W_NS}}}num"):
        nid = num.attrib.get(f"{{{_W_NS}}}numId") or ""
        ab_ref = num.find(f"{{{_W_NS}}}abstractNumId")
        ab_id = ab_ref.attrib.get(f"{{{_W_NS}}}val", "") if ab_ref is not None else ""
        for (aid, ilvl), is_ord in abstract_fmts.items():
            if aid == ab_id:
                out[(nid, ilvl)] = is_ord
    return out


def _iter_children_no_fallback(elem: ET.Element):
    """Yield direct/nested elements skipping `mc:Fallback` to prevent duplicate VML shapes."""
    for ch in elem:
        if _tag_local(ch.tag) == "Fallback":
            continue
        yield ch


def _extract_run_text(run_el: ET.Element, *, html_mode: bool = False, force_strike: bool = False) -> str:
    rpr = run_el.find(f"{{{_W_NS}}}rPr")
    struck = force_strike
    if not struck and rpr is not None:
        struck = _is_enabled_w_flag(rpr.find(f"{{{_W_NS}}}strike")) or _is_enabled_w_flag(
            rpr.find(f"{{{_W_NS}}}dstrike")
        )

    parts: list[str] = []
    for ch in run_el:
        loc = _tag_local(ch.tag)
        if loc in ("t", "delText") and ch.text:
            parts.append(ch.text)
        elif loc == "tab":
            parts.append(" ")
        elif loc == "br":
            if ch.attrib.get(f"{{{_W_NS}}}type") != "page":
                parts.append("<br/>" if html_mode else "\n")
        elif loc == "cr":
            parts.append("<br/>" if html_mode else "\n")

    raw = "".join(parts)
    if not raw:
        return ""
    if html_mode:
        # Keep `<br/>` intact while escaping text
        escaped = "<br/>".join(html.escape(seg) for seg in raw.split("<br/>"))
        return f"<del>{escaped}</del>" if struck else escaped
    return f"~~{raw}~~" if struck else raw


def _extract_paragraph_info(
    p_el: ET.Element,
    *,
    html_mode: bool = False,
) -> dict[str, Any]:
    """Extract text, standalone oMath LaTeX, drawings, page breaks, and footnote/endnote refs from a `<w:p>`."""
    parts: list[str] = []
    math_only_parts: list[str] = []
    has_non_math_text = False
    drawings: list[ET.Element] = []
    has_page_break = False
    footnote_refs: list[str] = []
    endnote_refs: list[str] = []

    ppr = p_el.find(f"{{{_W_NS}}}pPr")
    if ppr is not None and _is_enabled_w_flag(ppr.find(f"{{{_W_NS}}}pageBreakBefore")):
        has_page_break = True

    def _walk(node: ET.Element, in_del: bool = False) -> None:
        nonlocal has_non_math_text, has_page_break
        for ch in node:
            loc = _tag_local(ch.tag)
            if loc == "Fallback" or loc == "pPr":
                continue
            if loc == "AlternateContent":
                # Prefer mc:Choice over mc:Fallback
                choice = next((c for c in ch if _tag_local(c.tag) == "Choice"), None)
                branch = choice if choice is not None else next((c for c in ch if _tag_local(c.tag) == "Fallback"), None)
                if branch is not None:
                    _walk(branch, in_del=in_del)
                continue
            if loc == "drawing":
                drawings.append(ch)
                continue
            if loc == "r":
                # Check for drawings, page breaks, footnote/endnote refs inside this run
                for sub in ch:
                    sloc = _tag_local(sub.tag)
                    if sloc == "AlternateContent":
                        choice = next((c for c in sub if _tag_local(c.tag) == "Choice"), None)
                        branch = choice if choice is not None else next((c for c in sub if _tag_local(c.tag) == "Fallback"), None)
                        if branch is not None:
                            for bsub in branch:
                                if _tag_local(bsub.tag) == "drawing":
                                    drawings.append(bsub)
                    elif sloc == "drawing":
                        drawings.append(sub)
                    elif sloc == "br" and sub.attrib.get(f"{{{_W_NS}}}type") == "page":
                        has_page_break = True
                    elif sloc == "footnoteReference":
                        fid = sub.attrib.get(f"{{{_W_NS}}}id")
                        if fid:
                            footnote_refs.append(fid)
                    elif sloc == "endnoteReference":
                        eid = sub.attrib.get(f"{{{_W_NS}}}id")
                        if eid:
                            endnote_refs.append(eid)
                rtxt = _extract_run_text(ch, html_mode=html_mode, force_strike=in_del)
                if rtxt:
                    parts.append(rtxt)
                    if rtxt.strip():
                        has_non_math_text = True
                continue
            if loc == "del":
                _walk(ch, in_del=True)
                continue
            if loc in ("hyperlink", "ins", "sdt", "sdtContent", "smartTag", "fldSimple"):
                _walk(ch, in_del=in_del)
                continue
            if loc in ("oMath", "oMathPara"):
                m_plain = _extract_math_text(ch, latex=False)
                m_latex = _extract_math_text(ch, latex=True)
                if m_plain:
                    parts.append(html.escape(m_plain) if html_mode else m_plain)
                if m_latex:
                    math_only_parts.append(m_latex)
                continue

    _walk(p_el, in_del=False)

    text = "".join(parts)
    if not text.strip():
        text = ""
    standalone_latex = "\n".join(math_only_parts).strip() if (math_only_parts and not has_non_math_text) else None

    style_id = ""
    num_id = ""
    ilvl = 0
    if ppr is not None:
        ps = ppr.find(f"{{{_W_NS}}}pStyle")
        if ps is not None:
            style_id = ps.attrib.get(f"{{{_W_NS}}}val", "")
        np = ppr.find(f"{{{_W_NS}}}numPr")
        if np is not None:
            nid_el = np.find(f"{{{_W_NS}}}numId")
            ilvl_el = np.find(f"{{{_W_NS}}}ilvl")
            if nid_el is not None:
                num_id = nid_el.attrib.get(f"{{{_W_NS}}}val", "")
            if ilvl_el is not None and (ilvl_el.attrib.get(f"{{{_W_NS}}}val", "")).isdigit():
                ilvl = int(ilvl_el.attrib[f"{{{_W_NS}}}val"])

    return {
        "text": text,
        "standalone_latex": standalone_latex,
        "drawings": drawings,
        "has_page_break": has_page_break,
        "footnote_refs": footnote_refs,
        "endnote_refs": endnote_refs,
        "style_id": style_id,
        "num_id": num_id,
        "ilvl": ilvl,
    }


def _load_notes_part(zf: zipfile.ZipFile, part_path: str, tag_name: str) -> dict[str, str]:
    """Extract `{id: text}` from `word/footnotes.xml` or `word/endnotes.xml`."""
    out: dict[str, str] = {}
    if part_path not in zf.namelist():
        return out
    try:
        root = ET.fromstring(zf.read(part_path))
    except ET.ParseError:
        return out

    for item in root.findall(f"{{{_W_NS}}}{tag_name}"):
        ntype = (item.attrib.get(f"{{{_W_NS}}}type") or "").lower()
        if ntype in ("separator", "continuationseparator", "continuationnotice"):
            continue
        nid = item.attrib.get(f"{{{_W_NS}}}id")
        if not nid:
            continue
        lines = []
        for p in item.findall(f"{{{_W_NS}}}p"):
            info = _extract_paragraph_info(p, html_mode=False)
            if info["text"]:
                lines.append(info["text"])
        txt = "\n".join(lines)
        if txt:
            out[nid] = txt
    return out


def _mark_page_field(root: ET.Element) -> None:
    fields: list[tuple[list[str], list[ET.Element]]] = []
    for element in root.iter():
        tag = _tag_local(element.tag)
        if tag == "fldSimple" and re.match(r"\s*PAGE\b", element.get(f"{{{_W_NS}}}instr", ""), re.I):
            text_nodes = list(element.iter(f"{{{_W_NS}}}t"))
            if text_nodes:
                text_nodes[0].text = _PAGE_FIELD
                for node in text_nodes[1:]:
                    node.text = ""
        if tag == "fldChar":
            kind = element.get(f"{{{_W_NS}}}fldCharType")
            if kind == "begin":
                fields.append(([], []))
            elif kind == "end" and fields:
                instructions, result = fields.pop()
                if result and re.match(r"\s*PAGE\b", "".join(instructions), re.I):
                    result[0].text = _PAGE_FIELD
                    for node in result[1:]:
                        node.text = ""
        elif fields and tag == "instrText":
            fields[-1][0].append(element.text or "")
        elif fields and tag == "t":
            fields[-1][1].append(element)


def _load_headers_footers(zf: zipfile.ZipFile) -> list[tuple[str, str, str]]:
    """Extract source text and a PAGE-field template for each running header/footer."""
    bands: list[tuple[str, str, str]] = []
    for name in sorted(zf.namelist()):
        is_h = name.startswith("word/header") and name.endswith(".xml")
        is_f = name.startswith("word/footer") and name.endswith(".xml")
        if not (is_h or is_f):
            continue
        try:
            root = ET.fromstring(zf.read(name))
        except ET.ParseError:
            continue
        paragraphs = root.findall(f".//{{{_W_NS}}}p")
        txt = "\n".join(info for p in paragraphs if (info := _extract_paragraph_info(p)["text"]))
        _mark_page_field(root)
        template = "\n".join(info for p in paragraphs if (info := _extract_paragraph_info(p)["text"]))
        band = ("header" if is_h else "footer", txt, template)
        if txt and band not in bands:
            bands.append(band)
    return bands


def _match_running_text(template: str, margin: str) -> str | None:
    def _signature(value: str) -> list[str]:
        return sorted(_compact(value))

    # PDF extraction can reorder adjacent text runs even when they share a baseline.
    lines = margin.splitlines()
    length = len(template.splitlines())
    static = _signature(template.replace(_PAGE_FIELD, ""))
    for start in range(len(lines) - length + 1):
        text = " ".join(lines[start:start + length])
        if _PAGE_FIELD not in template:
            if _signature(text) == static:
                return template
            continue
        for match in re.finditer(r"(?<!\w)(?:\d+|[ivxlcdm]+)(?!\w)", text, re.I):
            if _signature(text[:match.start()] + text[match.end():]) == static:
                return template.replace(_PAGE_FIELD, match[0])
    return None


def _extract_chart_grounding(zf: zipfile.ZipFile, chart_path: str) -> str:
    """Extract exact title, category labels, and series values from `word/charts/chart*.xml` as grounding text."""
    if chart_path not in zf.namelist():
        return ""
    try:
        root = ET.fromstring(zf.read(chart_path))
    except ET.ParseError:
        return ""

    parts: list[str] = []
    title_el = root.find(f".//{{{_C_NS}}}title")
    if title_el is not None:
        title_txt = "".join(t.text for t in title_el.iter() if _tag_local(t.tag) == "t" and t.text).strip()
        if title_txt:
            parts.append(f"Title: {title_txt}")

    for ser in root.findall(f".//{{{_C_NS}}}ser"):
        sname = ""
        tx = ser.find(f"{{{_C_NS}}}tx")
        if tx is not None:
            sname = "".join(v.text for v in tx.iter() if _tag_local(v.tag) == "v" and v.text).strip()
        cats = [
            v.text.strip()
            for v in ser.findall(f".//{{{_C_NS}}}cat//{{{_C_NS}}}v")
            if v.text and v.text.strip()
        ]
        vals = [
            v.text.strip()
            for v in ser.findall(f".//{{{_C_NS}}}val//{{{_C_NS}}}v")
            if v.text and v.text.strip()
        ]
        if vals:
            pairs = (
                ", ".join(f"{c}={v}" for c, v in zip(cats, vals))
                if len(cats) == len(vals)
                else ", ".join(vals)
            )
            parts.append(f"{sname or 'Series'}: {pairs}")

    return " | ".join(parts)


def _extract_docx_table_payload(
    tbl_el: ET.Element,
) -> tuple[dict[str, Any], list[ET.Element]]:
    """Convert a Word `<w:tbl>` into Unified Schema table payload (HTML + Markdown) and return embedded drawings."""
    rows = tbl_el.findall(f"{{{_W_NS}}}tr")
    if not rows:
        return {"caption": "", "html": "", "markdown": "", "has_merged_cells": False, "image_path": None}, []

    embedded_drawings: list[ET.Element] = []
    has_merged = False

    # Build a 2D logical cell matrix to resolve `gridSpan` and `vMerge` accurately
    parsed_rows: list[list[dict[str, Any]]] = []
    for r_idx, tr in enumerate(rows):
        tr_pr = tr.find(f"{{{_W_NS}}}trPr")
        is_hdr_row = r_idx == 0 or (tr_pr is not None and tr_pr.find(f"{{{_W_NS}}}tblHeader") is not None)
        row_cells: list[dict[str, Any]] = []
        col_cursor = 0
        for tc in tr.findall(f"{{{_W_NS}}}tc"):
            tc_pr = tc.find(f"{{{_W_NS}}}tcPr")
            colspan = 1
            vmerge_state: str | None = None
            if tc_pr is not None:
                gs = tc_pr.find(f"{{{_W_NS}}}gridSpan")
                if gs is not None:
                    raw_gs = gs.attrib.get(f"{{{_W_NS}}}val", "1")
                    if raw_gs.isdigit():
                        colspan = max(1, int(raw_gs))
                vm = tc_pr.find(f"{{{_W_NS}}}vMerge")
                if vm is not None:
                    vmerge_state = (vm.attrib.get(f"{{{_W_NS}}}val") or "continue").lower()

            if colspan > 1 or vmerge_state is not None:
                has_merged = True

            # Extract cell paragraphs + nested tables
            cell_html_parts: list[str] = []
            cell_md_parts: list[str] = []
            for ch in tc:
                loc = _tag_local(ch.tag)
                if loc == "p":
                    inf_h = _extract_paragraph_info(ch, html_mode=True)
                    inf_m = _extract_paragraph_info(ch, html_mode=False)
                    if inf_h["drawings"]:
                        embedded_drawings.extend(inf_h["drawings"])
                    if inf_h["text"]:
                        cell_html_parts.append(inf_h["text"])
                    if inf_m["text"]:
                        cell_md_parts.append(inf_m["text"])
                elif loc == "tbl":
                    sub_pay, sub_dr = _extract_docx_table_payload(ch)
                    embedded_drawings.extend(sub_dr)
                    sub_html = (sub_pay.get("html") or "").strip()
                    if sub_html:
                        cell_html_parts.append(sub_html)
                    sub_md = (sub_pay.get("markdown") or "").strip()
                    if sub_md:
                        sub_lines = [
                            ln.strip("| ").replace(" | ", " : ")
                            for ln in sub_md.splitlines()
                            if ln.strip() and not set(ln.replace("|", "").replace("-", "").strip()) == set()
                        ]
                        cell_md_parts.append(" / ".join(sub_lines))

            row_cells.append({
                "col": col_cursor,
                "colspan": colspan,
                "rowspan": 1,
                "vmerge": vmerge_state,
                "is_header": is_hdr_row,
                "html": "<br/>".join(cell_html_parts),
                "md": " ".join(cell_md_parts).replace("|", "\\|").replace("\n", " ").strip(),
                "skip": vmerge_state == "continue",
            })
            col_cursor += colspan
        parsed_rows.append(row_cells)

    # Resolve rowspans for `vMerge="continue"` cells
    for r_idx, r_cells in enumerate(parsed_rows):
        for cell in r_cells:
            if not cell["skip"]:
                continue
            col = cell["col"]
            for prev_r in range(r_idx - 1, -1, -1):
                owner = next((c for c in parsed_rows[prev_r] if not c["skip"] and c["col"] == col), None)
                if owner is not None:
                    owner["rowspan"] += 1
                    break

    html_rows: list[str] = []
    md_grid: list[list[str]] = []
    for r_cells in parsed_rows:
        h_cells: list[str] = []
        m_row: list[str] = []
        for cell in r_cells:
            if cell["skip"]:
                m_row.extend([""] * cell["colspan"])
                continue
            tag = "th" if cell["is_header"] else "td"
            attrs = ""
            if cell["colspan"] > 1:
                attrs += f' colspan="{cell["colspan"]}"'
            if cell["rowspan"] > 1:
                attrs += f' rowspan="{cell["rowspan"]}"'
            h_cells.append(f"<{tag}{attrs}>{cell['html']}</{tag}>")
            m_row.append(cell["md"])
            if cell["colspan"] > 1:
                m_row.extend([""] * (cell["colspan"] - 1))
        if h_cells:
            html_rows.append("<tr>" + "".join(h_cells) + "</tr>")
        if m_row:
            md_grid.append(m_row)

    html_str = f"<table>{''.join(html_rows)}</table>" if html_rows else ""
    md_str = ""
    if md_grid:
        max_cols = max(len(r) for r in md_grid)
        padded = [r + [""] * (max_cols - len(r)) for r in md_grid]
        lines = [
            "| " + " | ".join(padded[0]) + " |",
            "| " + " | ".join(["---"] * max_cols) + " |",
        ]
        for r in padded[1:]:
            lines.append("| " + " | ".join(r) + " |")
        md_str = "\n".join(lines)

    return {
        "caption": "",
        "html": html_str,
        "markdown": md_str,
        "has_merged_cells": has_merged,
        "image_path": None,
    }, embedded_drawings


def _crop_pdf_visual_cluster(
    fitz_doc: Any,
    pdfium_doc: Any,
    page_cache: dict[int, Image.Image],
    page_no: int,
    out_path: Path,
    used_rects_by_page: dict[int, list[tuple[float, float, float, float]]],
    *,
    grounding_terms: list[str] | None = None,
    min_w: float = 80.0,
    min_h: float = 55.0,
) -> tuple[bool, list[float] | None]:
    """Find the best unused vector-drawing cluster (chart/diagram) on `page_no` and crop it to `out_path`.

    Filters out full-page/panel background rectangles so unrelated layout sections never merge into a
    whole-page crop, and uses `grounding_terms` (chart title / diagram node labels from OOXML) to pick
    the exact matching visual region when multiple clusters exist on the same page.
    """
    if fitz_doc is None or pdfium_doc is None or page_no < 1 or page_no > len(fitz_doc):
        return False, None

    page = fitz_doc[page_no - 1]
    pw, ph = float(page.rect.width), float(page.rect.height)
    raw_rects: list[tuple[float, float, float, float]] = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        w, h = x1 - x0, y1 - y0
        # Ignore full-page frames, large background panels, and column dividers
        if w > pw * 0.78 or h > ph * 0.65:
            continue
        if (w * h) > 0.45 * pw * ph:
            continue
        if w < 3.0 and h < 3.0:
            continue
        raw_rects.append((x0, y0, x1, y1))

    if not raw_rects:
        return False, None

    # Cluster nearby vector rects (tight 12pt tolerance so separate panels never merge)
    n = len(raw_rects)
    parent = list(range(n))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    tol = 12.0
    for i in range(n):
        ax0, ay0, ax1, ay1 = raw_rects[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = raw_rects[j]
            if not (ax1 + tol < bx0 or bx1 + tol < ax0 or ay1 + tol < by0 or by1 + tol < ay0):
                _union(i, j)

    comp_rects: dict[int, list[tuple[float, float, float, float]]] = {}
    for i, r in enumerate(raw_rects):
        comp_rects.setdefault(_find(i), []).append(r)

    used = used_rects_by_page.get(page_no, [])
    norm_terms = [_compact(t) for t in (grounding_terms or []) if len(_compact(t)) >= 3]
    candidates: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for rects in comp_rects.values():
        if len(rects) < 4:
            continue
        ux0 = max(0.0, min(r[0] for r in rects))
        uy0 = max(0.0, min(r[1] for r in rects))
        ux1 = min(pw, max(r[2] for r in rects))
        uy1 = min(ph, max(r[3] for r in rects))
        cw, ch = ux1 - ux0, uy1 - uy0
        if cw < min_w or ch < min_h:
            continue
        # Never accept a cluster that swallows nearly the whole page
        if (cw * ch) > 0.60 * pw * ph:
            continue
        # Skip if heavily overlapping an already-cropped cluster on this page
        overlap = False
        for ur in used:
            ix = min(ux1, ur[2]) - max(ux0, ur[0])
            iy = min(uy1, ur[3]) - max(uy0, ur[1])
            if ix > 0 and iy > 0 and (ix * iy) / max(1.0, cw * ch) > 0.5:
                overlap = True
                break
        if overlap:
            continue

        # Score how many OOXML grounding terms appear inside this visual cluster on the PDF
        hits = 0
        if norm_terms:
            try:
                import pymupdf

                clip_txt = _compact(page.get_text("text", clip=pymupdf.Rect(ux0 - 8, uy0 - 8, ux1 + 8, uy1 + 8)) or "")
                hits = sum(1 for nt in norm_terms if nt[:20] in clip_txt)
            except Exception:
                hits = 0
        candidates.append((hits, uy0, (ux0, uy0, ux1, uy1)))

    if not candidates:
        return False, None

    # Prefer the cluster with the most grounding term hits, breaking ties by top-to-bottom reading order
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[0][2]
    used_rects_by_page.setdefault(page_no, []).append(chosen)

    if (page_no - 1) not in page_cache:
        page_cache[page_no - 1] = pdfium_doc[page_no - 1].render(scale=2.0).to_pil().convert("RGB")
    img = page_cache[page_no - 1]
    iw, ih = img.size
    sx = iw / max(1.0, pw)
    sy = ih / max(1.0, ph)
    pad = 10
    left = max(0, int(chosen[0] * sx) - pad)
    top = max(0, int(chosen[1] * sy) - pad)
    right = min(iw, int(chosen[2] * sx) + pad)
    bottom = min(ih, int(chosen[3] * sy) + pad)
    if right <= left + 8 or bottom <= top + 8:
        return False, None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.crop((left, top, right, bottom)).save(out_path, format="PNG")
    return True, [round(v, 2) for v in chosen]


def parse_docx_native(
    input_path: str | Path,
    *,
    output_dir: str | Path,
    red_flags: tuple[str, ...] = (),
    source_dir: Path | None = None,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Parse a `.docx` natively from OOXML into Unified Document JSON v1.0.0 + LibreOffice preview PDF."""
    src = Path(input_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)

    # Render preview PDF via LibreOffice (used for UI preview, page numbering, and chart/diagram cropping)
    preview_pdf_path = out_dir / f"{src.stem}.pdf"
    if not preview_pdf_path.exists():
        convert_with_libreoffice(src, preview_pdf_path, "pdf", soffice_path=soffice_path, timeout=timeout)

    fitz_doc = None
    if preview_pdf_path.exists():
        try:
            import pymupdf  # optional (installed in Docker; pypdfium2 fallback used if absent)

            fitz_doc = pymupdf.open(str(preview_pdf_path))
        except ImportError:
            fitz_doc = None
    pdfium_doc = pdfium.PdfDocument(str(preview_pdf_path)) if preview_pdf_path.exists() else None
    page_cache: dict[int, Image.Image] = {}
    used_visual_rects: dict[int, list[tuple[float, float, float, float]]] = {}

    pages: list[dict[str, Any]] = []
    compact_pdf_pages: dict[int, str] = {}
    if fitz_doc is not None:
        for i in range(len(fitz_doc)):
            pg = fitz_doc[i]
            pno = i + 1
            pages.append({
                "page_no": pno,
                "width": round(float(pg.rect.width), 2),
                "height": round(float(pg.rect.height), 2),
            })
            compact_pdf_pages[pno] = _compact(pg.get_text("text") or "")
    elif pdfium_doc is not None:
        for i in range(len(pdfium_doc)):
            pg = pdfium_doc[i]
            pno = i + 1
            pw, ph = pg.get_size()
            pages.append({
                "page_no": pno,
                "width": round(float(pw), 2),
                "height": round(float(ph), 2),
            })
            try:
                tp = pg.get_textpage()
                compact_pdf_pages[pno] = _compact(tp.get_text_bounded() or "")
            except Exception:
                compact_pdf_pages[pno] = ""

    num_pages = len(pages) or 1

    def _resolve_page_no(probe_text: str, current_page: int) -> int:
        cp = _compact(probe_text)
        if len(cp) >= 5 and compact_pdf_pages:
            needle = cp[:36]
            # Search forward from current_page first to preserve monotonic flow
            for pno in range(max(1, current_page), num_pages + 1):
                if needle in compact_pdf_pages.get(pno, ""):
                    return pno
        return max(1, min(current_page, num_pages))

    blocks: list[dict[str, Any]] = []
    order = 0
    fig_seq = 0
    heading_path: list[str] = []
    emitted_footnotes: set[str] = set()
    pending_page_footnotes: dict[int, list[str]] = {}
    pending_endnotes: list[str] = []

    def _append_block(
        btype: str,
        text: str,
        payload: dict[str, Any],
        *,
        page_no: int,
        source_label: str,
        source_id: str,
        bbox: list[float] | None = None,
        include_in_markdown: bool = True,
    ) -> None:
        nonlocal order
        order += 1
        blocks.append({
            "id": f"b_{order:04d}",
            "order": order,
            "type": btype,
            "heading_path": list(heading_path),
            "text": text,
            "payload": payload,
            "enrichment": None,
            "provenance": {
                "page_no": page_no,
                "page_end": None,
                "bbox": bbox,
                "source_backend": "xml_docx",
                "source_label": source_label,
                "source_id": source_id,
            },
            "include_in_markdown": include_in_markdown,
        })

    def _flush_list(list_buf: list[dict[str, Any]], ordered: bool, page_no: int) -> None:
        if not list_buf:
            return
        _append_block(
            "list",
            "",
            {"ordered": ordered, "items": list(list_buf)},
            page_no=page_no,
            source_label="docx_list",
            source_id=f"p{page_no}_list_{order + 1}",
        )
        list_buf.clear()

    def _flush_page_footnotes(page_no: int, footnotes_map: dict[str, str]) -> None:
        fids = pending_page_footnotes.pop(page_no, [])
        for fid in fids:
            if fid in emitted_footnotes or fid not in footnotes_map:
                continue
            emitted_footnotes.add(fid)
            _append_block(
                "footnote",
                f"[{fid}] {footnotes_map[fid]}",
                {"marker": f"[{fid}]", "detection_source": "native"},
                page_no=page_no,
                source_label="docx_footnote",
                source_id=f"fn_{fid}",
            )

    try:
        with zipfile.ZipFile(src, "r") as zf:
            doc_rels = _resolve_rels(zf, "word/document.xml")
            heading_styles = _load_heading_styles(zf)
            num_ordered = _load_numbering_ordered(zf)
            footnotes_map = _load_notes_part(zf, "word/footnotes.xml", "footnote")
            endnotes_map = _load_notes_part(zf, "word/endnotes.xml", "endnote")
            running_bands = _load_headers_footers(zf)

            def _save_blip_image(blip_el: ET.Element, page_no: int, label_prefix: str = "fig") -> str | None:
                nonlocal fig_seq
                rid = blip_el.attrib.get(f"{{{_R_NS}}}embed", "")
                if rid not in doc_rels:
                    return None
                _, media_path = doc_rels[rid]
                if media_path not in zf.namelist():
                    return None
                try:
                    raw = zf.read(media_path)
                    fig_seq += 1
                    rel = f"imgs/p{page_no:02d}_{label_prefix}_{fig_seq:04d}.png"
                    with Image.open(io.BytesIO(raw)) as im:
                        im.convert("RGB").save(out_dir / rel, format="PNG")
                    return rel
                except Exception:
                    return None

            def _process_drawings(drawings: list[ET.Element], page_no: int) -> None:
                nonlocal fig_seq
                for d_idx, dr in enumerate(drawings, start=1):
                    # 1. Native Word Chart
                    chart_el = dr.find(f".//{{{_C_NS}}}chart")
                    if chart_el is not None:
                        rid = chart_el.attrib.get(f"{{{_R_NS}}}id", "")
                        chart_path = doc_rels[rid][1] if rid in doc_rels else ""
                        grounding = _extract_chart_grounding(zf, chart_path) if chart_path else ""
                        native_chart = _read_chart(zf, chart_path) if chart_path and chart_path in zf.namelist() else None
                        fig_seq += 1
                        rel = f"imgs/p{page_no:02d}_chart_{fig_seq:04d}.png"
                        chart_terms = [seg.split(":", 1)[-1].strip() for seg in grounding.split("|") if seg.strip()]
                        cropped, bbox = _crop_pdf_visual_cluster(
                            fitz_doc,
                            pdfium_doc,
                            page_cache,
                            page_no,
                            out_dir / rel,
                            used_visual_rects,
                            grounding_terms=chart_terms,
                        )
                        if cropped or native_chart is not None:
                            payload: dict[str, Any] = {
                                "caption": native_chart.title if native_chart is not None else "",
                                "image_path": rel if cropped else "",
                                "ocr_text": grounding,
                            }
                            if chart_path:
                                payload["chart_part"] = chart_path
                            _append_block(
                                "figure",
                                "",
                                payload,
                                page_no=page_no,
                                source_label="docx_chart",
                                source_id=f"p{page_no}_chart_{fig_seq}",
                                bbox=bbox if cropped else None,
                            )
                            if native_chart is not None:
                                blocks[-1]["enrichment"] = {
                                    "image_type": "chart",
                                    "charts": [native_chart.model_dump()],
                                    "chart_mermaid": [json_to_mermaid(native_chart)],
                                }
                        elif grounding:
                            _append_block(
                                "paragraph",
                                grounding,
                                {},
                                page_no=page_no,
                                source_label="docx_chart_text",
                                source_id=f"p{page_no}_chart_txt_{fig_seq}",
                            )
                        continue

                    # 2. Check multi-shape diagram (Word canvas `wpc`, group `wgp` with >=2 shapes, or >=3 textboxes)
                    txbxs = list(dr.findall(f".//{{{_W_NS}}}txbxContent"))
                    blips = list(dr.findall(f".//{{{_A_NS}}}blip"))
                    has_wpc = any(_tag_local(e.tag) == "wpc" for e in dr.iter())
                    has_wgp = any(_tag_local(e.tag) == "wgp" for e in dr.iter())

                    if (has_wpc or has_wgp or len(txbxs) >= 3) and not blips:
                        shape_texts: list[str] = []
                        nested_tables: list[dict[str, Any]] = []
                        for tb in txbxs:
                            sub_tbls = tb.findall(f"{{{_W_NS}}}tbl")
                            if sub_tbls:
                                for stbl in sub_tbls:
                                    pay, _ = _extract_docx_table_payload(stbl)
                                    if pay.get("html") or pay.get("markdown"):
                                        nested_tables.append(pay)
                            for tp in tb.findall(f"{{{_W_NS}}}p"):
                                tinf = _extract_paragraph_info(tp, html_mode=False)
                                if tinf["text"]:
                                    shape_texts.append(tinf["text"])

                        grounding = " | ".join(shape_texts)
                        # If it looks like a flowchart/diagram (>=3 shapes or canvas), try cropping from PDF
                        if has_wpc or len(txbxs) >= 3:
                            fig_seq += 1
                            rel = f"imgs/p{page_no:02d}_diag_{fig_seq:04d}.png"
                            cropped, bbox = _crop_pdf_visual_cluster(
                                fitz_doc,
                                pdfium_doc,
                                page_cache,
                                page_no,
                                out_dir / rel,
                                used_visual_rects,
                                grounding_terms=shape_texts,
                            )
                            if cropped:
                                _append_block(
                                    "figure",
                                    "",
                                    {"caption": "", "image_path": rel, "ocr_text": grounding},
                                    page_no=page_no,
                                    source_label="docx_diagram",
                                    source_id=f"p{page_no}_diag_{fig_seq}",
                                    bbox=bbox,
                                )
                            elif grounding:
                                _append_block(
                                    "paragraph",
                                    "\n".join(shape_texts),
                                    {},
                                    page_no=page_no,
                                    source_label="docx_diagram_text",
                                    source_id=f"p{page_no}_diag_txt_{fig_seq}",
                                )
                        else:
                            # Small 2-shape group (e.g. overlapping textboxes): preserve each textbox verbatim!
                            for t_idx, stxt in enumerate(shape_texts, start=1):
                                _append_block(
                                    "paragraph",
                                    stxt,
                                    {},
                                    page_no=page_no,
                                    source_label="docx_textbox",
                                    source_id=f"p{page_no}_grp_{d_idx}_{t_idx}",
                                )
                        for nt in nested_tables:
                            _append_block(
                                "table",
                                "",
                                nt,
                                page_no=page_no,
                                source_label="docx_textbox_table",
                                source_id=f"p{page_no}_tx_tbl_{order + 1}",
                            )
                        continue

                    # 3. Embedded raster image(s) (`a:blip`)
                    if blips and not txbxs:
                        for bl in blips:
                            rel = _save_blip_image(bl, page_no, "fig")
                            if rel:
                                _append_block(
                                    "figure",
                                    "",
                                    {"caption": "", "image_path": rel},
                                    page_no=page_no,
                                    source_label="docx_pic",
                                    source_id=f"p{page_no}_fig_{fig_seq}",
                                )
                        continue

                    # 4. Single/double textbox (callout, floating note, overlapping layer, or off-page box)
                    for tb in txbxs:
                        sub_tbls = tb.findall(f"{{{_W_NS}}}tbl")
                        for stbl in sub_tbls:
                            pay, sub_dr = _extract_docx_table_payload(stbl)
                            if pay.get("html") or pay.get("markdown"):
                                _append_block(
                                    "table",
                                    "",
                                    pay,
                                    page_no=page_no,
                                    source_label="docx_textbox_table",
                                    source_id=f"p{page_no}_tx_tbl_{order + 1}",
                                )
                            if sub_dr:
                                _process_drawings(sub_dr, page_no)

                        tb_lines: list[str] = []
                        for tp in tb.findall(f"{{{_W_NS}}}p"):
                            tinf = _extract_paragraph_info(tp, html_mode=False)
                            if tinf["drawings"]:
                                _process_drawings(tinf["drawings"], page_no)
                            if tinf["text"]:
                                tb_lines.append(tinf["text"])
                        tb_txt = "\n".join(tb_lines).strip()
                        if tb_txt:
                            _append_block(
                                "paragraph",
                                tb_txt,
                                {},
                                page_no=page_no,
                                source_label="docx_textbox",
                                source_id=f"p{page_no}_tx_{order + 1}",
                            )

                    # Also save any blip co-located inside a textbox drawing
                    for bl in blips:
                        rel = _save_blip_image(bl, page_no, "fig")
                        if rel:
                            _append_block(
                                "figure",
                                "",
                                {"caption": "", "image_path": rel},
                                page_no=page_no,
                                source_label="docx_pic",
                                source_id=f"p{page_no}_fig_{fig_seq}",
                            )

            root = ET.fromstring(zf.read("word/document.xml"))
            body = root.find(f"{{{_W_NS}}}body")
            if body is not None:
                cur_page = 1
                list_buf: list[dict[str, Any]] = []
                list_ordered = False
                list_page = 1

                for child in body:
                    loc = _tag_local(child.tag)
                    if loc == "p":
                        info = _extract_paragraph_info(child, html_mode=False)
                        if info["has_page_break"] and not info["text"] and not info["drawings"]:
                            _flush_list(list_buf, list_ordered, list_page)
                            _flush_page_footnotes(cur_page, footnotes_map)
                            cur_page = min(num_pages, cur_page + 1)
                            continue

                        if info["text"]:
                            new_page = _resolve_page_no(info["text"], cur_page)
                            if new_page > cur_page:
                                _flush_list(list_buf, list_ordered, list_page)
                                _flush_page_footnotes(cur_page, footnotes_map)
                                cur_page = new_page

                        if info["footnote_refs"]:
                            pending_page_footnotes.setdefault(cur_page, []).extend(info["footnote_refs"])
                        if info["endnote_refs"]:
                            pending_endnotes.extend(info["endnote_refs"])

                        # Standalone oMath equation
                        if info["standalone_latex"]:
                            _flush_list(list_buf, list_ordered, list_page)
                            _append_block(
                                "formula",
                                "",
                                {"latex": info["standalone_latex"], "display": True},
                                page_no=cur_page,
                                source_label="docx_omath",
                                source_id=f"p{cur_page}_eq_{order + 1}",
                            )
                        elif info["text"]:
                            hlvl = heading_styles.get(info["style_id"])
                            if hlvl is not None:
                                _flush_list(list_buf, list_ordered, list_page)
                                heading_path = heading_path[: hlvl - 1] + [info["text"]]
                                _append_block(
                                    "heading",
                                    info["text"],
                                    {"level": hlvl},
                                    page_no=cur_page,
                                    source_label="docx_heading",
                                    source_id=f"p{cur_page}_h_{order + 1}",
                                )
                            elif info["num_id"]:
                                is_ord = num_ordered.get((info["num_id"], info["ilvl"]), False)
                                if list_buf and (is_ord != list_ordered or cur_page != list_page):
                                    _flush_list(list_buf, list_ordered, list_page)
                                list_ordered = is_ord
                                list_page = cur_page
                                list_buf.append({"text": info["text"], "level": info["ilvl"]})
                            else:
                                _flush_list(list_buf, list_ordered, list_page)
                                _append_block(
                                    "paragraph",
                                    info["text"],
                                    {},
                                    page_no=cur_page,
                                    source_label="docx_paragraph",
                                    source_id=f"p{cur_page}_p_{order + 1}",
                                )

                        if info["drawings"]:
                            _flush_list(list_buf, list_ordered, list_page)
                            _process_drawings(info["drawings"], cur_page)

                        if info["has_page_break"]:
                            _flush_list(list_buf, list_ordered, list_page)
                            _flush_page_footnotes(cur_page, footnotes_map)
                            cur_page = min(num_pages, cur_page + 1)

                    elif loc == "tbl":
                        _flush_list(list_buf, list_ordered, list_page)
                        pay, emb_drawings = _extract_docx_table_payload(child)
                        probe = (pay.get("markdown") or "")[:60]
                        if probe:
                            new_page = _resolve_page_no(probe, cur_page)
                            if new_page > cur_page:
                                _flush_page_footnotes(cur_page, footnotes_map)
                                cur_page = new_page
                        if pay.get("html") or pay.get("markdown"):
                            _append_block(
                                "table",
                                "",
                                pay,
                                page_no=cur_page,
                                source_label="docx_table",
                                source_id=f"p{cur_page}_tbl_{order + 1}",
                            )
                        if emb_drawings:
                            _process_drawings(emb_drawings, cur_page)

                _flush_list(list_buf, list_ordered, list_page)
                for pno in sorted(list(pending_page_footnotes.keys())):
                    _flush_page_footnotes(pno, footnotes_map)

                # Emit referenced (or any remaining) endnotes on the last page
                emitted_endnotes: set[str] = set()
                all_endnote_ids = pending_endnotes + [k for k in endnotes_map if k not in pending_endnotes]
                for eid in all_endnote_ids:
                    if eid in emitted_endnotes or eid not in endnotes_map:
                        continue
                    emitted_endnotes.add(eid)
                    _append_block(
                        "footnote",
                        f"[{eid}] {endnotes_map[eid]}",
                        {"marker": f"[{eid}]", "detection_source": "native"},
                        page_no=num_pages,
                        source_label="docx_endnote",
                        source_id=f"en_{eid}",
                    )

            margins: dict[tuple[int, str], str] = {}
            if pdfium_doc is not None and running_bands:
                for pno, page in enumerate(pdfium_doc, 1):
                    width, height = page.get_size()
                    textpage = page.get_textpage()
                    try:
                        margins[pno, "header"] = textpage.get_text_bounded(0, height * 0.82, width, height)
                        margins[pno, "footer"] = textpage.get_text_bounded(0, 0, width, height * 0.18)
                    finally:
                        textpage.close()
            emitted_bands: set[tuple[int, str, str]] = set()
            for band_idx, (kind, source_text, template) in enumerate(running_bands, 1):
                for pno in range(1, num_pages + 1):
                    if margins:
                        text = _match_running_text(template, margins.get((pno, kind), ""))
                    else:
                        text = source_text if pno == (1 if kind == "header" else num_pages) else None
                    if text and (pno, kind, text) not in emitted_bands:
                        emitted_bands.add((pno, kind, text))
                        _append_block(
                            kind, text, {}, page_no=pno, source_label=f"docx_{kind}",
                            source_id=f"{kind}_{band_idx}_p{pno}", include_in_markdown=False,
                        )
    finally:
        if fitz_doc is not None:
            fitz_doc.close()
        if pdfium_doc is not None:
            pdfium_doc.close()

    band_order = {"header": -1, "footer": 1}
    blocks.sort(key=lambda block: (block["provenance"]["page_no"], band_order.get(block["type"], 0)))
    for n, block in enumerate(blocks, 1):
        block["id"] = f"b_{n:04d}"
        block["order"] = n

    unified: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": src.stem,
            "source_file": src.name,
            "source_format": "docx",
            "parser_backend": "xml_docx",
            "sheet_name": None,
            "num_pages": len(pages) or 1,
            "languages": [],
            "red_flags": list(red_flags),
        },
        "pages": pages,
        "blocks": blocks,
    }

    asset_root = source_dir or src.parent
    with zipfile.ZipFile(src, "r") as zf_ext:
        for ext_idx, (rid, target) in enumerate(extract_external_image_links(zf_ext, "word/document.xml"), start=1):
            order += 1
            resolved_img = resolve_external_image_asset(asset_root, target, out_dir, "docx_ext", ext_idx)
            blocks.append({
                "id": f"b_{order:04d}",
                "order": order,
                "type": "figure",
                "heading_path": [],
                "text": "",
                "payload": {"caption": "", "image_path": resolved_img, "external_src": target, "ocr_text": ""},
                "enrichment": None,
                "provenance": {
                    "page_no": 1,
                    "page_end": None,
                    "bbox": None,
                    "source_backend": "xml_docx",
                    "source_label": "docx_external_image",
                    "source_id": rid,
                },
                "include_in_markdown": True,
            })

    # Attach Word comments (`word/comments.xml` + `commentsExtended.xml`)
    attach_docx_comments(unified, src)
    return unified
