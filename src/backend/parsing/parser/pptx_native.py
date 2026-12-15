"""Native OOXML PPTX parser with off-canvas, overlapping text, speaker notes, and expanded-canvas PDF support.

Why native OOXML instead of PDF + OCR for PPTX:
1. LibreOffice Impress clips PDF export strictly to `p:sldSz`, silently discarding off-canvas shapes/tables/images
   and all speaker notes (`ppt/notesSlides/*.xml`).
2. Vision OCR flattens overlapping, rotated, or coincident textboxes into garbled pixel blobs, whereas OOXML
   stores every `<p:sp>` text layer losslessly with exact coordinates, rotation, and strikethrough attributes.
3. Embedded images, charts, and connector diagram clusters are still cropped/extracted into `imgs/` as `figure`
   blocks so downstream `post/enrich` (VLM) reconstructs structured `ChartData` and `DiagramData`.
"""

from __future__ import annotations

import html
import io
import math
import posixpath
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

from backend.parsing.parser.ooxml_comments import (
    _build_comment_block,
    extract_external_image_links,
    extract_pptx_slide_comments,
    load_pptx_authors,
    resolve_external_image_asset,
)
from backend.parsing.parser.unify import SCHEMA_VERSION
from backend.parsing.parser.xlsx_native import _read_chart
from backend.parsing.post_processing.enrich.schema import DiagramData, DiagramEdge, DiagramNode
from backend.parsing.post_processing.enrich.utils import json_to_mermaid
from backend.parsing.pre_processing.normalize import convert_with_libreoffice

EMU_PER_PT = 12700.0

_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_C_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_NS = {
    "p": _P_NS,
    "a": _A_NS,
    "r": _R_NS,
    "c": _C_NS,
    "m": _M_NS,
    "rel": _PKG_REL_NS,
}


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _emu_to_pt(val: float) -> float:
    return val / EMU_PER_PT


def _rotated_aabb(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rot_deg: float,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned bounding box enclosing `(x0, y0, x1, y1)` rotated by `rot_deg` around its center."""
    if abs(rot_deg) <= 0.1:
        return (x0, y0, x1, y1)
    rad = math.radians(rot_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nw = w * c + h * s
    nh = w * s + h * c
    return (cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh)


def _read_xfrm_emu(elem: ET.Element) -> tuple[float, float, float, float, float] | None:
    """Read `(x, y, cx, cy, rot_deg)` in EMU from a shape/pic/graphicFrame/grpSp element."""
    xfrm = None
    for path in (
        f"{{{_P_NS}}}spPr/{{{_A_NS}}}xfrm",
        f"{{{_P_NS}}}grpSpPr/{{{_A_NS}}}xfrm",
        f"{{{_P_NS}}}xfrm",
    ):
        xfrm = elem.find(path)
        if xfrm is not None:
            break
    if xfrm is None:
        return None
    off = xfrm.find(f"{{{_A_NS}}}off")
    ext = xfrm.find(f"{{{_A_NS}}}ext")
    if off is None or ext is None:
        return None
    try:
        x = float(off.attrib.get("x", "0"))
        y = float(off.attrib.get("y", "0"))
        cx = float(ext.attrib.get("cx", "0"))
        cy = float(ext.attrib.get("cy", "0"))
        rot = float(xfrm.attrib.get("rot", "0")) / 60000.0
    except ValueError:
        return None
    return (x, y, cx, cy, rot)


def _read_ch_xfrm_emu(grp: ET.Element) -> tuple[float, float, float, float] | None:
    xfrm = grp.find(f"{{{_P_NS}}}grpSpPr/{{{_A_NS}}}xfrm")
    if xfrm is None:
        return None
    ch_off = xfrm.find(f"{{{_A_NS}}}chOff")
    ch_ext = xfrm.find(f"{{{_A_NS}}}chExt")
    if ch_off is None or ch_ext is None:
        return None
    try:
        return (
            float(ch_off.attrib.get("x", "0")),
            float(ch_off.attrib.get("y", "0")),
            float(ch_ext.attrib.get("cx", "0")),
            float(ch_ext.attrib.get("cy", "0")),
        )
    except ValueError:
        return None


def _map_rect(
    rect: tuple[float, float, float, float],
    transform: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    """Map `(x0, y0, x1, y1)` through `(tx, ty, sx, sy)` affine scale+translate."""
    if transform is None:
        return rect
    tx, ty, sx, sy = transform
    x0, y0, x1, y1 = rect
    return (tx + x0 * sx, ty + y0 * sy, tx + x1 * sx, ty + y1 * sy)


def _compose_group_transform(
    parent_tf: tuple[float, float, float, float] | None,
    grp_rect: tuple[float, float, float, float],
    ch_rect: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    gx, gy, gcx, gcy = grp_rect
    if ch_rect is None or ch_rect[2] <= 0 or ch_rect[3] <= 0:
        local = (0.0, 0.0, 1.0, 1.0)
    else:
        cx0, cy0, ccx, ccy = ch_rect
        sx = gcx / ccx
        sy = gcy / ccy
        local = (gx - cx0 * sx, gy - cy0 * sy, sx, sy)
    if parent_tf is None:
        return local
    ptx, pty, psx, psy = parent_tf
    ltx, lty, lsx, lsy = local
    return (ptx + ltx * psx, pty + lty * psy, psx * lsx, psy * lsy)


def _resolve_rels(zf: zipfile.ZipFile, part_path: str) -> dict[str, tuple[str, str]]:
    """Return `{rId: (type_uri, resolved_zip_path)}` for a PPTX part."""
    parent = posixpath.dirname(part_path)
    base = posixpath.basename(part_path)
    rels_path = posixpath.join(parent, "_rels", f"{base}.rels")
    if rels_path not in zf.namelist():
        return {}
    root = ET.fromstring(zf.read(rels_path))
    out: dict[str, tuple[str, str]] = {}
    for rel in root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        rtype = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if not rid or not target:
            continue
        if target.startswith("/"):
            resolved = target.lstrip("/")
        else:
            resolved = posixpath.normpath(posixpath.join(parent, target))
        out[rid] = (rtype, resolved)
    return out


def _ordered_slide_paths(zf: zipfile.ZipFile) -> tuple[list[str], tuple[float, float]]:
    """Return `(ordered_slide_zip_paths, (slide_w_emu, slide_h_emu))` from `ppt/presentation.xml`."""
    pres = ET.fromstring(zf.read("ppt/presentation.xml"))
    sld_sz = pres.find(f"{{{_P_NS}}}sldSz")
    sw = float(sld_sz.attrib.get("cx", "12192000")) if sld_sz is not None else 12192000.0
    sh = float(sld_sz.attrib.get("cy", "6858000")) if sld_sz is not None else 6858000.0

    pres_rels = _resolve_rels(zf, "ppt/presentation.xml")
    paths: list[str] = []
    for sld_id in pres.findall(f".//{{{_P_NS}}}sldIdLst/{{{_P_NS}}}sldId"):
        rid = sld_id.attrib.get(f"{{{_R_NS}}}id", "")
        if rid in pres_rels:
            _, target = pres_rels[rid]
            if target in zf.namelist():
                paths.append(target)

    if not paths:
        paths = sorted(
            (n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)),
            key=lambda s: int(re.findall(r"\d+", s)[-1]),
        )
    return paths, (sw, sh)


_SHAPE_CONTAINER_TAGS = frozenset({"sp", "pic", "graphicFrame", "cxnSp", "grpSp", "AlternateContent"})

_LATEX_SYMBOL_MAP = {
    "Δ": r"\Delta ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "θ": r"\theta ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "π": r"\pi ",
    "σ": r"\sigma ",
    "Σ": r"\Sigma ",
    "Ω": r"\Omega ",
    "−": "-",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≠": r"\neq ",
    "±": r"\pm ",
    "×": r"\times ",
    "÷": r"\div ",
    "∞": r"\infty ",
}


def _unwrap_alternate_content(ac_elem: ET.Element) -> list[ET.Element]:
    """Select the active branch (`mc:Choice` preferred, else `mc:Fallback`) of an `<mc:AlternateContent>` node."""
    choice = None
    fallback = None
    for ch in ac_elem:
        loc = _tag_local(ch.tag)
        if loc == "Choice" and choice is None:
            choice = ch
        elif loc == "Fallback" and fallback is None:
            fallback = ch
    for branch in (choice, fallback):
        if branch is None:
            continue
        children = [c for c in branch if _tag_local(c.tag) in _SHAPE_CONTAINER_TAGS]
        if children:
            return children
    return []


_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ", "0123456789+-=()aeoxhklmnpst")
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", "0123456789+-=()ni")
_SUBSCRIPT_RUN_RE = re.compile(r"([₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ]+)")
_SUPERSCRIPT_RUN_RE = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ]+)")


def _extract_math_text(elem: ET.Element, *, latex: bool = False) -> str:
    """Recursively convert an OOXML `m:oMath` / `a14:m` subtree to readable text or LaTeX."""

    def _norm(s: str) -> str:
        if latex:
            s = _SUBSCRIPT_RUN_RE.sub(lambda m: f"_{{{m.group(1).translate(_SUBSCRIPT_MAP)}}}", s)
            s = _SUPERSCRIPT_RUN_RE.sub(lambda m: f"^{{{m.group(1).translate(_SUPERSCRIPT_MAP)}}}", s)
            s = unicodedata.normalize("NFKC", s)
            for ch, rep in _LATEX_SYMBOL_MAP.items():
                if ch in s:
                    s = s.replace(ch, rep)
            return s
        # Keep Unicode sub/superscripts intact in plain-text math mode
        return "".join(
            ch if (_SUBSCRIPT_RUN_RE.fullmatch(ch) or _SUPERSCRIPT_RUN_RE.fullmatch(ch)) else unicodedata.normalize("NFKC", ch)
            for ch in s
        )

    def _walk(node: ET.Element) -> str:
        loc = _tag_local(node.tag)
        if loc == "AlternateContent":
            # Prefer mc:Choice over mc:Fallback for equation blocks
            for pref in ("Choice", "Fallback"):
                for ch in node:
                    if _tag_local(ch.tag) == pref:
                        res = _walk(ch)
                        if res:
                            return res
            return ""
        if loc == "t":
            return _norm(node.text or "")
        if loc == "r":
            return "".join(_walk(c) for c in node if _tag_local(c.tag) == "t")
        if loc == "d":
            dpr = node.find(f"{{{_M_NS}}}dPr")
            beg = "("
            end = ")"
            sep = ","
            if dpr is not None:
                bc = dpr.find(f"{{{_M_NS}}}begChr")
                ec = dpr.find(f"{{{_M_NS}}}endChr")
                sc = dpr.find(f"{{{_M_NS}}}sepChr")
                if bc is not None:
                    beg = bc.attrib.get(f"{{{_M_NS}}}val", beg)
                if ec is not None:
                    end = ec.attrib.get(f"{{{_M_NS}}}val", end)
                if sc is not None:
                    sep = sc.attrib.get(f"{{{_M_NS}}}val", sep)
            inner = sep.join(_walk(e) for e in node.findall(f"{{{_M_NS}}}e"))
            return f"{beg}{inner}{end}"
        if loc == "sSub":
            base = _walk(e) if (e := node.find(f"{{{_M_NS}}}e")) is not None else ""
            sub = _walk(s) if (s := node.find(f"{{{_M_NS}}}sub")) is not None else ""
            if not sub:
                return base
            return f"{base}_{{{sub}}}" if latex else f"{base}_{sub}"
        if loc == "sSup":
            base = _walk(e) if (e := node.find(f"{{{_M_NS}}}e")) is not None else ""
            sup = _walk(s) if (s := node.find(f"{{{_M_NS}}}sup")) is not None else ""
            if not sup:
                return base
            return f"{base}^{{{sup}}}" if latex else f"{base}^{sup}"
        if loc == "sSubSup":
            base = _walk(e) if (e := node.find(f"{{{_M_NS}}}e")) is not None else ""
            sub = _walk(s) if (s := node.find(f"{{{_M_NS}}}sub")) is not None else ""
            sup = _walk(sp) if (sp := node.find(f"{{{_M_NS}}}sup")) is not None else ""
            if latex:
                return f"{base}_{{{sub}}}^{{{sup}}}"
            return f"{base}_{sub}^{sup}"
        if loc == "f":
            num = _walk(n) if (n := node.find(f"{{{_M_NS}}}num")) is not None else ""
            den = _walk(d) if (d := node.find(f"{{{_M_NS}}}den")) is not None else ""
            return rf"\frac{{{num}}}{{{den}}}" if latex else f"({num})/({den})"
        if loc == "rad":
            deg = _walk(d) if (d := node.find(f"{{{_M_NS}}}deg")) is not None else ""
            body = _walk(e) if (e := node.find(f"{{{_M_NS}}}e")) is not None else ""
            if latex:
                return rf"\sqrt[{deg}]{{{body}}}" if deg else rf"\sqrt{{{body}}}"
            return f"√({body})"
        if loc in ("rPr", "dPr", "sSubPr", "sSupPr", "sSubSupPr", "fPr", "radPr", "ctrlPr", "oMathParaPr"):
            return ""
        return "".join(_walk(c) for c in node)

    raw = _walk(elem).strip()
    return re.sub(r"\s{2,}", " ", raw)


def _extract_standalone_math_latex(tx_body: ET.Element) -> str | None:
    """Return LaTeX string if `tx_body` contains ONLY OOXML math (`m:oMath`/`a14:m`) with no regular text runs."""
    math_parts: list[str] = []
    for p in tx_body.findall(f"{{{_A_NS}}}p"):
        for ch in p:
            loc = _tag_local(ch.tag)
            if loc in ("r", "fld"):
                t_el = ch.find(f"{{{_A_NS}}}t")
                if t_el is not None and (t_el.text or "").strip():
                    return None
            elif loc in ("m", "oMath", "oMathPara", "AlternateContent"):
                m_latex = _extract_math_text(ch, latex=True)
                if m_latex:
                    math_parts.append(m_latex)
    if not math_parts:
        return None
    return "\n".join(math_parts).strip()


def _extract_paragraph_text(p_elem: ET.Element, *, html_strike: bool = False) -> tuple[str, int, bool, bool, float | None]:
    """Extract paragraph text (with strikethrough markers), list level, bullet/ordered flags, and max font pt."""
    ppr = p_elem.find(f"{{{_A_NS}}}pPr")
    lvl = 0
    is_bullet = False
    is_ordered = False
    if ppr is not None:
        try:
            lvl = int(ppr.attrib.get("lvl", "0"))
        except ValueError:
            lvl = 0
        has_bu_none = ppr.find(f"{{{_A_NS}}}buNone") is not None
        if not has_bu_none:
            if ppr.find(f"{{{_A_NS}}}buAutoNum") is not None:
                is_bullet = True
                is_ordered = True
            elif ppr.find(f"{{{_A_NS}}}buChar") is not None:
                is_bullet = True

    parts: list[str] = []
    max_font_pt: float | None = None

    for child in p_elem:
        local = _tag_local(child.tag)
        if local == "r":
            rpr = child.find(f"{{{_A_NS}}}rPr")
            t_elem = child.find(f"{{{_A_NS}}}t")
            txt = t_elem.text if t_elem is not None and t_elem.text else ""
            if not txt:
                continue
            strike = False
            if rpr is not None:
                st_val = (rpr.attrib.get("strike") or "").lower()
                strike = st_val in ("sngstrike", "dblstrike")
                sz = rpr.attrib.get("sz")
                if sz and sz.isdigit():
                    pt = int(sz) / 100.0
                    if max_font_pt is None or pt > max_font_pt:
                        max_font_pt = pt
            if strike:
                parts.append(f"<del>{html.escape(txt)}</del>" if html_strike else f"~~{txt}~~")
            else:
                parts.append(html.escape(txt) if html_strike else txt)
        elif local == "br":
            parts.append("<br/>" if html_strike else "\n")
        elif local == "fld":
            t_elem = child.find(f"{{{_A_NS}}}t")
            if t_elem is not None and t_elem.text:
                parts.append(html.escape(t_elem.text) if html_strike else t_elem.text)
        elif local in ("m", "oMath", "oMathPara"):
            mtxt = _extract_math_text(child)
            if mtxt:
                parts.append(html.escape(mtxt) if html_strike else mtxt)
        elif local == "AlternateContent":
            # PowerPoint stores modern equations inside mc:AlternateContent/mc:Choice/a14:m/m:oMath
            mtxt = _extract_math_text(child)
            if mtxt:
                parts.append(html.escape(mtxt) if html_strike else mtxt)

    text = "".join(parts).strip()
    return text, lvl, is_bullet, is_ordered, max_font_pt


def _extract_table_payload(tbl_elem: ET.Element) -> dict[str, Any]:
    """Convert an OOXML `<a:tbl>` element into Unified Schema table payload (HTML + Markdown)."""
    rows = tbl_elem.findall(f"{{{_A_NS}}}tr")
    if not rows:
        return {"caption": "", "html": "", "markdown": "", "has_merged_cells": False, "image_path": None}

    has_merged = False
    html_rows: list[str] = []
    md_grid: list[list[str]] = []

    for r_idx, tr in enumerate(rows):
        tcs = tr.findall(f"{{{_A_NS}}}tc")
        html_cells: list[str] = []
        md_row: list[str] = []
        for tc in tcs:
            if tc.attrib.get("hMerge") == "1" or tc.attrib.get("vMerge") == "1":
                has_merged = True
                continue
            colspan = int(tc.attrib.get("gridSpan", "1") or "1")
            rowspan = int(tc.attrib.get("rowSpan", "1") or "1")
            if colspan > 1 or rowspan > 1:
                has_merged = True

            paras_html: list[str] = []
            paras_md: list[str] = []
            tx_body = tc.find(f"{{{_A_NS}}}txBody")
            if tx_body is not None:
                for p in tx_body.findall(f"{{{_A_NS}}}p"):
                    th, _, _, _, _ = _extract_paragraph_text(p, html_strike=True)
                    tm, _, _, _, _ = _extract_paragraph_text(p, html_strike=False)
                    if th:
                        paras_html.append(th)
                    if tm:
                        paras_md.append(tm)

            cell_html = "<br/>".join(paras_html)
            cell_md = " ".join(paras_md).replace("|", "\\|").replace("\n", " ")
            tag = "th" if r_idx == 0 else "td"
            attrs = ""
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            html_cells.append(f"<{tag}{attrs}>{cell_html}</{tag}>")
            md_row.append(cell_md)
            for _ in range(colspan - 1):
                md_row.append("")

        if html_cells:
            html_rows.append("<tr>" + "".join(html_cells) + "</tr>")
            md_grid.append(md_row)

    table_html = "<table>" + "".join(html_rows) + "</table>" if html_rows else ""
    table_md = ""
    if md_grid:
        max_cols = max(len(r) for r in md_grid)
        padded = [r + [""] * (max_cols - len(r)) for r in md_grid]
        lines = [
            "| " + " | ".join(padded[0]) + " |",
            "| " + " | ".join(["---"] * max_cols) + " |",
        ]
        for r in padded[1:]:
            lines.append("| " + " | ".join(r) + " |")
        table_md = "\n".join(lines)

    return {
        "caption": "",
        "html": table_html,
        "markdown": table_md,
        "has_merged_cells": has_merged,
        "image_path": None,
    }


def _extract_chart_grounding_text(zf: zipfile.ZipFile, chart_path: str) -> str:
    """Extract chart title, category labels, and series names/values from `ppt/charts/chartN.xml` for VLM grounding."""
    if chart_path not in zf.namelist():
        return ""
    try:
        root = ET.fromstring(zf.read(chart_path))
    except ET.ParseError:
        return ""
    tokens: list[str] = []
    for t in root.findall(f".//{{{_A_NS}}}t"):
        if t.text and t.text.strip():
            tokens.append(t.text.strip())
    for v in root.findall(f".//{{{_C_NS}}}v"):
        if v.text and v.text.strip():
            tokens.append(v.text.strip())
    return " | ".join(tokens[:80])


@dataclass
class _SlideCanvasLayout:
    orig_w_emu: float
    orig_h_emu: float
    new_w_emu: float
    new_h_emu: float
    dx_emu: float
    dy_emu: float
    expanded: bool


def _compute_canvas_layout(zf: zipfile.ZipFile, slide_paths: list[str], sw: float, sh: float) -> _SlideCanvasLayout:
    """Compute global bounding box across all slides to determine if off-canvas expansion is needed."""
    min_x, min_y = 0.0, 0.0
    max_x, max_y = sw, sh

    def _walk(container: ET.Element, parent_tf: tuple[float, float, float, float] | None) -> None:
        nonlocal min_x, min_y, max_x, max_y
        for child in container:
            local = _tag_local(child.tag)
            if local == "AlternateContent":
                for sub in _unwrap_alternate_content(child):
                    # Walk unwrapped shape(s) inside a temporary list via direct handling
                    sub_loc = _tag_local(sub.tag)
                    if sub_loc == "grpSp":
                        xf = _read_xfrm_emu(sub)
                        if xf is None:
                            continue
                        x, y, cx, cy, _ = xf
                        ch_rect = _read_ch_xfrm_emu(sub)
                        sub_tf = _compose_group_transform(parent_tf, (x, y, cx, cy), ch_rect)
                        _walk(sub, sub_tf)
                    elif sub_loc in ("sp", "pic", "graphicFrame", "cxnSp"):
                        xf = _read_xfrm_emu(sub)
                        if xf is None:
                            continue
                        x, y, cx, cy, rot_deg = xf
                        if cx <= 0 and cy <= 0:
                            continue
                        x0, y0, x1, y1 = _map_rect((x, y, x + cx, y + cy), parent_tf)
                        x0, y0, x1, y1 = _rotated_aabb(x0, y0, x1, y1, rot_deg)
                        min_x = min(min_x, x0)
                        min_y = min(min_y, y0)
                        max_x = max(max_x, x1)
                        max_y = max(max_y, y1)
                continue
            if local == "grpSp":
                xf = _read_xfrm_emu(child)
                if xf is None:
                    continue
                x, y, cx, cy, _ = xf
                ch_rect = _read_ch_xfrm_emu(child)
                sub_tf = _compose_group_transform(parent_tf, (x, y, cx, cy), ch_rect)
                _walk(child, sub_tf)
            elif local in ("sp", "pic", "graphicFrame", "cxnSp"):
                xf = _read_xfrm_emu(child)
                if xf is None:
                    continue
                x, y, cx, cy, rot_deg = xf
                if cx <= 0 and cy <= 0:
                    continue
                x0, y0, x1, y1 = _map_rect((x, y, x + cx, y + cy), parent_tf)
                x0, y0, x1, y1 = _rotated_aabb(x0, y0, x1, y1, rot_deg)
                if x0 < min_x:
                    min_x = x0
                if y0 < min_y:
                    min_y = y0
                if x1 > max_x:
                    max_x = x1
                if y1 > max_y:
                    max_y = y1

    for spath in slide_paths:
        root = ET.fromstring(zf.read(spath))
        sp_tree = root.find(f".//{{{_P_NS}}}cSld/{{{_P_NS}}}spTree")
        if sp_tree is not None:
            _walk(sp_tree, None)

    margin_tol = 6.0 * EMU_PER_PT  # ignore tiny 6pt overflow from stroke widths
    needs_expand = (
        min_x < -margin_tol
        or min_y < -margin_tol
        or max_x > sw + margin_tol
        or max_y > sh + margin_tol
    )
    if not needs_expand:
        return _SlideCanvasLayout(sw, sh, sw, sh, 0.0, 0.0, expanded=False)

    pad = 24.0 * EMU_PER_PT
    dx = (-min_x + pad) if min_x < 0 else 0.0
    dy = (-min_y + pad) if min_y < 0 else 0.0
    new_w = max_x + dx + (pad if max_x > sw else 0.0)
    new_h = max_y + dy + (pad if max_y > sh else 0.0)
    return _SlideCanvasLayout(sw, sh, new_w, new_h, dx, dy, expanded=True)


def _write_expanded_pptx(src: Path, dst: Path, layout: _SlideCanvasLayout) -> None:
    """Create a temporary PPTX with enlarged `p:sldSz` and shifted top-level shapes so LibreOffice clips nothing."""
    if not layout.expanded:
        dst.write_bytes(src.read_bytes())
        return

    ET.register_namespace("p", _P_NS)
    ET.register_namespace("a", _A_NS)
    ET.register_namespace("r", _R_NS)
    ET.register_namespace("c", _C_NS)
    ET.register_namespace("m", _M_NS)

    dx_i = int(round(layout.dx_emu))
    dy_i = int(round(layout.dy_emu))
    new_w_i = int(round(layout.new_w_emu))
    new_h_i = int(round(layout.new_h_emu))

    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "ppt/presentation.xml":
                root = ET.fromstring(data)
                sld_sz = root.find(f"{{{_P_NS}}}sldSz")
                if sld_sz is not None:
                    sld_sz.attrib["cx"] = str(new_w_i)
                    sld_sz.attrib["cy"] = str(new_h_i)
                    sld_sz.attrib.pop("type", None)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            elif re.match(r"^ppt/slides/slide\d+\.xml$", item.filename):
                root = ET.fromstring(data)
                sp_tree = root.find(f".//{{{_P_NS}}}cSld/{{{_P_NS}}}spTree")
                if sp_tree is not None:
                    def _shift_node(node: ET.Element) -> None:
                        loc = _tag_local(node.tag)
                        if loc == "AlternateContent":
                            for branch in node:
                                if _tag_local(branch.tag) in ("Choice", "Fallback"):
                                    for sub in branch:
                                        _shift_node(sub)
                            return
                        if loc not in ("sp", "pic", "graphicFrame", "cxnSp", "grpSp"):
                            return
                        for path in (
                            f"{{{_P_NS}}}spPr/{{{_A_NS}}}xfrm/{{{_A_NS}}}off",
                            f"{{{_P_NS}}}grpSpPr/{{{_A_NS}}}xfrm/{{{_A_NS}}}off",
                            f"{{{_P_NS}}}xfrm/{{{_A_NS}}}off",
                        ):
                            off = node.find(path)
                            if off is not None:
                                ox = int(float(off.attrib.get("x", "0")))
                                oy = int(float(off.attrib.get("y", "0")))
                                off.attrib["x"] = str(ox + dx_i)
                                off.attrib["y"] = str(oy + dy_i)
                                break

                    for child in sp_tree:
                        _shift_node(child)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, data)


@dataclass
class _RawItem:
    kind: str  # "shape" | "table" | "pic" | "chart" | "connector"
    shape_id: str
    bbox_pt: tuple[float, float, float, float]  # in expanded-PDF pt coordinates
    orig_bbox_pt: tuple[float, float, float, float]  # in original slide pt coordinates
    off_canvas: bool
    z_order: int
    rot_deg: float = 0.0
    text: str = ""
    is_heading: bool = False
    heading_level: int = 2
    list_items: list[dict[str, Any]] | None = None
    list_ordered: bool = False
    table_payload: dict[str, Any] | None = None
    image_zip_path: str = ""
    chart_zip_path: str = ""
    st_cxn_id: str = ""
    end_cxn_id: str = ""
    has_fill_or_border: bool = False
    formula_display_text: str = ""
    formula_is_display: bool = True


def _build_native_diagram_enrichment(members: list[_RawItem]) -> dict[str, Any] | None:
    """Build deterministic DiagramData enrichment directly from OOXML shapes & attached connectors."""
    shapes = [m for m in members if m.kind == "shape" and m.text and m.shape_id]
    connectors = [m for m in members if m.kind == "connector"]
    if len(shapes) < 2 or not connectors:
        return None
    shape_by_id = {m.shape_id: m for m in shapes}
    if not all(c.st_cxn_id in shape_by_id and c.end_cxn_id in shape_by_id for c in connectors):
        return None

    ordered_shapes = sorted(
        shapes,
        key=lambda m: (round(m.orig_bbox_pt[1] / 24.0), m.orig_bbox_pt[0], m.z_order),
    )
    sid_to_nid: dict[str, str] = {}
    nodes: list[DiagramNode] = []
    for idx, shp in enumerate(ordered_shapes, start=1):
        nid = f"N{idx}"
        sid_to_nid[shp.shape_id] = nid
        label = " ".join(shp.text.split())
        kind = "decision" if label.endswith("?") else "process"
        nodes.append(DiagramNode(id=nid, label=label, kind=kind, order=idx))

    edges: list[DiagramEdge] = []
    seen_pairs: set[tuple[str, str]] = set()
    for cxn in sorted(connectors, key=lambda c: c.z_order):
        src_nid = sid_to_nid[cxn.st_cxn_id]
        dst_nid = sid_to_nid[cxn.end_cxn_id]
        if (src_nid, dst_nid) in seen_pairs:
            continue
        seen_pairs.add((src_nid, dst_nid))
        edges.append(
            DiagramEdge(
                source=src_nid,
                target=dst_nid,
                direction="uni",
                order=len(edges) + 1,
            )
        )
    if not edges:
        return None

    xs = [v for m in ordered_shapes for v in (m.orig_bbox_pt[0], m.orig_bbox_pt[2])]
    ys = [v for m in ordered_shapes for v in (m.orig_bbox_pt[1], m.orig_bbox_pt[3])]
    layout_dir = "LR" if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else "TD"
    diagram = DiagramData(
        diagram_type="flowchart",
        layout_direction=layout_dir,
        nodes=nodes,
        edges=edges,
    )
    mermaid = json_to_mermaid(diagram)
    node_summary = " → ".join(n.label for n in nodes[:6])
    desc = f"Flowchart diagram with {len(nodes)} nodes and {len(edges)} directed connections ({node_summary})."
    return {
        "image_type": "diagram_json",
        "description": desc,
        "extracted_text": "",
        "table_html": "",
        "formula_latex": "",
        "tables": [],
        "formulas": [],
        "charts": [],
        "diagram_json": diagram.model_dump(),
        "diagram_xml": None,
        "diagram_mermaid": mermaid,
        "chart_mermaid": [],
    }


def _detect_connector_diagram_clusters(
    items: list[_RawItem],
) -> tuple[list[tuple[tuple[float, float, float, float], list[_RawItem]]], set[int]]:
    """Group connectors + connected/nearby diagram shapes into diagram figure clusters.

    Returns `(clusters, consumed_indices)` where each cluster is `(union_bbox_pt, member_items)`.
    Only clusters with >= 2 connectors and >= 2 shapes are promoted to a diagram figure; isolated
    decorative lines/connectors leave text shapes untouched as native text.
    """
    connectors = [(i, it) for i, it in enumerate(items) if it.kind == "connector"]
    if len(connectors) < 2:
        return [], set()

    id_to_idx: dict[str, int] = {
        it.shape_id: i for i, it in enumerate(items) if it.shape_id and it.kind == "shape"
    }

    # Build undirected adjacency among connectors & shapes
    adj: dict[int, set[int]] = {}

    def _link(a: int, b: int) -> None:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    def _near(a: tuple[float, float, float, float], b: tuple[float, float, float, float], tol: float = 14.0) -> bool:
        return not (a[2] + tol < b[0] or b[2] + tol < a[0] or a[3] + tol < b[1] or b[3] + tol < a[1])

    for ci, c_item in connectors:
        linked_any = False
        for target_id in (c_item.st_cxn_id, c_item.end_cxn_id):
            if target_id and target_id in id_to_idx:
                _link(ci, id_to_idx[target_id])
                linked_any = True
        if not linked_any:
            for si, s_item in enumerate(items):
                if s_item.kind == "shape" and _near(c_item.bbox_pt, s_item.bbox_pt):
                    _link(ci, si)

    # Also merge connectors that touch each other (polyline segments)
    for idx_a in range(len(connectors)):
        ci, ca = connectors[idx_a]
        for idx_b in range(idx_a + 1, len(connectors)):
            cj, cb = connectors[idx_b]
            if _near(ca.bbox_pt, cb.bbox_pt, tol=10.0):
                _link(ci, cj)

    visited: set[int] = set()
    clusters: list[tuple[tuple[float, float, float, float], list[_RawItem]]] = []
    consumed: set[int] = set()

    for ci, _ in connectors:
        if ci in visited:
            continue
        comp: list[int] = []
        stack = [ci]
        visited.add(ci)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj.get(u, ()):
                if v not in visited:
                    visited.add(v)
                    stack.append(v)

        comp_connectors = [i for i in comp if items[i].kind == "connector"]
        comp_shapes = [i for i in comp if items[i].kind == "shape"]
        if len(comp_connectors) >= 2 and len(comp_shapes) >= 2:
            # Also absorb small edge-label shapes sitting strictly inside the cluster union bbox
            ux0 = min(items[i].bbox_pt[0] for i in comp)
            uy0 = min(items[i].bbox_pt[1] for i in comp)
            ux1 = max(items[i].bbox_pt[2] for i in comp)
            uy1 = max(items[i].bbox_pt[3] for i in comp)
            for si, s_item in enumerate(items):
                if si in comp or s_item.kind != "shape":
                    continue
                sx0, sy0, sx1, sy1 = s_item.bbox_pt
                inside_union = sx0 >= ux0 - 6 and sy0 >= uy0 - 6 and sx1 <= ux1 + 6 and sy1 <= uy1 + 6
                near_connector_label = False
                if (
                    not inside_union
                    and not s_item.is_heading
                    and not s_item.list_items
                    and len(s_item.text) <= 40
                    and s_item.text.count("\n") <= 1
                    and (sy1 - sy0) <= 32.0
                    and sx1 >= ux0 - 6
                    and sx0 <= ux1 + 6
                ):
                    near_connector_label = any(
                        _near(s_item.bbox_pt, items[ci].bbox_pt, tol=16.0) for ci in comp_connectors
                    )
                if inside_union or near_connector_label:
                    comp.append(si)
                    ux0 = min(ux0, sx0)
                    uy0 = min(uy0, sy0)
                    ux1 = max(ux1, sx1)
                    uy1 = max(uy1, sy1)
            clusters.append(((ux0, uy0, ux1, uy1), [items[i] for i in comp]))
            consumed.update(comp)

    return clusters, consumed


def _crop_pdf_region(
    pdf_doc: Any,
    page_cache: dict[int, Image.Image],
    page_idx: int,
    bbox_pt: tuple[float, float, float, float],
    page_w_pt: float,
    page_h_pt: float,
    out_path: Path,
    *,
    pad_px: int = 8,
) -> bool:
    if pdf_doc is None or page_idx < 0 or page_idx >= len(pdf_doc):
        return False
    if page_idx not in page_cache:
        page_cache[page_idx] = pdf_doc[page_idx].render(scale=2.0).to_pil().convert("RGB")
    img = page_cache[page_idx]
    iw, ih = img.size
    sx = iw / max(1.0, page_w_pt)
    sy = ih / max(1.0, page_h_pt)
    x0, y0, x1, y1 = bbox_pt
    left = max(0, int(x0 * sx) - pad_px)
    top = max(0, int(y0 * sy) - pad_px)
    right = min(iw, int(x1 * sx) + pad_px)
    bottom = min(ih, int(y1 * sy) + pad_px)
    if right <= left + 4 or bottom <= top + 4:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.crop((left, top, right, bottom)).save(out_path, format="PNG")
    return True


def _extract_notes_text(zf: zipfile.ZipFile, slide_rels: dict[str, tuple[str, str]]) -> str:
    """Extract Speaker Notes text for a slide from its linked `notesSlideN.xml`."""
    notes_path = ""
    for rtype, target in slide_rels.values():
        if rtype.endswith("/notesSlide"):
            notes_path = target
            break
    if not notes_path or notes_path not in zf.namelist():
        return ""
    root = ET.fromstring(zf.read(notes_path))
    lines: list[str] = []
    for sp in root.findall(f".//{{{_P_NS}}}sp"):
        ph = sp.find(f".//{{{_P_NS}}}nvSpPr/{{{_P_NS}}}nvPr/{{{_P_NS}}}ph")
        ph_type = ph.attrib.get("type", "") if ph is not None else ""
        if ph_type in ("sldNum", "sldImg", "hdr", "ftr", "dt"):
            continue
        tx_body = sp.find(f"{{{_P_NS}}}txBody")
        if tx_body is None:
            continue
        for p in tx_body.findall(f"{{{_A_NS}}}p"):
            txt, _, _, _, _ = _extract_paragraph_text(p, html_strike=False)
            if txt:
                lines.append(txt)
    return "\n".join(lines).strip()


_PAGE_NUM_TOKEN_RE = re.compile(r"\b(?:[Pp]\d+|\d+\s*/\s*\d+|\d+)\b")


def _normalize_running_template(text: str) -> str:
    """Normalize slide/page numbers out of a short banner line to detect repeating running headers/footers."""
    s = unicodedata.normalize("NFKC", text or "").strip()
    s = _PAGE_NUM_TOKEN_RE.sub("{N}", s)
    return re.sub(r"\s+", " ", s).lower()


def _mark_running_headers_footers(
    blocks: list[dict[str, Any]],
    pages: list[dict[str, Any]],
    *,
    dx_pt: float,
    dy_pt: float,
    orig_w_pt: float,
    orig_h_pt: float,
) -> None:
    """Reclassify repeating top/bottom slide banners across >=50% of slides as `header`/`footer`."""
    num_slides = len(pages)
    if num_slides < 3 or orig_h_pt <= 0:
        return

    top_limit = orig_h_pt * 0.14
    bottom_limit = orig_h_pt * 0.86
    min_slides = max(3, (num_slides + 1) // 2)

    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for blk in blocks:
        if blk.get("type") != "paragraph":
            continue
        prov = blk.get("provenance") or {}
        if prov.get("source_label") != "pptx_shape":
            continue
        bbox = prov.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        txt = (blk.get("text") or "").strip()
        if not txt or "\n" in txt or len(txt) > 100:
            continue
        orig_y0 = float(bbox[1]) - dy_pt
        orig_y1 = float(bbox[3]) - dy_pt
        orig_x0 = float(bbox[0]) - dx_pt
        if orig_x0 < -6.0 or orig_x0 > orig_w_pt + 6.0:
            continue

        band: str | None = None
        if 0.0 <= orig_y0 <= top_limit and (orig_y1 - orig_y0) <= orig_h_pt * 0.08:
            band = "header"
        elif orig_y1 >= bottom_limit and orig_y0 <= orig_h_pt + 6.0 and (orig_y1 - orig_y0) <= orig_h_pt * 0.08:
            band = "footer"
        if band is None:
            continue

        tmpl = _normalize_running_template(txt)
        if not tmpl or tmpl == "{n}":
            continue
        y_bucket = round(orig_y0 / 16.0)
        groups.setdefault((band, tmpl, y_bucket), []).append(blk)

    for (band, _, _), members in groups.items():
        distinct_slides = {int((b.get("provenance") or {}).get("page_no") or 0) for b in members}
        if len(distinct_slides) >= min_slides:
            for b in members:
                b["type"] = band
                b["include_in_markdown"] = False
                prov = b.get("provenance")
                if isinstance(prov, dict):
                    prov["source_label"] = f"pptx_{band}"


def _split_axis(
    nodes: list[tuple[tuple[float, float, float, float], int, list[Any]]],
    axis: int,
    min_gap: float = 6.0,
) -> list[list[tuple[tuple[float, float, float, float], int, list[Any]]]]:
    """Partition `nodes` along `axis` (0=X columns, 1=Y bands) wherever gap >= `min_gap`."""
    if len(nodes) <= 1:
        return [nodes]
    lo_idx = axis
    hi_idx = axis + 2
    ordered = sorted(nodes, key=lambda n: (n[0][lo_idx], n[0][hi_idx], n[1]))
    groups: list[list[tuple[tuple[float, float, float, float], int, list[Any]]]] = [[ordered[0]]]
    cur_max = ordered[0][0][hi_idx]
    for node in ordered[1:]:
        if node[0][lo_idx] - cur_max >= min_gap:
            groups.append([node])
            cur_max = node[0][hi_idx]
        else:
            groups[-1].append(node)
            if node[0][hi_idx] > cur_max:
                cur_max = node[0][hi_idx]
    return groups


def _xy_cut_clusters(
    nodes: list[tuple[tuple[float, float, float, float], int, list[Any]]],
) -> list[tuple[tuple[float, float, float, float], int, list[Any]]]:
    """Order spatial clusters via recursive XY-Cut (peels full-width bands, then reads multi-column regions column-by-column)."""
    if len(nodes) <= 1:
        return nodes

    # 1. If a clean vertical gutter separates >=2 columns (with >=2 items in at least one column), read column-by-column
    x_cols = _split_axis(nodes, axis=0, min_gap=6.0)
    if len(x_cols) >= 2 and any(len(col) >= 2 for col in x_cols):
        out: list[tuple[tuple[float, float, float, float], int, list[Any]]] = []
        for col in x_cols:
            out.extend(_xy_cut_clusters(col))
        return out

    # 2. Otherwise peel horizontal bands separated by vertical whitespace
    y_bands = _split_axis(nodes, axis=1, min_gap=6.0)
    if len(y_bands) >= 2:
        out = []
        for band in y_bands:
            out.extend(_xy_cut_clusters(band))
        return out

    # 3. Single-row horizontal split (e.g. side-by-side labels with 1 item per column)
    if len(x_cols) >= 2:
        out = []
        for col in x_cols:
            out.extend(_xy_cut_clusters(col))
        return out

    # 4. Fallback for staggered/overlapping boxes without clean cuts:
    # use quantized vertical center (resistant to tall vertical shapes/sidebars) then left-to-right x0
    return sorted(nodes, key=lambda n: (round(0.5 * (n[0][1] + n[0][3]) / 48.0), n[0][0], n[1]))


def parse_pptx_native(
    input_path: str | Path,
    *,
    output_dir: str | Path,
    red_flags: tuple[str, ...] = (),
    source_dir: Path | None = None,
    soffice_path: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Parse a `.pptx` natively from OOXML into Unified Document JSON v1.0.0 + expanded preview PDF."""
    src = Path(input_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src, "r") as zf:
        slide_paths, (orig_w_emu, orig_h_emu) = _ordered_slide_paths(zf)
        authors_map = load_pptx_authors(zf)
        layout = _compute_canvas_layout(zf, slide_paths, orig_w_emu, orig_h_emu)

        # Render expanded-canvas PDF for UI preview + chart/diagram cropping
        preview_pdf_path = out_dir / f"{src.stem}.pdf"
        with tempfile.TemporaryDirectory(prefix="pptx_expand_") as tmp_dir:
            expanded_pptx = Path(tmp_dir) / src.name
            _write_expanded_pptx(src, expanded_pptx, layout)
            convert_with_libreoffice(
                expanded_pptx,
                preview_pdf_path,
                "pdf",
                soffice_path=soffice_path,
                timeout=timeout,
            )

        pdf_doc = pdfium.PdfDocument(str(preview_pdf_path)) if preview_pdf_path.exists() else None
        page_cache: dict[int, Image.Image] = {}

        dx_pt = _emu_to_pt(layout.dx_emu)
        dy_pt = _emu_to_pt(layout.dy_emu)
        orig_w_pt = _emu_to_pt(layout.orig_w_emu)
        orig_h_pt = _emu_to_pt(layout.orig_h_emu)
        page_w_pt = _emu_to_pt(layout.new_w_emu)
        page_h_pt = _emu_to_pt(layout.new_h_emu)

        pages: list[dict[str, Any]] = []
        blocks: list[dict[str, Any]] = []
        order = 0
        fig_seq = 0

        try:
            for s_idx, spath in enumerate(slide_paths, start=1):
                pages.append({
                    "page_no": s_idx,
                    "width": round(page_w_pt, 2),
                    "height": round(page_h_pt, 2),
                    "unit": "pt",
                })
                slide_rels = _resolve_rels(zf, spath)
                root = ET.fromstring(zf.read(spath))
                sp_tree = root.find(f".//{{{_P_NS}}}cSld/{{{_P_NS}}}spTree")

                raw_items: list[_RawItem] = []
                fallback_bodies: dict[ET.Element, ET.Element] = {}
                z_counter = 0

                def _collect(container: ET.Element, parent_tf: tuple[float, float, float, float] | None) -> None:
                    nonlocal z_counter
                    for child in container:
                        local = _tag_local(child.tag)
                        if local == "AlternateContent":
                            sub_items = _unwrap_alternate_content(child)
                            shape_id_path = f"{{{_P_NS}}}nvSpPr/{{{_P_NS}}}cNvPr"
                            body_tag = f"{{{_P_NS}}}txBody"
                            fallback = next((branch for branch in child if _tag_local(branch.tag) == "Fallback"), ())
                            copies = {}
                            for copy_shape in fallback:
                                copy_id = copy_shape.find(shape_id_path)
                                copy_body = copy_shape.find(body_tag)
                                if copy_id is not None and copy_body is not None:
                                    copies[copy_id.get("id")] = copy_body
                            for sub in sub_items:
                                sub_id = sub.find(shape_id_path)
                                if sub_id is not None and sub_id.get("id") in copies:
                                    fallback_bodies[sub] = copies[sub_id.get("id")]
                            if sub_items:
                                wrapper = ET.Element("wrapper")
                                for sub in sub_items:
                                    wrapper.append(sub)
                                _collect(wrapper, parent_tf)
                            continue
                        if local == "grpSp":
                            xf = _read_xfrm_emu(child)
                            if xf is None:
                                continue
                            x, y, cx, cy, _ = xf
                            ch_rect = _read_ch_xfrm_emu(child)
                            sub_tf = _compose_group_transform(parent_tf, (x, y, cx, cy), ch_rect)
                            _collect(child, sub_tf)
                            continue

                        if local not in ("sp", "pic", "graphicFrame", "cxnSp"):
                            continue
                        xf = _read_xfrm_emu(child)
                        if xf is None:
                            continue
                        x, y, cx, cy, rot_deg = xf
                        ox0, oy0, ox1, oy1 = _map_rect((x, y, x + cx, y + cy), parent_tf)
                        ox0, oy0, ox1, oy1 = _rotated_aabb(ox0, oy0, ox1, oy1, rot_deg)
                        ox0_pt, oy0_pt, ox1_pt, oy1_pt = (
                            _emu_to_pt(ox0),
                            _emu_to_pt(oy0),
                            _emu_to_pt(ox1),
                            _emu_to_pt(oy1),
                        )
                        bbox_pt = (
                            round(ox0_pt + dx_pt, 2),
                            round(oy0_pt + dy_pt, 2),
                            round(ox1_pt + dx_pt, 2),
                            round(oy1_pt + dy_pt, 2),
                        )
                        orig_bbox = (ox0_pt, oy0_pt, ox1_pt, oy1_pt)
                        is_off = (
                            ox0_pt < -6.0
                            or oy0_pt < -6.0
                            or ox1_pt > orig_w_pt + 6.0
                            or oy1_pt > orig_h_pt + 6.0
                        )
                        z_counter += 1

                        if local == "cxnSp":
                            nv = child.find(f"{{{_P_NS}}}nvCxnSpPr/{{{_P_NS}}}cNvPr")
                            sid = nv.attrib.get("id", "") if nv is not None else ""
                            st_cxn = child.find(f"{{{_P_NS}}}nvCxnSpPr/{{{_P_NS}}}cNvCxnSpPr/{{{_A_NS}}}stCxn")
                            end_cxn = child.find(f"{{{_P_NS}}}nvCxnSpPr/{{{_P_NS}}}cNvCxnSpPr/{{{_A_NS}}}endCxn")
                            raw_items.append(
                                _RawItem(
                                    kind="connector",
                                    shape_id=sid,
                                    bbox_pt=bbox_pt,
                                    orig_bbox_pt=orig_bbox,
                                    off_canvas=is_off,
                                    z_order=z_counter,
                                    rot_deg=rot_deg,
                                    st_cxn_id=st_cxn.attrib.get("id", "") if st_cxn is not None else "",
                                    end_cxn_id=end_cxn.attrib.get("id", "") if end_cxn is not None else "",
                                )
                            )
                            continue

                        if local == "pic":
                            nv = child.find(f"{{{_P_NS}}}nvPicPr/{{{_P_NS}}}cNvPr")
                            sid = nv.attrib.get("id", "") if nv is not None else ""
                            blip = child.find(f".//{{{_A_NS}}}blip")
                            rid = blip.attrib.get(f"{{{_R_NS}}}embed", "") if blip is not None else ""
                            img_zip = slide_rels[rid][1] if rid in slide_rels else ""
                            raw_items.append(
                                _RawItem(
                                    kind="pic",
                                    shape_id=sid,
                                    bbox_pt=bbox_pt,
                                    orig_bbox_pt=orig_bbox,
                                    off_canvas=is_off,
                                    z_order=z_counter,
                                    image_zip_path=img_zip,
                                )
                            )
                            continue

                        if local == "graphicFrame":
                            nv = child.find(f"{{{_P_NS}}}nvGraphicFramePr/{{{_P_NS}}}cNvPr")
                            sid = nv.attrib.get("id", "") if nv is not None else ""
                            tbl = child.find(f".//{{{_A_NS}}}tbl")
                            if tbl is not None:
                                raw_items.append(
                                    _RawItem(
                                        kind="table",
                                        shape_id=sid,
                                        bbox_pt=bbox_pt,
                                        orig_bbox_pt=orig_bbox,
                                        off_canvas=is_off,
                                        z_order=z_counter,
                                        table_payload=_extract_table_payload(tbl),
                                    )
                                )
                                continue
                            chart = child.find(f".//{{{_C_NS}}}chart")
                            if chart is not None:
                                rid = chart.attrib.get(f"{{{_R_NS}}}id", "")
                                ch_zip = slide_rels[rid][1] if rid in slide_rels else ""
                                raw_items.append(
                                    _RawItem(
                                        kind="chart",
                                        shape_id=sid,
                                        bbox_pt=bbox_pt,
                                        orig_bbox_pt=orig_bbox,
                                        off_canvas=is_off,
                                        z_order=z_counter,
                                        chart_zip_path=ch_zip,
                                    )
                                )
                            continue

                        # Regular shape `<p:sp>`
                        nv = child.find(f"{{{_P_NS}}}nvSpPr/{{{_P_NS}}}cNvPr")
                        sid = nv.attrib.get("id", "") if nv is not None else ""
                        ph = child.find(f"{{{_P_NS}}}nvSpPr/{{{_P_NS}}}nvPr/{{{_P_NS}}}ph")
                        ph_type = ph.attrib.get("type", "") if ph is not None else ""
                        if ph_type in ("sldNum", "dt", "ftr"):
                            continue
                        tx_body = child.find(f"{{{_P_NS}}}txBody")
                        if tx_body is None:
                            continue

                        standalone_latex = _extract_standalone_math_latex(tx_body)
                        mixed_math = [] if standalone_latex else [
                            _extract_math_text(node, latex=True)
                            for node in tx_body.iter(f"{{{_M_NS}}}oMath")
                        ]
                        formula_latex = standalone_latex or "\n".join(part for part in mixed_math if part)
                        if formula_latex:
                            source_text = ""
                            if not standalone_latex or child in fallback_bodies:
                                source_text = "\n".join(
                                    _extract_paragraph_text(p)[0]
                                    for p in fallback_bodies.get(child, tx_body).findall(f"{{{_A_NS}}}p")
                                ).strip()
                            raw_items.append(
                                _RawItem(
                                    kind="formula",
                                    shape_id=sid,
                                    bbox_pt=bbox_pt,
                                    orig_bbox_pt=orig_bbox,
                                    off_canvas=is_off,
                                    z_order=z_counter,
                                    rot_deg=rot_deg,
                                    text=formula_latex,
                                    formula_display_text=source_text,
                                    formula_is_display=bool(standalone_latex),
                                )
                            )
                            continue

                        p_texts: list[str] = []
                        list_items: list[dict[str, Any]] = []
                        any_bullet = False
                        any_ordered = False
                        max_font: float | None = None
                        for p in tx_body.findall(f"{{{_A_NS}}}p"):
                            txt, lvl, is_b, is_o, fpt = _extract_paragraph_text(p, html_strike=False)
                            if not txt:
                                continue
                            p_texts.append(txt)
                            if is_b:
                                any_bullet = True
                                if is_o:
                                    any_ordered = True
                            list_items.append({"text": txt, "level": lvl})
                            if fpt is not None and (max_font is None or fpt > max_font):
                                max_font = fpt

                        full_txt = "\n".join(p_texts).strip()
                        if not full_txt:
                            continue

                        is_heading = False
                        heading_lvl = 2
                        if ph_type in ("title", "ctrTitle"):
                            is_heading = True
                            heading_lvl = 1
                        elif ph_type == "subTitle":
                            is_heading = True
                            heading_lvl = 2
                        elif (
                            not any_bullet
                            and not is_off
                            and abs(rot_deg) < 1.0
                            and len(p_texts) == 1
                            and len(full_txt) <= 100
                            and max_font is not None
                            and max_font >= 22.0
                            and oy0_pt < orig_h_pt * 0.25
                        ):
                            is_heading = True
                            heading_lvl = 1

                        raw_items.append(
                            _RawItem(
                                kind="shape",
                                shape_id=sid,
                                bbox_pt=bbox_pt,
                                orig_bbox_pt=orig_bbox,
                                off_canvas=is_off,
                                z_order=z_counter,
                                rot_deg=rot_deg,
                                text=full_txt,
                                is_heading=is_heading,
                                heading_level=heading_lvl,
                                list_items=list_items if any_bullet else None,
                                list_ordered=any_ordered,
                            )
                        )

                if sp_tree is not None:
                    _collect(sp_tree, None)

                # Detect connector diagram clusters so flowcharts become enriched `figure` blocks
                diag_clusters, consumed_idxs = _detect_connector_diagram_clusters(raw_items)

                # Build slide renderable entries and keep overlapping text/shapes grouped contiguously
                flat_entries: list[tuple[int, tuple[float, float, float, float], int, str, Any]] = []
                for idx, it in enumerate(raw_items):
                    if idx in consumed_idxs or it.kind == "connector":
                        continue
                    flat_entries.append((1 if it.off_canvas else 0, it.orig_bbox_pt, it.z_order, it.kind, it))

                for union_bbox, members in diag_clusters:
                    any_off = any(m.off_canvas for m in members)
                    min_z = min(m.z_order for m in members)
                    orig_ub = (
                        union_bbox[0] - dx_pt,
                        union_bbox[1] - dy_pt,
                        union_bbox[2] - dx_pt,
                        union_bbox[3] - dy_pt,
                    )
                    flat_entries.append((
                        1 if any_off else 0,
                        orig_ub,
                        min_z,
                        "diagram_cluster",
                        (union_bbox, members, any_off),
                    ))

                # Group spatially overlapping entries (same off_canvas flag) so overlapping text layers stay contiguous
                n_ent = len(flat_entries)
                ent_adj: dict[int, set[int]] = {i: set() for i in range(n_ent)}
                for i in range(n_ent):
                    off_i, bi, _, ki, _ = flat_entries[i]
                    if ki != "shape":
                        continue
                    for j in range(i + 1, n_ent):
                        off_j, bj, _, kj, _ = flat_entries[j]
                        if off_i != off_j or kj != "shape":
                            continue
                        # Meaningful spatial overlap (>= 15% of smaller box area) -> same visual text-layer cluster
                        ix = min(bi[2], bj[2]) - max(bi[0], bj[0])
                        iy = min(bi[3], bj[3]) - max(bi[1], bj[1])
                        if ix > 0.0 and iy > 0.0:
                            area_i = max(1.0, (bi[2] - bi[0]) * (bi[3] - bi[1]))
                            area_j = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
                            if (ix * iy) / min(area_i, area_j) >= 0.15:
                                ent_adj[i].add(j)
                                ent_adj[j].add(i)

                visited_e: set[int] = set()
                in_canvas_clusters: list[tuple[tuple[float, float, float, float], int, list[Any]]] = []
                off_canvas_clusters: list[tuple[tuple[float, float, float, float], int, list[Any]]] = []
                for i in range(n_ent):
                    if i in visited_e:
                        continue
                    comp_idxs: list[int] = []
                    stack = [i]
                    visited_e.add(i)
                    while stack:
                        u = stack.pop()
                        comp_idxs.append(u)
                        for v in ent_adj[u]:
                            if v not in visited_e:
                                visited_e.add(v)
                                stack.append(v)
                    comp_items = [flat_entries[k] for k in comp_idxs]
                    # Inside an overlapping cluster: sort by rotation-invariant center_y then z-order
                    comp_items.sort(key=lambda e: (round(0.5 * (e[1][1] + e[1][3]) / 8.0), e[2]))
                    off_flag = comp_items[0][0]
                    cbbox = (
                        min(e[1][0] for e in comp_items),
                        min(e[1][1] for e in comp_items),
                        max(e[1][2] for e in comp_items),
                        max(e[1][3] for e in comp_items),
                    )
                    cz = min(e[2] for e in comp_items)
                    if off_flag:
                        off_canvas_clusters.append((cbbox, cz, comp_items))
                    else:
                        in_canvas_clusters.append((cbbox, cz, comp_items))

                ordered_clusters = _xy_cut_clusters(in_canvas_clusters) + _xy_cut_clusters(off_canvas_clusters)
                slide_entries: list[tuple[int, float, float, int, str, Any]] = []
                for _, _, comp_items in ordered_clusters:
                    for off_flag, b_orig, z_ord, ekind, eobj in comp_items:
                        slide_entries.append((off_flag, b_orig[1], b_orig[0], z_ord, ekind, eobj))

                slide_title = f"Slide {s_idx}"
                for _, _, _, _, ekind, eobj in slide_entries:
                    if ekind == "shape" and eobj.is_heading and not eobj.off_canvas:
                        slide_title = eobj.text
                        break
                heading_path = [slide_title]

                for _, _, _, _, ekind, eobj in slide_entries:
                    if ekind == "shape":
                        it: _RawItem = eobj
                        order += 1
                        src_label = "pptx_shape_off_canvas" if it.off_canvas else "pptx_shape"
                        if it.is_heading:
                            btype = "heading"
                            btext = it.text
                            bpayload: dict[str, Any] = {"level": it.heading_level}
                            if it.heading_level == 1:
                                heading_path = [it.text]
                        elif it.list_items:
                            btype = "list"
                            btext = ""
                            bpayload = {"ordered": it.list_ordered, "items": it.list_items}
                        else:
                            btype = "paragraph"
                            btext = it.text
                            bpayload = {}
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": btype,
                            "heading_path": list(heading_path),
                            "text": btext,
                            "payload": bpayload,
                            "enrichment": None,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": list(it.bbox_pt),
                                "source_backend": "xml_pptx",
                                "source_label": src_label,
                                "source_id": f"s{s_idx}_sp_{it.shape_id or it.z_order}",
                            },
                            "include_in_markdown": True,
                        })
                    elif ekind == "formula":
                        it = eobj
                        order += 1
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": "formula",
                            "heading_path": list(heading_path),
                            "text": it.formula_display_text,
                            "payload": {"latex": it.text, "display": it.formula_is_display},
                            "enrichment": None,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": list(it.bbox_pt),
                                "source_backend": "xml_pptx",
                                "source_label": "pptx_formula_off_canvas" if it.off_canvas else "pptx_formula",
                                "source_id": f"s{s_idx}_sp_{it.shape_id or it.z_order}",
                            },
                            "include_in_markdown": True,
                        })
                    elif ekind == "table":
                        it = eobj
                        if not it.table_payload or not (it.table_payload.get("html") or it.table_payload.get("markdown")):
                            continue
                        order += 1
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": "table",
                            "heading_path": list(heading_path),
                            "text": "",
                            "payload": it.table_payload,
                            "enrichment": None,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": list(it.bbox_pt),
                                "source_backend": "xml_pptx",
                                "source_label": "pptx_table_off_canvas" if it.off_canvas else "pptx_table",
                                "source_id": f"s{s_idx}_tbl_{it.shape_id or it.z_order}",
                            },
                            "include_in_markdown": True,
                        })
                    elif ekind == "pic":
                        it = eobj
                        fig_seq += 1
                        img_rel = f"imgs/p{s_idx:02d}_fig_{fig_seq:04d}.png"
                        img_abs = out_dir / img_rel
                        saved = False
                        if it.image_zip_path and it.image_zip_path in zf.namelist():
                            try:
                                raw_bytes = zf.read(it.image_zip_path)
                                with Image.open(io.BytesIO(raw_bytes)) as im:
                                    im.convert("RGB").save(img_abs, format="PNG")
                                saved = True
                            except Exception:
                                saved = False
                        if not saved:
                            saved = _crop_pdf_region(
                                pdf_doc, page_cache, s_idx - 1, it.bbox_pt, page_w_pt, page_h_pt, img_abs
                            )
                        if not saved:
                            continue
                        order += 1
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": "figure",
                            "heading_path": list(heading_path),
                            "text": "",
                            "payload": {"caption": "", "image_path": img_rel, "ocr_text": ""},
                            "enrichment": None,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": list(it.bbox_pt),
                                "source_backend": "xml_pptx",
                                "source_label": "pptx_pic_off_canvas" if it.off_canvas else "pptx_pic",
                                "source_id": f"s{s_idx}_pic_{it.shape_id or it.z_order}",
                            },
                            "include_in_markdown": True,
                        })
                    elif ekind == "chart":
                        it = eobj
                        fig_seq += 1
                        img_rel = f"imgs/p{s_idx:02d}_chart_{fig_seq:04d}.png"
                        img_abs = out_dir / img_rel
                        cropped = _crop_pdf_region(
                            pdf_doc, page_cache, s_idx - 1, it.bbox_pt, page_w_pt, page_h_pt, img_abs
                        )
                        native_chart = (
                            _read_chart(zf, it.chart_zip_path)
                            if it.chart_zip_path and it.chart_zip_path in zf.namelist()
                            else None
                        )
                        if not cropped and native_chart is None:
                            continue
                        grounding = _extract_chart_grounding_text(zf, it.chart_zip_path)
                        payload: dict[str, Any] = {
                            "caption": native_chart.title if native_chart is not None else "",
                            "image_path": img_rel if cropped else "",
                            "ocr_text": grounding,
                        }
                        if it.chart_zip_path:
                            payload["chart_part"] = it.chart_zip_path
                        enrichment = (
                            {
                                "image_type": "chart",
                                "charts": [native_chart.model_dump()],
                                "chart_mermaid": [json_to_mermaid(native_chart)],
                            }
                            if native_chart is not None
                            else None
                        )
                        order += 1
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": "figure",
                            "heading_path": list(heading_path),
                            "text": "",
                            "payload": payload,
                            "enrichment": enrichment,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": list(it.bbox_pt),
                                "source_backend": "xml_pptx",
                                "source_label": "pptx_chart_off_canvas" if it.off_canvas else "pptx_chart",
                                "source_id": f"s{s_idx}_chart_{it.shape_id or it.z_order}",
                            },
                            "include_in_markdown": True,
                        })
                    elif ekind == "diagram_cluster":
                        union_bbox, members, any_off = eobj
                        fig_seq += 1
                        img_rel = f"imgs/p{s_idx:02d}_diag_{fig_seq:04d}.png"
                        img_abs = out_dir / img_rel
                        if not _crop_pdf_region(
                            pdf_doc, page_cache, s_idx - 1, union_bbox, page_w_pt, page_h_pt, img_abs
                        ):
                            continue
                        grounding = " | ".join(m.text for m in members if m.kind == "shape" and m.text)
                        native_enrichment = _build_native_diagram_enrichment(members)
                        order += 1
                        blocks.append({
                            "id": f"b_{order:04d}",
                            "order": order,
                            "type": "figure",
                            "heading_path": list(heading_path),
                            "text": "",
                            "payload": {"caption": "", "image_path": img_rel, "ocr_text": grounding},
                            "enrichment": native_enrichment,
                            "provenance": {
                                "page_no": s_idx,
                                "page_end": None,
                                "bbox": [round(v, 2) for v in union_bbox],
                                "source_backend": "xml_pptx",
                                "source_label": "pptx_diagram_off_canvas" if any_off else "pptx_diagram",
                                "source_id": f"s{s_idx}_diag_{fig_seq}",
                            },
                            "include_in_markdown": True,
                        })

                # Speaker notes for this slide (never lost!)
                notes_txt = _extract_notes_text(zf, slide_rels)
                if notes_txt:
                    order += 1
                    blocks.append({
                        "id": f"b_{order:04d}",
                        "order": order,
                        "type": "footnote",
                        "heading_path": list(heading_path),
                        "text": f"Notes: {notes_txt}",
                        "payload": {"marker": "Notes:", "detection_source": "native"},
                        "enrichment": None,
                        "provenance": {
                            "page_no": s_idx,
                            "page_end": None,
                            "bbox": None,
                            "source_backend": "xml_pptx",
                            "source_label": "pptx_notes",
                            "source_id": f"s{s_idx}_notes",
                        },
                        "include_in_markdown": True,
                    })

                asset_root = source_dir or src.parent
                for ext_idx, (rid, target) in enumerate(extract_external_image_links(zf, f"ppt/slides/slide{s_idx}.xml"), start=1):
                    order += 1
                    resolved_img = resolve_external_image_asset(asset_root, target, out_dir, f"s{s_idx}_ext", ext_idx)
                    blocks.append({
                        "id": f"b_{order:04d}",
                        "order": order,
                        "type": "figure",
                        "heading_path": list(heading_path),
                        "text": "",
                        "payload": {"caption": "", "image_path": resolved_img, "external_src": target, "ocr_text": ""},
                        "enrichment": None,
                        "provenance": {
                            "page_no": s_idx,
                            "page_end": None,
                            "bbox": None,
                            "source_backend": "xml_pptx",
                            "source_label": "pptx_external_image",
                            "source_id": f"s{s_idx}_{rid}",
                        },
                        "include_in_markdown": True,
                    })

                # Slide comments (Modern p188 + Classic p:cmLst, with threaded replies)
                slide_comments = extract_pptx_slide_comments(zf, slide_rels, authors_map)
                if slide_comments:
                    shape_text_by_id = {
                        it.shape_id: it.text.splitlines()[0].strip()
                        for it in raw_items
                        if it.shape_id and it.text
                    }
                    for cm_idx, cm_thread in enumerate(slide_comments, start=1):
                        if not cm_thread.anchor_text and cm_thread.shape_id in shape_text_by_id:
                            cm_thread.anchor_text = shape_text_by_id[cm_thread.shape_id]
                        order += 1
                        cblk = _build_comment_block(
                            cm_thread,
                            page_no=s_idx,
                            heading_path=list(heading_path),
                            source_backend="xml_pptx",
                            source_label="pptx_comment",
                            source_id=f"s{s_idx}_cm_{cm_idx}",
                        )
                        cblk["id"] = f"b_{order:04d}"
                        cblk["order"] = order
                        blocks.append(cblk)
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

    _mark_running_headers_footers(blocks, pages, dx_pt=dx_pt, dy_pt=dy_pt, orig_w_pt=orig_w_pt, orig_h_pt=orig_h_pt)

    return {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": src.stem,
            "source_file": src.name,
            "source_format": "pptx",
            "parser_backend": "xml_pptx",
            "sheet_name": None,
            "num_pages": len(pages),
            "languages": [],
            "red_flags": list(red_flags),
        },
        "pages": pages,
        "blocks": blocks,
    }
