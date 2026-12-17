"""Strikethrough marker injection for Office XML files before Docling parsing.

Docling drops native strikethrough formatting (`<w:strike/>`, `<w:dstrike/>`, `<w:del>`,
Excel `font.strike`, PowerPoint `sngStrike`/`dblStrike`). This module injects temporary
`⟦DEL⟧...⟦/DEL⟧` markers on a temporary copy of `.docx` / `.xlsx` / `.pptx` files so
Docling preserves exact strikethrough spans across paragraphs, headings, lists, and tables.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEL_START = "⟦DEL⟧"
DEL_END = "⟦/DEL⟧"

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_SS_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

_FALSE_VALS = {"0", "false", "off", "none"}


def _is_enabled_strike_tag(elem: ET.Element | None, val_attr: str = "val") -> bool:
    if elem is None:
        return False
    val = elem.attrib.get(val_attr)
    if val is None:
        # Also check namespaced `w:val`
        for k, v in elem.attrib.items():
            if k.endswith("}val") or k == "val":
                val = v
                break
    return (val or "1").strip().lower() not in _FALSE_VALS


def _wrap_contiguous_struck_texts(items: list[tuple[ET.Element, bool]]) -> bool:
    """Wrap contiguous struck text elements with `DEL_START` / `DEL_END`. Returns True if modified."""
    modified = False
    i = 0
    n = len(items)
    while i < n:
        t_el, struck = items[i]
        if not struck or not (t_el.text or ""):
            i += 1
            continue
        j = i
        last_non_empty = i
        while j < n and items[j][1]:
            if items[j][0].text:
                last_non_empty = j
            j += 1
        first_el = items[i][0]
        last_el = items[last_non_empty][0]
        first_el.text = f"{DEL_START}{first_el.text or ''}"
        last_el.text = f"{last_el.text or ''}{DEL_END}"
        modified = True
        i = j
    return modified


def _has_strike_in_zip(src: Path) -> bool:
    suffix = src.suffix.lower()
    if suffix not in (".docx", ".xlsx", ".pptx"):
        return False
    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = zf.namelist()
            if suffix == ".docx":
                targets = [
                    n for n in names
                    if n == "word/document.xml"
                    or n.startswith("word/header")
                    or n.startswith("word/footer")
                    or n == "word/footnotes.xml"
                ]
                return any(
                    (b"strike" in data or b":del" in data or b"tl2br" in data or b"tr2bl" in data)
                    for data in (zf.read(t) for t in targets)
                )
            if suffix == ".xlsx":
                targets = [n for n in ("xl/styles.xml", "xl/sharedStrings.xml") if n in names]
                return any((b"strike" in data or b"diagonal" in data) for data in (zf.read(t) for t in targets))
            if suffix == ".pptx":
                targets = [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
                return any(
                    (b"Strike" in data or b"lnTlToBr" in data or b"lnBlToTr" in data)
                    for data in (zf.read(t) for t in targets)
                )
    except zipfile.BadZipFile:
        return False
    return False


def _is_docx_run_struck(run_el: ET.Element) -> bool:
    rpr = run_el.find(f"{{{_W_NS}}}rPr")
    if rpr is None:
        return False
    return _is_enabled_strike_tag(rpr.find(f"{{{_W_NS}}}strike")) or _is_enabled_strike_tag(
        rpr.find(f"{{{_W_NS}}}dstrike")
    )


def _is_docx_border_active(border_el: ET.Element | None) -> bool:
    if border_el is None:
        return False
    val = border_el.attrib.get(f"{{{_W_NS}}}val") or border_el.attrib.get("val") or ""
    return val.strip().lower() not in ("nil", "none")


def _is_docx_cell_x_crossed(tc_el: ET.Element) -> bool:
    """Return True if a DOCX table cell has both diagonal borders (`tl2br` and `tr2bl`)."""
    tcpr = tc_el.find(f"{{{_W_NS}}}tcPr")
    if tcpr is None:
        return False
    borders = tcpr.find(f"{{{_W_NS}}}tcBorders")
    if borders is None:
        return False
    return _is_docx_border_active(borders.find(f"{{{_W_NS}}}tl2br")) and _is_docx_border_active(
        borders.find(f"{{{_W_NS}}}tr2bl")
    )


def _patch_docx_xml(xml_bytes: bytes) -> tuple[bytes, bool]:
    ET.register_namespace("w", _W_NS)
    root = ET.fromstring(xml_bytes)
    changed = False

    w_tc = f"{{{_W_NS}}}tc"
    w_p = f"{{{_W_NS}}}p"
    w_r = f"{{{_W_NS}}}r"
    w_t = f"{{{_W_NS}}}t"
    w_del = f"{{{_W_NS}}}del"
    w_del_text = f"{{{_W_NS}}}delText"

    def _patch_paragraph(p: ET.Element, *, force_struck: bool) -> None:
        nonlocal changed
        # Convert Track Changes `<w:del><w:r><w:delText>` into regular `<w:r><w:t>` so Docling reads them
        new_children: list[ET.Element] = []
        del_run_ids: set[int] = set()
        for child in list(p):
            if child.tag == w_del:
                for r in child.findall(w_r):
                    for dt in r.findall(w_del_text):
                        dt.tag = w_t
                    del_run_ids.add(id(r))
                    new_children.append(r)
                changed = True
            else:
                new_children.append(child)
        if del_run_ids:
            p[:] = new_children

        run_texts: list[tuple[ET.Element, bool]] = []
        for r in p.iter(w_r):
            struck = force_struck or (id(r) in del_run_ids) or _is_docx_run_struck(r)
            for t_el in r.findall(w_t):
                run_texts.append((t_el, struck))

        if _wrap_contiguous_struck_texts(run_texts):
            changed = True

    def _walk(node: ET.Element, *, in_struck_cell: bool) -> None:
        for child in node:
            if child.tag == w_tc:
                _walk(child, in_struck_cell=_is_docx_cell_x_crossed(child))
            elif child.tag == w_p:
                _patch_paragraph(child, force_struck=in_struck_cell)
            else:
                _walk(child, in_struck_cell=in_struck_cell)

    _walk(root, in_struck_cell=False)

    if not changed:
        return xml_bytes, False
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), True


def _inject_docx(src: Path, dst: Path) -> bool:
    any_changed = False
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if (
                item.filename == "word/document.xml"
                or item.filename.startswith("word/header")
                or item.filename.startswith("word/footer")
                or item.filename == "word/footnotes.xml"
            ):
                patched, mod = _patch_docx_xml(raw)
                any_changed = any_changed or mod
                zout.writestr(item, patched)
            else:
                zout.writestr(item, raw)
    return any_changed


def _get_xlsx_strike_xf_ids(styles_bytes: bytes) -> tuple[set[str], set[str]]:
    """Return `(always_strike_xfs, single_diagonal_xfs)` from `xl/styles.xml`."""
    root = ET.fromstring(styles_bytes)
    strike_fonts: set[int] = set()
    fonts_el = root.find(f"{{{_SS_NS}}}fonts")
    if fonts_el is not None:
        for idx, font_el in enumerate(fonts_el.findall(f"{{{_SS_NS}}}font")):
            if _is_enabled_strike_tag(font_el.find(f"{{{_SS_NS}}}strike")):
                strike_fonts.add(idx)

    both_diag_borders: set[int] = set()
    single_diag_borders: set[int] = set()
    borders_el = root.find(f"{{{_SS_NS}}}borders")
    if borders_el is not None:
        for idx, b_el in enumerate(borders_el.findall(f"{{{_SS_NS}}}border")):
            up = b_el.attrib.get("diagonalUp") in ("1", "true")
            down = b_el.attrib.get("diagonalDown") in ("1", "true")
            diag_child = b_el.find(f"{{{_SS_NS}}}diagonal")
            has_diag_style = diag_child is not None and bool(diag_child.attrib.get("style"))
            if (up and down) and (has_diag_style or diag_child is not None):
                both_diag_borders.add(idx)
            elif (up or down) and has_diag_style:
                single_diag_borders.add(idx)

    always_xfs: set[str] = set()
    single_diag_xfs: set[str] = set()
    xfs_el = root.find(f"{{{_SS_NS}}}cellXfs")
    if xfs_el is not None:
        for idx, xf_el in enumerate(xfs_el.findall(f"{{{_SS_NS}}}xf")):
            fid = xf_el.attrib.get("fontId")
            bid = xf_el.attrib.get("borderId")
            in_font = fid is not None and fid.isdigit() and int(fid) in strike_fonts
            in_both_diag = bid is not None and bid.isdigit() and int(bid) in both_diag_borders
            in_single_diag = bid is not None and bid.isdigit() and int(bid) in single_diag_borders
            if in_font or in_both_diag:
                always_xfs.add(str(idx))
            elif in_single_diag:
                single_diag_xfs.add(str(idx))
    return always_xfs, single_diag_xfs


def _inject_xlsx(src: Path, dst: Path, *, single_diagonal: bool = True) -> bool:
    ET.register_namespace("", _SS_NS)
    any_changed = False

    with zipfile.ZipFile(src, "r") as zin:
        names = set(zin.namelist())
        if "xl/styles.xml" in names:
            strike_xfs, single_diag_xfs = _get_xlsx_strike_xf_ids(zin.read("xl/styles.xml"))
        else:
            strike_xfs, single_diag_xfs = set(), set()

        shared_texts: list[str] = []
        patched_ss_bytes: bytes | None = None
        if "xl/sharedStrings.xml" in names:
            ss_raw = zin.read("xl/sharedStrings.xml")
            ss_root = ET.fromstring(ss_raw)
            ss_changed = False
            for si in ss_root.findall(f"{{{_SS_NS}}}si"):
                runs = si.findall(f"{{{_SS_NS}}}r")
                if runs:
                    run_texts: list[tuple[ET.Element, bool]] = []
                    for r in runs:
                        rpr = r.find(f"{{{_SS_NS}}}rPr")
                        struck = _is_enabled_strike_tag(rpr.find(f"{{{_SS_NS}}}strike")) if rpr is not None else False
                        t_el = r.find(f"{{{_SS_NS}}}t")
                        if t_el is not None:
                            run_texts.append((t_el, struck))
                    if _wrap_contiguous_struck_texts(run_texts):
                        ss_changed = True
                    shared_texts.append("".join((t.text or "") for t, _ in run_texts))
                else:
                    t_el = si.find(f"{{{_SS_NS}}}t")
                    shared_texts.append((t_el.text or "") if t_el is not None else "")
            if ss_changed:
                any_changed = True
                patched_ss_bytes = ET.tostring(ss_root, encoding="utf-8", xml_declaration=True)

        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                if item.filename == "xl/sharedStrings.xml" and patched_ss_bytes is not None:
                    zout.writestr(item, patched_ss_bytes)
                elif (strike_xfs or single_diag_xfs) and item.filename.startswith("xl/worksheets/sheet") and item.filename.endswith(".xml"):
                    ws_root = ET.fromstring(raw)
                    ws_changed = False
                    for cell in ws_root.iter(f"{{{_SS_NS}}}c"):
                        style_id = cell.attrib.get("s")
                        cell_ref = cell.attrib.get("r", "")
                        is_always = style_id in strike_xfs
                        is_single_diag = single_diagonal and style_id in single_diag_xfs
                        is_split_header = is_single_diag and cell_ref == "A1"
                        if not (is_always or is_single_diag):
                            continue
                        ctype = cell.attrib.get("t", "")
                        val_text = ""
                        if ctype == "s":
                            v_el = cell.find(f"{{{_SS_NS}}}v")
                            if v_el is not None and (v_el.text or "").isdigit():
                                idx = int(v_el.text)
                                val_text = shared_texts[idx] if idx < len(shared_texts) else ""
                        elif ctype == "inlineStr":
                            is_el = cell.find(f"{{{_SS_NS}}}is")
                            if is_el is not None:
                                val_text = "".join(t.text or "" for t in is_el.iter(f"{{{_SS_NS}}}t"))
                        else:
                            v_el = cell.find(f"{{{_SS_NS}}}v")
                            if v_el is not None and v_el.text:
                                val_text = v_el.text

                        if not val_text.strip():
                            continue

                        if is_split_header:
                            if "/" in val_text:
                                continue
                            parts = [p.strip() for p in re.split(r"\r?\n|\s{2,}", val_text.strip()) if p.strip()]
                            if len(parts) < 2:
                                continue
                            new_val = " / ".join(parts)
                        else:
                            if DEL_START in val_text and DEL_END in val_text:
                                continue
                            new_val = f"{DEL_START}{val_text}{DEL_END}"

                        for tag in (f"{{{_SS_NS}}}v", f"{{{_SS_NS}}}f", f"{{{_SS_NS}}}is"):
                            for old in list(cell.findall(tag)):
                                cell.remove(old)
                        cell.attrib["t"] = "inlineStr"
                        is_new = ET.SubElement(cell, f"{{{_SS_NS}}}is")
                        t_new = ET.SubElement(is_new, f"{{{_SS_NS}}}t")
                        t_new.text = new_val
                        ws_changed = True

                    if ws_changed:
                        any_changed = True
                        zout.writestr(item, ET.tostring(ws_root, encoding="utf-8", xml_declaration=True))
                    else:
                        zout.writestr(item, raw)
                else:
                    zout.writestr(item, raw)
    return any_changed


def _is_pptx_diag_active(diag_el: ET.Element | None) -> bool:
    return diag_el is not None and diag_el.find(f"{{{_A_NS}}}noFill") is None


def _is_pptx_cell_x_crossed(tc_el: ET.Element) -> bool:
    """Return True if a PPTX table cell has both diagonal borders (`lnTlToBr` and `lnBlToTr`)."""
    tcpr = tc_el.find(f"{{{_A_NS}}}tcPr")
    if tcpr is None:
        return False
    return _is_pptx_diag_active(tcpr.find(f"{{{_A_NS}}}lnTlToBr")) and _is_pptx_diag_active(
        tcpr.find(f"{{{_A_NS}}}lnBlToTr")
    )


def _inject_pptx(src: Path, dst: Path) -> bool:
    ET.register_namespace("a", _A_NS)
    any_changed = False
    a_tc = f"{{{_A_NS}}}tc"
    a_p = f"{{{_A_NS}}}p"
    a_r = f"{{{_A_NS}}}r"
    a_rpr = f"{{{_A_NS}}}rPr"
    a_t = f"{{{_A_NS}}}t"

    def _walk(node: ET.Element, *, in_struck_cell: bool) -> bool:
        mod = False
        for child in node:
            if child.tag == a_tc:
                if _walk(child, in_struck_cell=_is_pptx_cell_x_crossed(child)):
                    mod = True
            elif child.tag == a_p:
                run_texts: list[tuple[ET.Element, bool]] = []
                for r in child.findall(a_r):
                    rpr = r.find(a_rpr)
                    strike_val = (rpr.attrib.get("strike") or "") if rpr is not None else ""
                    struck = in_struck_cell or strike_val in ("sngStrike", "dblStrike")
                    t_el = r.find(a_t)
                    if t_el is not None:
                        run_texts.append((t_el, struck))
                if _wrap_contiguous_struck_texts(run_texts):
                    mod = True
            else:
                if _walk(child, in_struck_cell=in_struck_cell):
                    mod = True
        return mod

    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename.startswith("ppt/slides/slide") and item.filename.endswith(".xml"):
                root = ET.fromstring(raw)
                slide_changed = _walk(root, in_struck_cell=False)
                if slide_changed:
                    any_changed = True
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                else:
                    zout.writestr(item, raw)
            else:
                zout.writestr(item, raw)
    return any_changed


@contextmanager
def prepare_office_with_strike_markers(src: Path, *, single_diagonal: bool = True) -> Iterator[Path]:
    """Yield a temporary Office file with `⟦DEL⟧...⟦/DEL⟧` injected on struck text, or `src` if none."""
    if not _has_strike_in_zip(src):
        yield src
        return

    suffix = src.suffix.lower()
    with tempfile.TemporaryDirectory(prefix="docling_strike_") as tmp_dir:
        tmp_path = Path(tmp_dir) / src.name
        if suffix == ".docx":
            changed = _inject_docx(src, tmp_path)
        elif suffix == ".xlsx":
            changed = _inject_xlsx(src, tmp_path, single_diagonal=single_diagonal)
        elif suffix == ".pptx":
            changed = _inject_pptx(src, tmp_path)
        else:
            changed = False

        if changed and tmp_path.exists():
            yield tmp_path
        else:
            if tmp_path.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            yield src
