"""PPTX off-slide canvas expansion so Office COM -> PDF captures shapes placed outside the slide bounds."""

from __future__ import annotations

import json
import posixpath
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from pathlib import Path

_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_EMU_PER_INCH = 914400.0
_EMU_PER_PT = 12700.0
_MAX_SLIDE_EMU = 45.0 * _EMU_PER_INCH  # Safely below PowerPoint's 56-inch hard limit
_PAD_EMU = 0.2 * _EMU_PER_INCH


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _visible_slides_and_size(zf: zipfile.ZipFile) -> tuple[list[tuple[int, str]], float, float]:
    if "ppt/presentation.xml" not in zf.namelist():
        return [], 0.0, 0.0
    try:
        pres = ET.fromstring(zf.read("ppt/presentation.xml"))
    except ET.ParseError:
        return [], 0.0, 0.0

    sld_sz = pres.find(f"{{{_P_NS}}}sldSz")
    sw = float(sld_sz.attrib.get("cx", "0")) if sld_sz is not None else 0.0
    sh = float(sld_sz.attrib.get("cy", "0")) if sld_sz is not None else 0.0
    if sw <= 0 or sh <= 0:
        return [], 0.0, 0.0

    rels_path = "ppt/_rels/presentation.xml.rels"
    if rels_path not in zf.namelist():
        return [], sw, sh
    try:
        rels_root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return [], sw, sh

    rid_to_target: dict[str, str] = {}
    for rel in rels_root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        tgt = rel.attrib.get("Target", "")
        if rid and tgt and rel.attrib.get("TargetMode") != "External":
            norm = tgt.lstrip("/") if tgt.startswith("/") else posixpath.normpath(posixpath.join("ppt", tgt))
            rid_to_target[rid] = norm

    names = set(zf.namelist())
    slides: list[tuple[int, str]] = []
    vis_idx = 0
    sld_id_lst = pres.find(f"{{{_P_NS}}}sldIdLst")
    if sld_id_lst is not None:
        for sld_id in sld_id_lst.findall(f"{{{_P_NS}}}sldId"):
            target = rid_to_target.get(sld_id.attrib.get(f"{{{_R_NS}}}id", ""), "")
            if not target or target not in names:
                continue
            try:
                sroot = ET.fromstring(zf.read(target))
                if sroot.attrib.get("show", "1").strip().lower() in ("0", "false"):
                    continue
            except ET.ParseError:
                continue
            vis_idx += 1
            slides.append((vis_idx, target))
    return slides, sw, sh


def _top_level_xfrm_off_ext(elem: ET.Element) -> tuple[ET.Element, ET.Element] | None:
    """Return `(off_el, ext_el)` for a top-level shape/group/pic/graphicFrame/cxnSp."""
    loc = _tag_local(elem.tag)
    if loc == "grpSp":
        pr = elem.find(f"{{{_P_NS}}}grpSpPr")
        xfrm = pr.find(f"{{{_A_NS}}}xfrm") if pr is not None else None
    elif loc == "graphicFrame":
        xfrm = elem.find(f"{{{_P_NS}}}xfrm")
    else:
        pr = elem.find(f"{{{_P_NS}}}spPr")
        xfrm = pr.find(f"{{{_A_NS}}}xfrm") if pr is not None else None
    if xfrm is None:
        return None
    off = xfrm.find(f"{{{_A_NS}}}off")
    ext = xfrm.find(f"{{{_A_NS}}}ext")
    if off is None or ext is None:
        return None
    return off, ext


def _iter_top_shapes(sp_tree: ET.Element) -> list[ET.Element]:
    out: list[ET.Element] = []
    for ch in sp_tree:
        loc = _tag_local(ch.tag)
        if loc in ("sp", "pic", "graphicFrame", "cxnSp", "grpSp"):
            out.append(ch)
        elif loc == "AlternateContent":
            choice = ch.find("{http://schemas.openxmlformats.org/markup-compatibility/2006}Choice")
            if choice is not None:
                out.extend(_iter_top_shapes(choice))
    return out


def _detect_offslide_bounds(
    pptx_path: Path,
) -> tuple[set[int], float, float, float, float, float, float] | None:
    """Return `(offslide_pages, sw, sh, dx, dy, new_sw, new_sh)` or `None` if all shapes are inside slide bounds."""
    try:
        with zipfile.ZipFile(pptx_path, "r") as zf:
            slides, sw, sh = _visible_slides_and_size(zf)
            if not slides or sw <= 0 or sh <= 0:
                return None

            tol_x, tol_y = 0.02 * sw, 0.02 * sh
            offslide_pages: set[int] = set()
            min_x, min_y = 0.0, 0.0
            max_x, max_y = sw, sh

            for page_no, slide_path in slides:
                try:
                    sroot = ET.fromstring(zf.read(slide_path))
                except ET.ParseError:
                    continue
                sp_tree = sroot.find(f".//{{{_P_NS}}}spTree")
                if sp_tree is None:
                    continue
                for sh_el in _iter_top_shapes(sp_tree):
                    pair = _top_level_xfrm_off_ext(sh_el)
                    if pair is None:
                        continue
                    off, ext = pair
                    try:
                        x = float(off.attrib.get("x", "0"))
                        y = float(off.attrib.get("y", "0"))
                        cx = float(ext.attrib.get("cx", "0"))
                        cy = float(ext.attrib.get("cy", "0"))
                    except ValueError:
                        continue
                    if cx <= 0 and cy <= 0:
                        continue
                    x1, y1 = x + cx, y + cy
                    # Ignore extreme runaway coordinates beyond PowerPoint's safe canvas limit
                    if abs(x) > _MAX_SLIDE_EMU or abs(y) > _MAX_SLIDE_EMU or abs(x1) > _MAX_SLIDE_EMU or abs(y1) > _MAX_SLIDE_EMU:
                        continue
                    if x < -tol_x or y < -tol_y or x1 > sw + tol_x or y1 > sh + tol_y:
                        offslide_pages.add(page_no)
                        min_x = min(min_x, x - _PAD_EMU)
                        min_y = min(min_y, y - _PAD_EMU)
                        max_x = max(max_x, x1 + _PAD_EMU)
                        max_y = max(max_y, y1 + _PAD_EMU)

            if not offslide_pages:
                return None

            dx = max(0.0, -min_x)
            dy = max(0.0, -min_y)
            new_sw = min(_MAX_SLIDE_EMU, max(sw + dx, max_x + dx))
            new_sh = min(_MAX_SLIDE_EMU, max(sh + dy, max_y + dy))
            return offslide_pages, sw, sh, dx, dy, new_sw, new_sh
    except (OSError, zipfile.BadZipFile):
        return None


def _build_expanded_pptx(
    src_pptx: Path,
    dst_pptx: Path,
    *,
    dx: float,
    dy: float,
    new_sw: float,
    new_sh: float,
) -> None:
    """Create a temp `.pptx` with expanded `<p:sldSz>` and all top-level shapes shifted by `(+dx, +dy)`."""
    from lxml import etree as LET

    dx_i = int(round(dx))
    dy_i = int(round(dy))
    new_sw_i = int(round(new_sw))
    new_sh_i = int(round(new_sh))

    with zipfile.ZipFile(src_pptx, "r") as zin, zipfile.ZipFile(dst_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        slides, _, _ = _visible_slides_and_size(zin)
        slide_set = {sp for _, sp in slides}

        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "ppt/presentation.xml":
                root = LET.fromstring(raw)
                sld_sz = root.find(f"{{{_P_NS}}}sldSz")
                if sld_sz is not None:
                    sld_sz.set("cx", str(new_sw_i))
                    sld_sz.set("cy", str(new_sh_i))
                raw = LET.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            elif item.filename in slide_set and (dx_i != 0 or dy_i != 0):
                root = LET.fromstring(raw)
                sp_tree = root.find(f".//{{{_P_NS}}}spTree")
                if sp_tree is not None:
                    for sh_el in _iter_top_shapes(sp_tree):
                        pair = _top_level_xfrm_off_ext(sh_el)
                        if pair is None:
                            continue
                        off, _ = pair
                        try:
                            ox = int(round(float(off.get("x", "0"))))
                            oy = int(round(float(off.get("y", "0"))))
                        except ValueError:
                            continue
                        off.set("x", str(ox + dx_i))
                        off.set("y", str(oy + dy_i))
                raw = LET.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(item, raw)


def convert_pptx_with_offslide_expansion(
    src_pptx: str | Path,
    dst_pdf: str | Path,
    convert_fn: Callable[[Path, Path], Path],
) -> Path:
    """Convert `.pptx` -> `.pdf`, expanding canvas only for slides containing off-slide shapes.

    Non-off-slide pages are cropped cleanly back to original slide dimensions so they look identical
    to normal exports, and `.pptx_canvas.json` is written next to `dst_pdf` for exact comment sync.
    """
    src = Path(src_pptx).resolve()
    dst = Path(dst_pdf).resolve()
    detected = _detect_offslide_bounds(src)
    if detected is None:
        return convert_fn(src, dst)

    offslide_pages, sw, sh, dx, dy, new_sw, new_sh = detected
    import pymupdf

    with tempfile.TemporaryDirectory(prefix="pptx_offslide_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        exp_pptx = tmp_root / src.name
        raw_pdf = tmp_root / f"{src.stem}__expanded.pdf"
        _build_expanded_pptx(src, exp_pptx, dx=dx, dy=dy, new_sw=new_sw, new_sh=new_sh)
        convert_fn(exp_pptx, raw_pdf)

        # Re-assemble PDF: keep expanded bounds on `offslide_pages`, crop others back to original `(sw, sh)`
        dx_pt = dx / _EMU_PER_PT
        dy_pt = dy / _EMU_PER_PT
        sw_pt = sw / _EMU_PER_PT
        sh_pt = sh / _EMU_PER_PT

        sdoc = pymupdf.open(raw_pdf)
        odoc = pymupdf.open()
        try:
            for idx in range(len(sdoc)):
                page_no = idx + 1
                spage = sdoc[idx]
                if page_no in offslide_pages:
                    new_p = odoc.new_page(width=float(spage.rect.width), height=float(spage.rect.height))
                    new_p.show_pdf_page(new_p.rect, sdoc, idx)
                else:
                    clip = pymupdf.Rect(dx_pt, dy_pt, dx_pt + sw_pt, dy_pt + sh_pt) & spage.rect
                    if clip.is_empty or clip.width < 10 or clip.height < 10:
                        clip = spage.rect
                    new_p = odoc.new_page(width=float(clip.width), height=float(clip.height))
                    new_p.show_pdf_page(new_p.rect, sdoc, idx, clip=clip)
            dst.parent.mkdir(parents=True, exist_ok=True)
            odoc.save(dst, garbage=3, deflate=True)
        finally:
            sdoc.close()
            odoc.close()

    # Write per-page canvas transform sidecar so `annotate/notes/pptx.py` maps comment coords 1:1
    canvas_meta = {
        str(pno): {"dx": dx, "dy": dy, "new_sw": new_sw, "new_sh": new_sh}
        for pno in sorted(offslide_pages)
    }
    dst.with_suffix(".pptx_canvas.json").write_text(
        json.dumps(canvas_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return dst
