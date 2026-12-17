"""PPTX comment (Modern p188 + Classic p:cmLst) & Speaker Notes extraction with DrawingML group transforms."""

from __future__ import annotations

import json
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from backend.parsing.post_processing.annotate.notes.linker import (
    find_text_rect_in_pdf,
    match_block_by_bbox,
    match_block_by_text,
    scale_pdf_rect_to_page,
)
from backend.parsing.post_processing.annotate.notes.schema import (
    CommentItem,
    CommentReply,
    SpeakerNoteItem,
    clean_ws,
    compact_text,
    searchable_block_text,
)

_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _resolve_rels(zf: zipfile.ZipFile, part_path: str) -> dict[str, tuple[str, str]]:
    """Return `{rId: (type, normalized_zip_target)}` for a `.rels` file."""
    parent = posixpath.dirname(part_path)
    base = posixpath.basename(part_path)
    rels_path = posixpath.join(parent, "_rels", f"{base}.rels") if parent else f"_rels/{base}.rels"
    if rels_path not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for rel in root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        rtype = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if not rid or not target or rel.attrib.get("TargetMode") == "External":
            continue
        norm_t = posixpath.normpath(posixpath.join(parent, target)) if not target.startswith("/") else target.lstrip("/")
        out[rid] = (rtype, norm_t)
    return out


def _visible_slides_and_size(zf: zipfile.ZipFile) -> tuple[list[tuple[int, str]], tuple[float, float]]:
    """Return `([(visible_page_no, slide_zip_path), ...], (sld_w_emu, sld_h_emu))` skipping hidden (`show='0'`) slides."""
    if "ppt/presentation.xml" not in zf.namelist():
        return [], (9144000.0, 6858000.0)
    try:
        pres = ET.fromstring(zf.read("ppt/presentation.xml"))
    except ET.ParseError:
        return [], (9144000.0, 6858000.0)

    sld_sz = pres.find(f"{{{_P_NS}}}sldSz")
    sw = float(sld_sz.attrib.get("cx", "9144000")) if sld_sz is not None else 9144000.0
    sh = float(sld_sz.attrib.get("cy", "6858000")) if sld_sz is not None else 6858000.0

    pres_rels = _resolve_rels(zf, "ppt/presentation.xml")
    names = set(zf.namelist())
    slides: list[tuple[int, str]] = []
    vis_idx = 0

    sld_id_lst = pres.find(f"{{{_P_NS}}}sldIdLst")
    if sld_id_lst is not None:
        for sld_id in sld_id_lst.findall(f"{{{_P_NS}}}sldId"):
            rid = sld_id.attrib.get(f"{{{_R_NS}}}id", "")
            _, target = pres_rels.get(rid, ("", ""))
            if not target or target not in names:
                continue
            # Check `show="0"` on slide root (hidden slides are excluded when PowerPoint exports PDF)
            is_hidden = False
            try:
                sroot = ET.fromstring(zf.read(target))
                if sroot.attrib.get("show", "1").strip().lower() in ("0", "false"):
                    is_hidden = True
            except ET.ParseError:
                pass
            if is_hidden:
                continue
            vis_idx += 1
            slides.append((vis_idx, target))

    return slides, (sw, sh)


def _extract_a_txbody_text(tx_body: ET.Element, *, include_strike: bool = True) -> str:
    """Extract DrawingML `<a:txBody>` text, preserving strikethrough (`strike='sngStrike'|'dblStrike'`) as `~~...~~`."""
    paras: list[str] = []
    for p in tx_body:
        if _tag_local(p.tag) != "p":
            continue
        parts: list[str] = []
        for ch in p:
            loc = _tag_local(ch.tag)
            if loc == "r":
                rpr = ch.find(f"{{{_A_NS}}}rPr")
                strike_attr = (rpr.attrib.get("strike") or "").strip().lower() if rpr is not None else ""
                struck = include_strike and strike_attr in ("sngstrike", "dblstrike")
                t_el = ch.find(f"{{{_A_NS}}}t")
                rt = t_el.text if (t_el is not None and t_el.text) else ""
                if rt:
                    parts.append(f"~~{rt}~~" if (struck and rt.strip()) else rt)
            elif loc == "fld":
                t_el = ch.find(f"{{{_A_NS}}}t")
                if t_el is not None and t_el.text:
                    parts.append(t_el.text)
            elif loc == "br":
                parts.append("\n")
        line = clean_ws("".join(parts))
        if line:
            paras.append(line)
    return "\n".join(paras).strip()


def _extract_slide_shapes(
    zf: zipfile.ZipFile,
    slide_path: str,
    sw: float,
    sh: float,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    canvas_w: float | None = None,
    canvas_h: float | None = None,
) -> dict[str, tuple[tuple[float, float, float, float], str, str]]:
    """Return `{shape_id: (norm_box_0_to_1, shape_text, raw_text)}` using exact DrawingML `<p:grpSp>` transforms."""
    try:
        root = ET.fromstring(zf.read(slide_path))
    except ET.ParseError:
        return {}

    sp_tree = root.find(f".//{{{_P_NS}}}spTree")
    eff_w = float(canvas_w) if canvas_w and canvas_w > 0 else sw
    eff_h = float(canvas_h) if canvas_h and canvas_h > 0 else sh
    if sp_tree is None or eff_w <= 0 or eff_h <= 0:
        return {}

    shapes: dict[str, tuple[tuple[float, float, float, float], str, str]] = {}

    def _read_xfrm(elem: ET.Element) -> tuple[float, float, float, float] | None:
        xfrm = elem.find(f"{{{_A_NS}}}xfrm")
        if xfrm is None:
            return None
        off = xfrm.find(f"{{{_A_NS}}}off")
        ext = xfrm.find(f"{{{_A_NS}}}ext")
        if off is None or ext is None:
            return None
        return (
            float(off.attrib.get("x", "0")),
            float(off.attrib.get("y", "0")),
            float(ext.attrib.get("cx", "0")),
            float(ext.attrib.get("cy", "0")),
        )

    def _read_ch_xfrm(elem: ET.Element) -> tuple[float, float, float, float] | None:
        xfrm = elem.find(f"{{{_A_NS}}}xfrm")
        if xfrm is None:
            return None
        ch_off = xfrm.find(f"{{{_A_NS}}}chOff")
        ch_ext = xfrm.find(f"{{{_A_NS}}}chExt")
        if ch_off is None or ch_ext is None:
            return None
        return (
            float(ch_off.attrib.get("x", "0")),
            float(ch_off.attrib.get("y", "0")),
            float(ch_ext.attrib.get("cx", "0")),
            float(ch_ext.attrib.get("cy", "0")),
        )

    # Transform stack entries: (g_off_x, g_off_y, g_chOff_x, g_chOff_y, scale_x, scale_y)
    def _map_box(
        x: float, y: float, cx: float, cy: float, stack: list[tuple[float, float, float, float, float, float]]
    ) -> tuple[float, float, float, float]:
        for gox, goy, gcox, gcoy, sx, sy in reversed(stack):
            x = gox + (x - gcox) * sx
            y = goy + (y - gcoy) * sy
            cx *= sx
            cy *= sy
        return (
            max(0.0, min(1.0, (x + dx) / eff_w)),
            max(0.0, min(1.0, (y + dy) / eff_h)),
            max(0.0, min(1.0, (x + cx + dx) / eff_w)),
            max(0.0, min(1.0, (y + cy + dy) / eff_h)),
        )

    def _walk(node: ET.Element, stack: list[tuple[float, float, float, float, float, float]]) -> None:
        for ch in node:
            loc = _tag_local(ch.tag)
            if loc == "Fallback":
                continue
            if loc == "AlternateContent":
                choice = ch.find("{http://schemas.openxmlformats.org/markup-compatibility/2006}Choice")
                if choice is not None:
                    _walk(choice, stack)
                continue
            if loc == "grpSp":
                c_nv = ch.find(f".//{{{_P_NS}}}cNvPr")
                gsid = c_nv.attrib.get("id", "") if c_nv is not None else ""
                grp_pr = ch.find(f"{{{_P_NS}}}grpSpPr")
                g_box = _read_xfrm(grp_pr) if grp_pr is not None else None
                c_box = _read_ch_xfrm(grp_pr) if grp_pr is not None else None
                if gsid and g_box is not None:
                    g_texts = [
                        _extract_a_txbody_text(tb, include_strike=False)
                        for tb in ch.findall(f".//{{{_P_NS}}}txBody")
                    ]
                    g_txt = "\n".join(t for t in g_texts if t)
                    shapes[gsid] = (_map_box(g_box[0], g_box[1], g_box[2], g_box[3], stack), g_txt, g_txt)
                next_stack = list(stack)
                if g_box and c_box and c_box[2] != 0 and c_box[3] != 0:
                    next_stack.append((g_box[0], g_box[1], c_box[0], c_box[1], g_box[2] / c_box[2], g_box[3] / c_box[3]))
                _walk(ch, next_stack)
                continue
            if loc in ("sp", "pic", "graphicFrame", "cxnSp"):
                c_nv = ch.find(f".//{{{_P_NS}}}cNvPr")
                sid = c_nv.attrib.get("id", "") if c_nv is not None else ""
                if not sid:
                    continue
                sp_pr = ch.find(f"{{{_P_NS}}}spPr")
                box = _read_xfrm(sp_pr) if sp_pr is not None else None
                if box is None:
                    xfrm_el = ch.find(f"{{{_P_NS}}}xfrm")
                    if xfrm_el is not None:
                        off = xfrm_el.find(f"{{{_A_NS}}}off")
                        ext = xfrm_el.find(f"{{{_A_NS}}}ext")
                        if off is not None and ext is not None:
                            box = (
                                float(off.attrib.get("x", "0")),
                                float(off.attrib.get("y", "0")),
                                float(ext.attrib.get("cx", "0")),
                                float(ext.attrib.get("cy", "0")),
                            )
                tx_body = ch.find(f"{{{_P_NS}}}txBody")
                stxt = _extract_a_txbody_text(tx_body, include_strike=False) if tx_body is not None else ""
                if tx_body is not None:
                    raw_paras = [
                        "".join(t.text for t in p.iter() if _tag_local(t.tag) == "t" and t.text)
                        for p in tx_body
                        if _tag_local(p.tag) == "p"
                    ]
                    raw_txt = "\n".join(raw_paras)
                else:
                    raw_txt = ""
                if box is not None:
                    bx, by, bcx, bcy = box
                    if loc == "cxnSp":
                        bcx = max(bcx, 127000.0)
                        bcy = max(bcy, 127000.0)
                    shapes[sid] = (_map_box(bx, by, bcx, bcy, stack), stxt, raw_txt)

    _walk(sp_tree, [])
    return shapes


def _load_pptx_authors(zf: zipfile.ZipFile) -> dict[str, str]:
    authors: dict[str, str] = {}
    names = set(zf.namelist())
    for candidate in ("ppt/authors.xml", "ppt/commentAuthors.xml"):
        if candidate not in names:
            continue
        try:
            root = ET.fromstring(zf.read(candidate))
        except ET.ParseError:
            continue
        for el in root:
            if _tag_local(el.tag) in ("author", "cmAuthor"):
                aid = el.attrib.get("id", "")
                name = (el.attrib.get("name") or el.attrib.get("initials") or "").strip()
                if aid and name:
                    authors[aid] = name
    return authors


def _extract_speaker_note(zf: zipfile.ZipFile, slide_rels: dict[str, tuple[str, str]]) -> str:
    notes_path = ""
    for rtype, target in slide_rels.values():
        if rtype.endswith("/notesSlide"):
            notes_path = target
            break
    if not notes_path or notes_path not in zf.namelist():
        return ""
    try:
        root = ET.fromstring(zf.read(notes_path))
    except ET.ParseError:
        return ""

    lines: list[str] = []
    for sp in root.findall(f".//{{{_P_NS}}}sp"):
        ph = sp.find(f".//{{{_P_NS}}}nvSpPr/{{{_P_NS}}}nvPr/{{{_P_NS}}}ph")
        ph_type = ph.attrib.get("type", "") if ph is not None else ""
        if ph_type in ("sldNum", "sldImg", "hdr", "ftr", "dt"):
            continue
        tx_body = sp.find(f"{{{_P_NS}}}txBody")
        if tx_body is None:
            continue
        txt = _extract_a_txbody_text(tx_body, include_strike=True)
        if txt:
            lines.append(txt)
    return "\n".join(lines).strip()


def _load_pptx_canvas_meta(pdf_path: str | Path | None) -> dict[int, tuple[float, float, float, float]]:
    """Load optional `.pptx_canvas.json` sidecar `{page_no: (dx, dy, new_sw, new_sh)}` for off-slide expanded pages."""
    if not pdf_path:
        return {}
    sidecar = Path(pdf_path).resolve().with_suffix(".pptx_canvas.json")
    if not sidecar.is_file():
        return {}
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
        out: dict[int, tuple[float, float, float, float]] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    out[int(k)] = (
                        float(v.get("dx", 0.0)),
                        float(v.get("dy", 0.0)),
                        float(v.get("new_sw", 0.0)),
                        float(v.get("new_sh", 0.0)),
                    )
        return out
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def extract_pptx_notes_and_comments(
    pptx_path: str | Path,
    *,
    canvas_meta: dict[int, tuple[float, float, float, float]] | None = None,
) -> tuple[list[CommentItem], list[SpeakerNoteItem]]:
    """Extract all Modern/Classic comments (with slide & shape/pos geometry) and Speaker Notes from `.pptx`."""
    src = Path(pptx_path)
    if not src.exists() or src.suffix.lower() != ".pptx":
        return [], []

    comments: list[CommentItem] = []
    notes: list[SpeakerNoteItem] = []

    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            authors_map = _load_pptx_authors(zf)
            slides, (sw, sh) = _visible_slides_and_size(zf)

            for page_no, slide_path in slides:
                srels = _resolve_rels(zf, slide_path)

                # 1. Speaker Notes
                note_txt = _extract_speaker_note(zf, srels)
                if note_txt:
                    notes.append(SpeakerNoteItem(page_no=page_no, text=note_txt, source_id=f"slide_{page_no}_notes"))

                # 2. Slide Comments (Modern p188 + Classic p:cmLst)
                comment_targets = [
                    target for rtype, target in srels.values()
                    if "comment" in rtype.lower() and target in names
                ]
                if not comment_targets:
                    continue

                c_dx, c_dy, c_w, c_h = (canvas_meta or {}).get(page_no, (0.0, 0.0, sw, sh))
                eff_w = c_w if c_w > 0 else sw
                eff_h = c_h if c_h > 0 else sh
                shapes = _extract_slide_shapes(zf, slide_path, sw, sh, dx=c_dx, dy=c_dy, canvas_w=eff_w, canvas_h=eff_h)
                # Classic PPTX `<p:pos x="..." y="..."/>` uses 1/8 pt units (1 pt = 12700 EMU -> 1/8 pt = 1587.5 EMU)
                sw_eighth_pt = sw / 1587.5 if sw > 0 else 1.0
                sh_eighth_pt = sh / 1587.5 if sh > 0 else 1.0

                for ctarget in comment_targets:
                    try:
                        croot = ET.fromstring(zf.read(ctarget))
                    except ET.ParseError:
                        continue

                    for cm in croot:
                        if _tag_local(cm.tag) != "cm":
                            continue
                        cid = cm.attrib.get("id") or cm.attrib.get("idx") or f"s{page_no}_{len(comments) + 1}"
                        aid = cm.attrib.get("authorId", "")
                        author = authors_map.get(aid, aid)
                        date = cm.attrib.get("created") or cm.attrib.get("dt") or ""
                        status = (cm.attrib.get("status") or "").strip().lower()
                        resolved = status in ("resolved", "closed", "done")

                        shape_id = ""
                        has_sld_mk_lst = False
                        tx_cp: int | None = None
                        tx_len: int | None = None
                        pos_norm: tuple[float, float, float, float] | None = None
                        for el in cm.iter():
                            el_loc = _tag_local(el.tag)
                            if el_loc == "sldMkLst":
                                has_sld_mk_lst = True
                            elif el_loc in ("spMk", "cxnSpMk", "grpSpMk", "picMk", "graphicFrameMk") and el.attrib.get("id"):
                                shape_id = el.attrib["id"]
                            elif el_loc == "txMk":
                                try:
                                    tx_cp = int(el.attrib.get("cp", "-1"))
                                    tx_len = int(el.attrib.get("len", "0"))
                                except ValueError:
                                    tx_cp, tx_len = None, None
                            elif el_loc == "pos" and "x" in el.attrib and "y" in el.attrib:
                                try:
                                    px = float(el.attrib["x"])
                                    py = float(el.attrib["y"])
                                    # Modern `p188:pos` uses EMU (values > 20000); Classic `p:pos` uses 1/8 pt
                                    if px > sw_eighth_pt * 2 or py > sh_eighth_pt * 2:
                                        nx, ny = (px + c_dx) / eff_w, (py + c_dy) / eff_h
                                    else:
                                        nx, ny = (px * 1587.5 + c_dx) / eff_w, (py * 1587.5 + c_dy) / eff_h
                                    nx = max(0.0, min(1.0, nx))
                                    ny = max(0.0, min(1.0, ny))
                                    pos_norm = (nx, ny, min(1.0, nx + 0.02), min(1.0, ny + 0.02))
                                except ValueError:
                                    pass

                        is_slide_comment = has_sld_mk_lst and not shape_id
                        norm_box: tuple[float, float, float, float] | None = None
                        host_text = ""
                        anchor_text = ""
                        if shape_id and shape_id in shapes:
                            norm_box, host_text, raw_text = shapes[shape_id]
                            anchor_text = host_text
                            if tx_cp is not None and tx_len is not None and tx_cp >= 0 and tx_len > 0 and raw_text:
                                sliced = clean_ws(raw_text[tx_cp : tx_cp + tx_len])
                                if sliced:
                                    anchor_text = sliced
                        elif pos_norm is not None:
                            norm_box = pos_norm
                            if is_slide_comment:
                                anchor_text = f"Slide {page_no}"

                        text = ""
                        replies: list[CommentReply] = []
                        for ch in cm:
                            loc = _tag_local(ch.tag)
                            if loc == "txBody":
                                text = _extract_a_txbody_text(ch, include_strike=True)
                            elif loc == "text" and ch.text:
                                text = ch.text.strip()
                            elif loc == "replyLst":
                                for rep in ch:
                                    if _tag_local(rep.tag) != "reply":
                                        continue
                                    r_aid = rep.attrib.get("authorId", "")
                                    r_author = authors_map.get(r_aid, r_aid)
                                    r_date = rep.attrib.get("created") or rep.attrib.get("dt") or ""
                                    r_text = ""
                                    for rch in rep:
                                        if _tag_local(rch.tag) == "txBody":
                                            r_text = _extract_a_txbody_text(rch, include_strike=True)
                                            break
                                    if r_text:
                                        replies.append(CommentReply(author=r_author, date=r_date, text=r_text))

                        if text or replies:
                            comments.append(
                                CommentItem(
                                    comment_id=cid,
                                    author=author,
                                    date=date,
                                    text=text,
                                    resolved=resolved,
                                    kind="comment",
                                    anchor_text=anchor_text[:140] if anchor_text else "",
                                    host_text=host_text,
                                    page_no=page_no,
                                    norm_box=norm_box,
                                    replies=replies,
                                    source_backend="xml_pptx_comments",
                                    source_label="pptx_slide_comment" if is_slide_comment else "pptx_comment",
                                    source_id=f"pptx_s{page_no}_cm_{cid}",
                                )
                            )
    except (OSError, zipfile.BadZipFile, ET.ParseError):
        return [], []

    return comments, notes


def _selected_text_target(blocks: list[dict[str, Any]], item: CommentItem) -> int | None:
    selection = compact_text(item.anchor_text)
    if item.page_no is None or len(selection) < 3:
        return None
    if selection == compact_text(item.host_text):
        if item.norm_box is None:
            return None
        matches = [
            i for i, block in enumerate(blocks)
            if (block.get("provenance") or {}).get("page_no") == item.page_no
            and block["type"] not in {"footer", "note", "comment"}
            and selection == compact_text(block.get("text") or "")
        ]
        if len(matches) == 1 and blocks[matches[0]]["type"] == "header":
            return matches[0]
        return None
    matches = [
        i for i, block in enumerate(blocks)
        if (block.get("provenance") or {}).get("page_no") == item.page_no
        and block["type"] not in {"header", "footer", "note", "comment"}
        and selection in compact_text(searchable_block_text(block))
    ]
    return matches[0] if len(matches) == 1 else None


def link_pptx_notes_and_comments(
    doc: dict[str, Any],
    pptx_path: str | Path,
    *,
    pdf_path: str | Path | None = None,
) -> tuple[list[tuple[CommentItem, int | None, int | None, list[float] | None]], list[SpeakerNoteItem]]:
    """Extract and link PPTX comments & speaker notes to slide blocks (spatial on PDF, text on Docling)."""
    canvas_meta = _load_pptx_canvas_meta(pdf_path)
    comments, notes = extract_pptx_notes_and_comments(pptx_path, canvas_meta=canvas_meta)
    if not comments and not notes:
        return [], []

    blocks: list[dict[str, Any]] = doc.get("blocks") or []
    pages_by_no = {
        int(p["page_no"]): (p.get("width"), p.get("height"))
        for p in (doc.get("pages") or [])
        if isinstance(p, dict) and p.get("page_no") is not None
    }
    has_bboxes = any((b.get("provenance") or {}).get("bbox") for b in blocks)

    pdf_p = Path(pdf_path).resolve() if pdf_path else None
    fitz_doc = None
    if has_bboxes and pdf_p and pdf_p.is_file():
        try:
            import pymupdf

            fitz_doc = pymupdf.open(str(pdf_p))
        except (ImportError, OSError, RuntimeError, ValueError):
            fitz_doc = None

    linked: list[tuple[CommentItem, int | None, int | None, list[float] | None]] = []
    try:
        for item in comments:
            pno = item.page_no
            tgt_idx: int | None = None
            res_bbox: list[float] | None = None
            selection_bbox = None

            # Slide-level comment (`<pc:sldMkLst>`): applies to the entire slide, not a single block
            if item.source_label == "pptx_slide_comment":
                if has_bboxes and pno is not None and item.norm_box is not None:
                    pw, ph = pages_by_no.get(pno, (None, None))
                    if pw and ph:
                        res_bbox = [
                            round(item.norm_box[0] * float(pw), 2),
                            round(item.norm_box[1] * float(ph), 2),
                            round(item.norm_box[2] * float(pw), 2),
                            round(item.norm_box[3] * float(ph), 2),
                        ]
                linked.append((item, None, pno, res_bbox))
                continue

            native = doc.get("document", {}).get("parser_backend") == "xml_docling"
            if native and item.anchor_text:
                tgt_idx = match_block_by_text(
                    blocks, host_text=item.host_text, anchor_text=item.anchor_text, restrict_page=pno
                )
            if tgt_idx is None and has_bboxes and pno is not None and item.norm_box is not None:
                pw, ph = pages_by_no.get(pno, (None, None))
                if pw and ph:
                    scaled = [
                        round(item.norm_box[0] * float(pw), 2),
                        round(item.norm_box[1] * float(ph), 2),
                        round(item.norm_box[2] * float(pw), 2),
                        round(item.norm_box[3] * float(ph), 2),
                    ]
                    tgt_idx = match_block_by_bbox(blocks, pno, scaled)
                    res_bbox = scaled
                    # Refine text-range comment (`txMk`) to exact phrase rect inside the shape when available
                    if (
                        fitz_doc is not None
                        and item.anchor_text
                        and item.host_text
                        and item.anchor_text != item.host_text
                        and 1 <= pno <= len(fitz_doc)
                    ):
                        pg = fitz_doc[pno - 1]
                        try:
                            hits = pg.search_for(item.anchor_text[:80])
                        except (RuntimeError, ValueError):
                            hits = []
                        if hits:
                            pdf_w, pdf_h = float(pg.rect.width), float(pg.rect.height)
                            for hr in hits:
                                h_scaled = scale_pdf_rect_to_page(
                                    (float(hr.x0), float(hr.y0), float(hr.x1), float(hr.y1)),
                                    pdf_w,
                                    pdf_h,
                                    pw,
                                    ph,
                                )
                                cx = (h_scaled[0] + h_scaled[2]) / 2.0
                                cy = (h_scaled[1] + h_scaled[3]) / 2.0
                                if scaled[0] - 12 <= cx <= scaled[2] + 12 and scaled[1] - 12 <= cy <= scaled[3] + 12:
                                    selection_bbox = h_scaled
                                    break

            # Priority 2 (Paddle/PDF fallback): PyMuPDF text search within slide `pno`
            if tgt_idx is None and fitz_doc is not None and pno is not None and item.anchor_text:
                found = find_text_rect_in_pdf(fitz_doc, [item.anchor_text], restrict_pages=[pno])
                if found is not None:
                    f_pno, f_rect, pdf_w, pdf_h = found
                    pw, ph = pages_by_no.get(f_pno, (pdf_w, pdf_h))
                    scaled = scale_pdf_rect_to_page(f_rect, pdf_w, pdf_h, pw, ph)
                    tgt_idx = match_block_by_bbox(blocks, f_pno, scaled)
                    res_bbox = scaled

            # Priority 3 (Docling primary / Paddle fallback): Text match restricted to slide `pno`
            if not native and tgt_idx is None and item.anchor_text:
                tgt_idx = match_block_by_text(
                    blocks,
                    host_text=item.host_text,
                    anchor_text=item.anchor_text,
                    restrict_page=pno,
                )

            selected = _selected_text_target(blocks, item)
            if selected is not None and selected != tgt_idx:
                tgt_idx = selected
                res_bbox = (blocks[selected].get("provenance") or {}).get("bbox")

            linked.append((item, tgt_idx, pno, selection_bbox or res_bbox))
    finally:
        if fitz_doc is not None:
            fitz_doc.close()

    return linked, notes
