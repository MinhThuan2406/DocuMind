"""DOCX comment extraction (`word/comments.xml` + `commentsExtended.xml`) and multi-tier linking."""

from __future__ import annotations

import json
import posixpath
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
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
    clean_ws,
    compact_text,
)

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"
_W15_NS = "http://schemas.microsoft.com/office/word/2012/wordml"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_ALLOWED_IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".svg"})
_FALSE_VALS = {"0", "false", "off", "none"}
_CM_MARKER_RE = re.compile(r"⟦CM:([^⟧]+)⟧")


@contextmanager
def prepare_docx_with_comment_markers(src_path: str | Path) -> Iterator[Path]:
    """Yield a temp `.docx` with `⟦CM:<id>⟧` sentinels injected at comment anchor paragraphs (Docling only)."""
    src = Path(src_path).resolve()
    if src.suffix.lower() != ".docx" or not src.is_file():
        yield src
        return

    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            if "word/comments.xml" not in names or "word/document.xml" not in names:
                yield src
                return
            doc_xml = zf.read("word/document.xml")
    except (OSError, zipfile.BadZipFile):
        yield src
        return

    try:
        root = ET.fromstring(doc_xml)
    except ET.ParseError:
        yield src
        return

    injected: set[str] = set()

    def _inject_in_para(p_el: ET.Element, cid: str) -> bool:
        if cid in injected:
            return False
        marker = f"⟦CM:{cid}⟧"
        for ch in p_el.iter():
            if _tag_local(ch.tag) == "t" and ch.text is not None:
                ch.text = f"{marker}{ch.text}"
                injected.add(cid)
                return True
        return False

    def _walk_inject(node: ET.Element, cur_p: ET.Element | None) -> None:
        loc = _tag_local(node.tag)
        if loc in ("Fallback", "del"):
            return
        if loc == "p":
            cur_p = node
        elif loc in ("commentRangeStart", "commentReference") and cur_p is not None:
            cid = node.attrib.get(f"{{{_W_NS}}}id")
            if cid is not None:
                _inject_in_para(cur_p, cid)
        for ch in node:
            _walk_inject(ch, cur_p)

    body = root.find(f"{{{_W_NS}}}body")
    _walk_inject(body if body is not None else root, None)

    if not injected:
        yield src
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="documind_cm_"))
    tmp_dst = tmp_dir / src.name
    try:
        patched = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(tmp_dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                raw = patched if item.filename == "word/document.xml" else zin.read(item.filename)
                zout.writestr(item, raw)
        yield tmp_dst
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_and_strip_comment_markers(blocks: list[dict[str, Any]]) -> dict[str, int]:
    """Find `⟦CM:<id>⟧` sentinels in Docling blocks, map `{comment_id: block_idx}`, and strip markers cleanly."""
    found: dict[str, int] = {}

    def _scan_strip(val: str, idx: int) -> str:
        if "⟦CM:" not in val:
            return val
        for m in _CM_MARKER_RE.finditer(val):
            found.setdefault(m.group(1), idx)
        return _CM_MARKER_RE.sub("", val)

    for idx, blk in enumerate(blocks):
        if blk.get("heading_path"):
            blk["heading_path"] = [_CM_MARKER_RE.sub("", title) for title in blk["heading_path"]]
        if isinstance(blk.get("text"), str) and "⟦CM:" in blk["text"]:
            blk["text"] = _scan_strip(blk["text"], idx)
        payload = blk.get("payload")
        if isinstance(payload, dict):
            for k in ("html", "markdown", "latex", "caption"):
                if isinstance(payload.get(k), str) and "⟦CM:" in payload[k]:
                    payload[k] = _scan_strip(payload[k], idx)
            if blk.get("type") == "list" and isinstance(payload.get("items"), list):
                for it in payload["items"]:
                    if isinstance(it, dict) and isinstance(it.get("text"), str) and "⟦CM:" in it["text"]:
                        it["text"] = _scan_strip(it["text"], idx)
    return found


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _is_run_struck(run_el: ET.Element) -> bool:
    rpr = run_el.find(f"{{{_W_NS}}}rPr")
    if rpr is None:
        return False
    for tag in ("strike", "dstrike"):
        el = rpr.find(f"{{{_W_NS}}}{tag}")
        if el is not None:
            val = (el.attrib.get(f"{{{_W_NS}}}val") or el.attrib.get("val") or "1").strip().lower()
            if val not in _FALSE_VALS:
                return True
    return False


def _extract_w_para_text(p_el: ET.Element, *, include_strike: bool = False) -> str:
    """Extract text from a Word `<w:p>`, skipping `<mc:Fallback>` and optionally wrapping struck runs in `~~...~~`."""
    parts: list[str] = []

    def _walk(node: ET.Element, in_del: bool = False) -> None:
        loc = _tag_local(node.tag)
        if loc == "Fallback":
            return
        if loc == "del":
            if not include_strike:
                return
            del_parts: list[str] = []
            for el in node.iter():
                el_loc = _tag_local(el.tag)
                if el_loc in ("delText", "t") and el.text:
                    del_parts.append(el.text)
            dt = "".join(del_parts).strip()
            if dt:
                parts.append(f"~~{dt}~~")
            return
        if loc == "r":
            struck = include_strike and _is_run_struck(node)
            r_parts: list[str] = []
            for ch in node:
                cloc = _tag_local(ch.tag)
                if cloc == "t" and ch.text:
                    r_parts.append(ch.text)
                elif cloc == "tab":
                    r_parts.append("\t")
                elif cloc in ("br", "cr"):
                    r_parts.append("\n")
            rt = "".join(r_parts)
            if rt:
                parts.append(f"~~{rt}~~" if (struck and rt.strip()) else rt)
            return
        for ch in node:
            _walk(ch, in_del)

    _walk(p_el)
    return clean_ws("".join(parts))


def _extract_docx_anchors(zf: zipfile.ZipFile) -> dict[str, tuple[int, str, str, str, str]]:
    """Scan `word/document.xml` (skipping `<mc:Fallback>` and `<w:del>`) for comment anchors.

    Returns `{comment_id: (doc_order, anchor_text, host_para_text, prev_para_text, next_para_text)}`.
    """
    if "word/document.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("word/document.xml"))
    except ET.ParseError:
        return {}

    body = root.find(f"{{{_W_NS}}}body")
    target_root = body if body is not None else root

    # First collect ordered non-empty paragraphs so every comment gets (prev_text, host_text, next_text)
    para_list: list[tuple[ET.Element, str]] = []
    para_index: dict[int, int] = {}

    def _collect_paras(node: ET.Element) -> None:
        loc = _tag_local(node.tag)
        if loc == "Fallback":
            return
        if loc == "p":
            ptxt = _extract_w_para_text(node, include_strike=False)
            if ptxt:
                para_index[id(node)] = len(para_list)
                para_list.append((node, ptxt))
            return
        for ch in node:
            _collect_paras(ch)

    _collect_paras(target_root)

    active: set[str] = set()
    anchor_parts: dict[str, list[str]] = {}
    host_pidx: dict[str, int] = {}
    doc_order: dict[str, int] = {}
    seq = 0

    def _walk(node: ET.Element, cur_pidx: int | None) -> None:
        nonlocal seq
        loc = _tag_local(node.tag)
        if loc in ("Fallback", "del"):
            return
        if loc == "p":
            cur_pidx = para_index.get(id(node), cur_pidx)
        elif loc == "commentRangeStart":
            cid = node.attrib.get(f"{{{_W_NS}}}id")
            if cid is not None:
                active.add(cid)
                anchor_parts.setdefault(cid, [])
                if cid not in doc_order:
                    seq += 1
                    doc_order[cid] = seq
                if cur_pidx is not None and cid not in host_pidx:
                    host_pidx[cid] = cur_pidx
        elif loc == "commentRangeEnd":
            cid = node.attrib.get(f"{{{_W_NS}}}id")
            if cid is not None:
                active.discard(cid)
        elif loc == "commentReference":
            cid = node.attrib.get(f"{{{_W_NS}}}id")
            if cid is not None:
                anchor_parts.setdefault(cid, [])
                if cid not in doc_order:
                    seq += 1
                    doc_order[cid] = seq
                if cur_pidx is not None and cid not in host_pidx:
                    host_pidx[cid] = cur_pidx
        elif loc == "t" and node.text and active:
            for cid in active:
                anchor_parts[cid].append(node.text)

        for ch in node:
            _walk(ch, cur_pidx)

    _walk(target_root, None)

    out: dict[str, tuple[int, str, str, str, str]] = {}
    for cid, parts in anchor_parts.items():
        atxt = clean_ws("".join(parts))
        pidx = host_pidx.get(cid)
        host_t = para_list[pidx][1] if pidx is not None else ""
        prev_t = para_list[pidx - 1][1] if pidx is not None and pidx > 0 else ""
        next_t = para_list[pidx + 1][1] if pidx is not None and pidx + 1 < len(para_list) else ""
        out[cid] = (doc_order.get(cid, 10**9), atxt, host_t, prev_t, next_t)
    return out


def _load_comment_image_rels(zf: zipfile.ZipFile) -> dict[str, str]:
    """Return `{rId: zip_media_path}` for embedded images in `word/_rels/comments.xml.rels`."""
    rels_path = "word/_rels/comments.xml.rels"
    if rels_path not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return {}
    out: dict[str, str] = {}
    for rel in root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        if rel.attrib.get("TargetMode") == "External":
            continue
        if "image" not in (rel.attrib.get("Type") or "").lower():
            continue
        rid = (rel.attrib.get("Id") or "").strip()
        target = (rel.attrib.get("Target") or "").strip()
        if rid and target:
            norm = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("word", target))
            out[rid] = norm
    return out


def extract_docx_comments(
    docx_path: str | Path,
    *,
    output_dir: Path | None = None,
) -> list[CommentItem]:
    """Extract threaded comments (authors, dates, resolved, strikethrough, embedded images, context) from `.docx`."""
    src = Path(docx_path)
    if not src.exists() or src.suffix.lower() != ".docx":
        return []

    cm_image_bytes: dict[str, list[tuple[str, bytes]]] = {}
    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            if "word/comments.xml" not in names:
                return []
            cm_root = ET.fromstring(zf.read("word/comments.xml"))
            img_rels = _load_comment_image_rels(zf) if output_dir is not None else {}

            parent_para_of: dict[str, str] = {}
            done_para: dict[str, bool] = {}
            if "word/commentsExtended.xml" in names:
                try:
                    ext_root = ET.fromstring(zf.read("word/commentsExtended.xml"))
                    for ex in ext_root:
                        pid = ex.attrib.get(f"{{{_W15_NS}}}paraId") or ex.attrib.get("paraId") or ""
                        ppid = ex.attrib.get(f"{{{_W15_NS}}}paraIdParent") or ex.attrib.get("paraIdParent") or ""
                        done_val = ex.attrib.get(f"{{{_W15_NS}}}done") or ex.attrib.get("done") or "0"
                        if pid:
                            if ppid:
                                parent_para_of[pid] = ppid
                            done_para[pid] = done_val.strip().lower() in ("1", "true")
                except ET.ParseError:
                    pass

            if img_rels:
                for c_el in cm_root:
                    if _tag_local(c_el.tag) != "comment":
                        continue
                    cid = c_el.attrib.get(f"{{{_W_NS}}}id")
                    if cid is None:
                        continue
                    seen_rids: set[str] = set()
                    for el in c_el.iter():
                        loc = _tag_local(el.tag)
                        rid = ""
                        if loc == "blip":
                            rid = el.attrib.get(f"{{{_R_NS}}}embed", "")
                        elif loc == "imagedata":
                            rid = el.attrib.get(f"{{{_R_NS}}}id", "")
                        if not rid or rid in seen_rids or rid not in img_rels:
                            continue
                        media_path = img_rels[rid]
                        if media_path not in names:
                            continue
                        ext = Path(media_path).suffix.lower() or ".png"
                        if ext not in _ALLOWED_IMG_EXTS:
                            continue
                        seen_rids.add(rid)
                        cm_image_bytes.setdefault(cid, []).append((ext, zf.read(media_path)))

            anchors = _extract_docx_anchors(zf)
    except (OSError, zipfile.BadZipFile, ET.ParseError):
        return []

    saved_images: dict[str, list[str]] = {}
    if output_dir is not None and cm_image_bytes:
        imgs_dir = Path(output_dir) / "imgs"
        imgs_dir.mkdir(parents=True, exist_ok=True)
        for cid, blobs in cm_image_bytes.items():
            safe_cid = re.sub(r"[^A-Za-z0-9_-]", "_", str(cid))
            for seq, (ext, raw_bytes) in enumerate(blobs, start=1):
                fname = f"comment_{safe_cid}_{seq:02d}{ext}"
                (imgs_dir / fname).write_bytes(raw_bytes)
                saved_images.setdefault(cid, []).append(f"imgs/{fname}")

    raw_entries: dict[str, dict[str, Any]] = {}
    para_to_cid: dict[str, str] = {}
    raw_order: list[str] = []

    for c_el in cm_root:
        if _tag_local(c_el.tag) != "comment":
            continue
        cid = c_el.attrib.get(f"{{{_W_NS}}}id")
        if cid is None:
            continue
        author = (c_el.attrib.get(f"{{{_W_NS}}}author") or "").strip()
        date = (c_el.attrib.get(f"{{{_W_NS}}}date") or "").strip()

        para_ids: list[str] = []
        para_texts: list[str] = []
        for p in c_el.findall(f"{{{_W_NS}}}p"):
            pid = p.attrib.get(f"{{{_W14_NS}}}paraId") or ""
            if pid:
                para_ids.append(pid)
                para_to_cid[pid] = cid
            ptxt = _extract_w_para_text(p, include_strike=True)
            if ptxt:
                para_texts.append(ptxt)

        text = "\n".join(para_texts).strip()
        imgs = saved_images.get(cid, [])
        if not text and not imgs:
            continue

        resolved = any(done_para.get(pid, False) for pid in para_ids)
        raw_entries[cid] = {
            "cid": cid,
            "author": author,
            "date": date,
            "text": text,
            "resolved": resolved,
            "para_ids": para_ids,
            "parent_cid": None,
            "image_paths": imgs,
        }
        raw_order.append(cid)

    for entry in raw_entries.values():
        for pid in entry["para_ids"]:
            ppid = parent_para_of.get(pid)
            if ppid and ppid in para_to_cid and para_to_cid[ppid] != entry["cid"]:
                entry["parent_cid"] = para_to_cid[ppid]
                break

    def _root_cid(cid: str) -> str:
        seen: set[str] = set()
        cur = cid
        while cur in raw_entries and raw_entries[cur]["parent_cid"] and cur not in seen:
            seen.add(cur)
            cur = raw_entries[cur]["parent_cid"]
        return cur

    items_by_id: dict[str, CommentItem] = {}
    for cid in raw_order:
        ent = raw_entries[cid]
        if ent["parent_cid"] is not None:
            continue
        _, atxt, host_t, prev_t, next_t = anchors.get(cid, (10**9, "", "", "", ""))
        items_by_id[cid] = CommentItem(
            comment_id=cid,
            author=ent["author"],
            date=ent["date"],
            text=ent["text"],
            resolved=ent["resolved"],
            kind="comment",
            anchor_text=atxt,
            host_text=host_t,
            prev_text=prev_t,
            next_text=next_t,
            image_paths=list(ent["image_paths"]),
            source_backend="xml_docx_comments",
            source_label="docx_comment",
            source_id=f"docx_cm_{cid}",
        )

    for cid in raw_order:
        ent = raw_entries[cid]
        if ent["parent_cid"] is None:
            continue
        rcid = _root_cid(cid)
        if rcid in items_by_id:
            if ent["text"] or ent["image_paths"]:
                items_by_id[rcid].replies.append(
                    CommentReply(
                        author=ent["author"], date=ent["date"], text=ent["text"],
                        image_paths=ent["image_paths"],
                    )
                )
            if ent["image_paths"]:
                items_by_id[rcid].image_paths.extend(ent["image_paths"])
            if ent["resolved"]:
                items_by_id[rcid].resolved = True

    return sorted(
        items_by_id.values(),
        key=lambda t: (anchors.get(t.comment_id, (10**9, "", "", "", ""))[0], int(t.comment_id) if t.comment_id.isdigit() else 10**9),
    )


def _load_word_com_positions(pdf_path: Path | None) -> list[dict[str, Any]]:
    if pdf_path is None:
        return []
    sidecar = pdf_path.with_suffix(".word_comments.json")
    if not sidecar.is_file():
        return []
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def link_docx_comments(
    doc: dict[str, Any],
    docx_path: str | Path,
    *,
    pdf_path: str | Path | None = None,
    output_dir: Path | None = None,
) -> list[tuple[CommentItem, int | None, int | None, list[float] | None]]:
    """Extract and link DOCX comments to blocks via Word COM coords -> PyMuPDF bridge -> 3-tier text."""
    items = extract_docx_comments(docx_path, output_dir=output_dir)
    if not items:
        return []

    blocks: list[dict[str, Any]] = doc.get("blocks") or []
    sentinel_map = _extract_and_strip_comment_markers(blocks)
    pages_by_no = {
        int(p["page_no"]): (p.get("width"), p.get("height"))
        for p in (doc.get("pages") or [])
        if isinstance(p, dict) and p.get("page_no") is not None
    }
    has_pdf_bboxes = any(
        (b.get("provenance") or {}).get("bbox") for b in blocks
    )

    pdf_p = Path(pdf_path).resolve() if pdf_path else None
    com_entries = _load_word_com_positions(pdf_p)
    used_com: set[int] = set()
    image_authors = Counter(
        compact_text(item.author) for item in items if item.image_paths and not item.text.strip()
    )

    fitz_doc = None
    if pdf_p and pdf_p.is_file():
        try:
            import pymupdf

            fitz_doc = pymupdf.open(str(pdf_p))
        except (ImportError, OSError, RuntimeError, ValueError):
            fitz_doc = None

    def _find_com_pos(item: CommentItem) -> tuple[int, float, float] | None:
        if not com_entries:
            return None
        ct = compact_text(item.text)[:40]
        ca = compact_text(item.author)
        if not item.text.strip() and item.image_paths:
            if not ca or image_authors[ca] != 1:
                return None
            # Word COM represents an image-only comment with an object placeholder.
            candidates = [
                (idx, entry)
                for idx, entry in enumerate(com_entries)
                if idx not in used_com
                and compact_text(entry.get("author") or "") == ca
                and (entry.get("text") or "").strip() in {"", "/", "\x01", "\ufffc"}
            ]
            if len(candidates) != 1:
                return None
            ci, ent = candidates[0]
            anchor = compact_text(ent.get("anchor") or "")
            if anchor and anchor != compact_text(item.anchor_text):
                return None
            used_com.add(ci)
            return (int(ent["page_no"]), float(ent["x_pt"]), float(ent["y_pt"]))
        for ci, ent in enumerate(com_entries):
            if ci in used_com:
                continue
            ec = compact_text(str(ent.get("text") or ""))[:40]
            ea = compact_text(str(ent.get("author") or ""))
            if ct and ec and (ct == ec or ct in ec or ec in ct) and (not ca or not ea or ca == ea):
                used_com.add(ci)
                return (int(ent["page_no"]), float(ent["x_pt"]), float(ent["y_pt"]))
        return None

    results: list[tuple[CommentItem, int | None, int | None, list[float] | None]] = []
    last_page = 1
    last_idx = 0

    try:
        for item in items:
            tgt_idx: int | None = None
            res_page: int | None = None
            res_bbox: list[float] | None = None

            # Priority 0 (Docling 100% deterministic): exact `⟦CM:<id>⟧` sentinel injected before Docling
            if item.comment_id in sentinel_map:
                tgt_idx = sentinel_map[item.comment_id]

            # Priority 1: Exact Word COM (page_no, x_pt, y_pt) -> refine to anchor rect on same page -> Paddle bbox
            com_pos = _find_com_pos(item)
            if com_pos is not None and fitz_doc is not None:
                c_pno, x_pt, y_pt = com_pos
                if 1 <= c_pno <= len(fitz_doc):
                    pg = fitz_doc[c_pno - 1]
                    pw, ph = pages_by_no.get(c_pno, (float(pg.rect.width), float(pg.rect.height)))
                    best_rect = (x_pt, y_pt, x_pt + 20.0, y_pt + 12.0)
                    if item.anchor_text:
                        candidates = dict.fromkeys(item.anchor_text[:n].strip() for n in (120, 60, 24))
                        for q_clean in candidates:
                            if len(q_clean) < 2:
                                continue
                            try:
                                hits = pg.search_for(q_clean)
                            except (RuntimeError, ValueError):
                                hits = []
                            if not hits and q_clean == item.anchor_text.strip():
                                # Word may export vertical text as one character per PDF line.
                                hits = [
                                    pymupdf.Rect(block[:4])
                                    for block in pg.get_text("blocks")
                                    if block[4].splitlines() == list(q_clean) and block[3] - block[1] > block[2] - block[0]
                                ]
                            near = [
                                r for r in hits
                                if abs(float(r.y0) - y_pt) <= 36.0 and abs(float(r.x0) - x_pt) <= 140.0
                            ]
                            if near:
                                r0 = min(
                                    near,
                                    key=lambda r: abs(float(r.y0) - y_pt) * 2.0 + abs(float(r.x0) - x_pt),
                                )
                                best_rect = (float(r0.x0), float(r0.y0), float(r0.x1), float(r0.y1))
                                break
                    scaled = scale_pdf_rect_to_page(
                        best_rect,
                        float(pg.rect.width),
                        float(pg.rect.height),
                        pw,
                        ph,
                    )
                    if tgt_idx is None and has_pdf_bboxes:
                        tgt_idx = match_block_by_bbox(blocks, c_pno, scaled)
                    res_page = c_pno
                    res_bbox = scaled

            # Priority 2: PyMuPDF digital PDF text search -> Paddle bbox
            if tgt_idx is None and res_page is None and fitz_doc is not None and has_pdf_bboxes:
                found = find_text_rect_in_pdf(
                    fitz_doc,
                    [item.host_text, item.anchor_text],
                    min_page=last_page,
                )
                if found is not None:
                    f_pno, f_rect, pdf_w, pdf_h = found
                    pw, ph = pages_by_no.get(f_pno, (pdf_w, pdf_h))
                    scaled = scale_pdf_rect_to_page(f_rect, pdf_w, pdf_h, pw, ph)
                    tgt_idx = match_block_by_bbox(blocks, f_pno, scaled)
                    res_page = f_pno
                    res_bbox = scaled

            # Priority 3: 3-tier text + (prev, host, next) context matching (Docling primary, Paddle fallback)
            if tgt_idx is None:
                tgt_idx = match_block_by_text(
                    blocks,
                    host_text=item.host_text,
                    anchor_text=item.anchor_text,
                    prev_text=item.prev_text,
                    next_text=item.next_text,
                    min_idx=last_idx,
                )

            if tgt_idx is not None:
                last_idx = tgt_idx
                t_pno = (blocks[tgt_idx].get("provenance") or {}).get("page_no")
                if res_page is None and t_pno is not None:
                    res_page = int(t_pno)
                if res_page is not None:
                    last_page = max(last_page, res_page)
            elif res_page is None and pages_by_no and has_pdf_bboxes:
                res_page = last_page

            results.append((item, tgt_idx, res_page, res_bbox))
    finally:
        if fitz_doc is not None:
            fitz_doc.close()

    return results
