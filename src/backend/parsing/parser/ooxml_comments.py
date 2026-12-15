"""OOXML comment extraction for PPTX (Modern p188 + Classic p:cmLst) and DOCX (`word/comments.xml`)."""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"
_W15_NS = "http://schemas.microsoft.com/office/word/2012/wordml"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[\s/|:：\-—–·•.,;!?()（）\[\]【】「」『』]+")


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def extract_external_image_links(zf: zipfile.ZipFile, part_path: str) -> list[tuple[str, str]]:
    """Return `[(rId, target), ...]` for external image relationships (`TargetMode="External"`)."""
    import posixpath

    parent = posixpath.dirname(part_path)
    base = posixpath.basename(part_path)
    rels_path = posixpath.join(parent, "_rels", f"{base}.rels")
    if rels_path not in zf.namelist():
        return []
    try:
        root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return []
    out: list[tuple[str, str]] = []
    for rel in root:
        if _tag_local(rel.tag) != "Relationship":
            continue
        if rel.attrib.get("TargetMode") != "External":
            continue
        if "image" not in (rel.attrib.get("Type") or "").lower():
            continue
        target = (rel.attrib.get("Target") or "").strip()
        rid = (rel.attrib.get("Id") or "").strip()
        if target:
            out.append((rid, target))
    return out


_ALLOWED_EXT_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".svg"})


def resolve_external_image_asset(
    source_dir: Path | None,
    target: str,
    output_dir: Path,
    stem_prefix: str,
    seq: int,
) -> str:
    """Safely resolve a relative sibling image path within `source_dir` and copy it into `output_dir/imgs/`.

    Rejects URL schemes, absolute paths, and `..` traversal outside `source_dir`. Returns the copied
    relative POSIX path (e.g. `imgs/docx_ext_0001.png`) or `""` when unresolved.
    """
    import shutil
    from urllib.parse import unquote

    if source_dir is None:
        return ""
    raw = (target or "").strip()
    if not raw or raw.startswith(("/", "\\")):
        return ""
    lower = raw.lower()
    if ":" in lower.split("/", 1)[0]:
        return ""
    rel_clean = unquote(raw).replace("\\", "/")
    if rel_clean.startswith("/"):
        return ""
    base = source_dir.resolve()
    cand = (base / rel_clean).resolve()
    try:
        cand.relative_to(base)
    except ValueError:
        return ""
    if not cand.is_file() or cand.suffix.lower() not in _ALLOWED_EXT_IMAGE_SUFFIXES:
        return ""
    ext = cand.suffix.lower() or ".png"
    rel_out = Path("imgs") / f"{stem_prefix}_{seq:04d}{ext}"
    dst = output_dir / rel_out
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cand, dst)
    return rel_out.as_posix()


def _compact(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    return _PUNCT_STRIP_RE.sub("", norm)


@dataclass
class CommentReply:
    author: str
    date: str
    text: str


@dataclass
class CommentThread:
    comment_id: str
    author: str
    date: str
    text: str
    resolved: bool = False
    anchor_text: str = ""
    context_text: str = ""
    shape_id: str = ""
    replies: list[CommentReply] = field(default_factory=list)


# ---------------------------------------------------------------------------
# PPTX Comments (Modern p188 + Classic p:cmLst)
# ---------------------------------------------------------------------------


def load_pptx_authors(zf: zipfile.ZipFile) -> dict[str, str]:
    """Load author ID -> display name map from `ppt/authors.xml` (modern) and `ppt/commentAuthors.xml` (classic)."""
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
            loc = _tag_local(el.tag)
            if loc in ("author", "cmAuthor"):
                aid = el.attrib.get("id", "")
                name = (el.attrib.get("name") or el.attrib.get("initials") or "").strip()
                if aid and name:
                    authors[aid] = name
    return authors


def _extract_txbody_paragraphs(tx_body: ET.Element) -> str:
    paras: list[str] = []
    for p in tx_body:
        if _tag_local(p.tag) != "p":
            continue
        parts: list[str] = []
        for el in p.iter():
            loc = _tag_local(el.tag)
            if loc == "t" and el.text:
                parts.append(el.text)
            elif loc == "br":
                parts.append("\n")
        line = "".join(parts).strip()
        if line:
            paras.append(line)
    return "\n".join(paras).strip()


def extract_pptx_slide_comments(
    zf: zipfile.ZipFile,
    slide_rels: dict[str, tuple[str, str]],
    authors_map: dict[str, str],
) -> list[CommentThread]:
    """Extract all Modern (`p188:cmLst`) and Classic (`p:cmLst`) comment threads linked to a slide."""
    names = set(zf.namelist())
    threads: list[CommentThread] = []

    for rtype, target in slide_rels.values():
        if "comment" not in rtype.lower() or target not in names:
            continue
        try:
            root = ET.fromstring(zf.read(target))
        except ET.ParseError:
            continue

        for cm in root:
            if _tag_local(cm.tag) != "cm":
                continue

            cid = cm.attrib.get("id") or cm.attrib.get("idx") or str(len(threads) + 1)
            aid = cm.attrib.get("authorId", "")
            author = authors_map.get(aid, aid)
            date = cm.attrib.get("created") or cm.attrib.get("dt") or ""
            status = (cm.attrib.get("status") or "").strip().lower()
            resolved = status in ("resolved", "closed", "done")

            # Shape anchor (`<ac:spMk id="..."/>`) in modern comments
            shape_id = ""
            for el in cm.iter():
                if _tag_local(el.tag) == "spMk" and el.attrib.get("id"):
                    shape_id = el.attrib["id"]
                    break

            # Extract top-level comment text (modern: `<p188:txBody>`, classic: `<p:text>`)
            text = ""
            for ch in cm:
                loc = _tag_local(ch.tag)
                if loc == "txBody":
                    text = _extract_txbody_paragraphs(ch)
                    break
                if loc == "text" and ch.text:
                    text = ch.text.strip()
                    break

            # Extract replies (`<p188:replyLst><p188:reply>`)
            replies: list[CommentReply] = []
            for ch in cm:
                if _tag_local(ch.tag) != "replyLst":
                    continue
                for rep in ch:
                    if _tag_local(rep.tag) != "reply":
                        continue
                    r_aid = rep.attrib.get("authorId", "")
                    r_author = authors_map.get(r_aid, r_aid)
                    r_date = rep.attrib.get("created") or ""
                    r_text = ""
                    for rch in rep:
                        if _tag_local(rch.tag) == "txBody":
                            r_text = _extract_txbody_paragraphs(rch)
                            break
                    if r_text:
                        replies.append(CommentReply(author=r_author, date=r_date, text=r_text))

            if text or replies:
                threads.append(
                    CommentThread(
                        comment_id=cid,
                        author=author,
                        date=date,
                        text=text,
                        resolved=resolved,
                        shape_id=shape_id,
                        replies=replies,
                    )
                )

    return threads


# ---------------------------------------------------------------------------
# DOCX Comments (`word/comments.xml` + `word/commentsExtended.xml` + anchors)
# ---------------------------------------------------------------------------


def _extract_docx_anchors(zf: zipfile.ZipFile) -> dict[str, tuple[int, str, str]]:
    """Scan `word/document.xml` for comment range anchors.

    Returns `{comment_id: (doc_order, anchor_text, enclosing_paragraph_text)}`.
    """
    if "word/document.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("word/document.xml"))
    except ET.ParseError:
        return {}

    active: set[str] = set()
    anchor_parts: dict[str, list[str]] = {}
    context_text: dict[str, str] = {}
    doc_order: dict[str, int] = {}
    seq = 0

    def _p_text(p_el: ET.Element) -> str:
        parts = [
            unicodedata.normalize("NFKC", el.text)
            for el in p_el.iter()
            if _tag_local(el.tag) == "t" and el.text
        ]
        return _WS_RE.sub(" ", "".join(parts)).strip()

    def _walk(node: ET.Element, cur_para_text: str) -> None:
        nonlocal seq
        loc = _tag_local(node.tag)
        if loc == "p":
            cur_para_text = _p_text(node)
        elif loc == "commentRangeStart":
            cid = node.attrib.get(f"{{{_W_NS}}}id")
            if cid is not None:
                active.add(cid)
                anchor_parts.setdefault(cid, [])
                if cid not in doc_order:
                    seq += 1
                    doc_order[cid] = seq
                if cur_para_text and cid not in context_text:
                    context_text[cid] = cur_para_text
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
                if cur_para_text and cid not in context_text:
                    context_text[cid] = cur_para_text
        elif loc == "t" and node.text and active:
            txt = unicodedata.normalize("NFKC", node.text)
            for cid in active:
                anchor_parts[cid].append(txt)

        for ch in node:
            _walk(ch, cur_para_text)

    body = root.find(f"{{{_W_NS}}}body")
    _walk(body if body is not None else root, "")

    out: dict[str, tuple[int, str, str]] = {}
    for cid, parts in anchor_parts.items():
        atxt = _WS_RE.sub(" ", "".join(parts)).strip()
        out[cid] = (doc_order.get(cid, 10**9), atxt, context_text.get(cid, ""))
    return out


def extract_docx_comments(docx_path: str | Path) -> list[CommentThread]:
    """Extract threaded comments (with authors, dates, resolved status, and anchors) from a `.docx` file."""
    src = Path(docx_path)
    if not src.exists() or src.suffix.lower() != ".docx":
        return []

    try:
        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            if "word/comments.xml" not in names:
                return []

            cm_root = ET.fromstring(zf.read("word/comments.xml"))

            # Read threading (`paraIdParent`) and resolved status (`done="1"`) from commentsExtended.xml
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

            anchors = _extract_docx_anchors(zf)
    except (OSError, zipfile.BadZipFile, ET.ParseError):
        return []

    # Parse raw comment entries & map every paragraph's w14:paraId -> comment_id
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
            ptxt = "".join(t.text for t in p.iter() if _tag_local(t.tag) == "t" and t.text).strip()
            if ptxt:
                para_texts.append(ptxt)

        text = "\n".join(para_texts).strip()
        if not text:
            continue

        resolved = any(done_para.get(pid, False) for pid in para_ids)
        parent_cid: str | None = None
        for pid in para_ids:
            ppid = parent_para_of.get(pid)
            if ppid and ppid in para_to_cid and para_to_cid[ppid] != cid:
                parent_cid = para_to_cid[ppid]
                break

        raw_entries[cid] = {
            "cid": cid,
            "author": author,
            "date": date,
            "text": text,
            "resolved": resolved,
            "para_ids": para_ids,
            "parent_cid": parent_cid,
        }
        raw_order.append(cid)

    # Second pass for parent_cid in case a reply appeared before its parent in comments.xml
    for entry in raw_entries.values():
        if entry["parent_cid"] is None:
            for pid in entry["para_ids"]:
                ppid = parent_para_of.get(pid)
                if ppid and ppid in para_to_cid and para_to_cid[ppid] != entry["cid"]:
                    entry["parent_cid"] = para_to_cid[ppid]
                    break

    # Build top-level threads and attach replies (collapsing nested replies onto root thread)
    def _root_cid(cid: str) -> str:
        seen: set[str] = set()
        cur = cid
        while cur in raw_entries and raw_entries[cur]["parent_cid"] and cur not in seen:
            seen.add(cur)
            cur = raw_entries[cur]["parent_cid"]
        return cur

    threads_by_id: dict[str, CommentThread] = {}
    for cid in raw_order:
        ent = raw_entries[cid]
        if ent["parent_cid"] is not None:
            continue
        _, atxt, ctxt = anchors.get(cid, (10**9, "", ""))
        threads_by_id[cid] = CommentThread(
            comment_id=cid,
            author=ent["author"],
            date=ent["date"],
            text=ent["text"],
            resolved=ent["resolved"],
            anchor_text=atxt,
            context_text=ctxt,
        )

    for cid in raw_order:
        ent = raw_entries[cid]
        if ent["parent_cid"] is None:
            continue
        rcid = _root_cid(cid)
        if rcid in threads_by_id:
            threads_by_id[rcid].replies.append(
                CommentReply(author=ent["author"], date=ent["date"], text=ent["text"])
            )
            if ent["resolved"]:
                threads_by_id[rcid].resolved = True

    ordered_threads = sorted(
        threads_by_id.values(),
        key=lambda t: (anchors.get(t.comment_id, (10**9, "", ""))[0], int(t.comment_id) if t.comment_id.isdigit() else 10**9),
    )
    return ordered_threads


def _build_comment_block(
    thread: CommentThread,
    *,
    page_no: int | None,
    heading_path: list[str],
    source_backend: str,
    source_label: str,
    source_id: str,
) -> dict[str, Any]:
    return {
        "id": "b_0000",
        "order": 0,
        "type": "comment",
        "heading_path": list(heading_path),
        "text": thread.text,
        "payload": {
            "comment_id": thread.comment_id,
            "author": thread.author,
            "date": thread.date,
            "resolved": thread.resolved,
            "anchor_text": thread.anchor_text[:140] if thread.anchor_text else "",
            "replies": [
                {"author": r.author, "date": r.date, "text": r.text}
                for r in thread.replies
            ],
        },
        "enrichment": None,
        "provenance": {
            "page_no": page_no,
            "page_end": None,
            "bbox": None,
            "source_backend": source_backend,
            "source_label": source_label,
            "source_id": source_id,
        },
        "include_in_markdown": True,
    }


def _block_searchable_text(blk: dict[str, Any]) -> str:
    parts = [blk.get("text") or ""]
    payload = blk.get("payload") or {}
    for k in ("markdown", "latex", "caption"):
        v = payload.get(k)
        if isinstance(v, str) and v:
            parts.append(v)
    if blk.get("type") == "list":
        for it in payload.get("items") or []:
            if isinstance(it, dict) and it.get("text"):
                parts.append(it["text"])
    return " ".join(parts)


def attach_docx_comments(unified: dict[str, Any], docx_path: str | Path) -> int:
    """Extract OOXML comments from `docx_path` and attach them to their matched pages in `unified`."""
    threads = extract_docx_comments(docx_path)
    if not threads:
        return 0

    blocks: list[dict[str, Any]] = list(unified.get("blocks") or [])
    page_corpus: dict[int, str] = {}
    page_last_heading: dict[int, list[str]] = {}
    pages_order: list[int] = []

    for blk in blocks:
        pno = (blk.get("provenance") or {}).get("page_no")
        if pno is not None:
            pno_i = int(pno)
            if pno_i not in page_corpus:
                pages_order.append(pno_i)
                page_corpus[pno_i] = ""
            page_corpus[pno_i] += " " + _block_searchable_text(blk)
            if blk.get("heading_path"):
                page_last_heading[pno_i] = list(blk["heading_path"])

    compact_pages = {p: _compact(txt) for p, txt in page_corpus.items()}

    def _match_page(thread: CommentThread, min_page: int | None) -> int | None:
        if not pages_order:
            return None
        candidates = [p for p in pages_order if min_page is None or p >= min_page] or pages_order
        for probe in (thread.anchor_text, thread.context_text):
            cp = _compact(probe)
            if len(cp) < 3:
                continue
            # Prefer exact substring match (truncated to 40 chars for multi-line anchors)
            needle = cp[:40]
            for p in candidates:
                if needle in compact_pages[p]:
                    return p
            # Fallback: try all pages in case page order wasn't strictly monotonic
            for p in pages_order:
                if needle in compact_pages[p]:
                    return p
        return None

    # First pass: match each comment to its page; preserve monotonic order for unmatched ones
    matched_pages: list[int | None] = []
    last_matched: int | None = None
    for th in threads:
        mp = _match_page(th, last_matched)
        matched_pages.append(mp)
        if mp is not None:
            last_matched = mp

    fallback_page = pages_order[-1] if pages_order else None
    resolved_pages: list[int | None] = []
    cur_p = pages_order[0] if pages_order else None
    for mp in matched_pages:
        if mp is not None:
            cur_p = mp
        resolved_pages.append(cur_p if cur_p is not None else fallback_page)

    comments_by_page: dict[int | None, list[dict[str, Any]]] = {}
    for idx, (th, pno) in enumerate(zip(threads, resolved_pages), start=1):
        hpath = page_last_heading.get(pno, []) if pno is not None else []
        cblk = _build_comment_block(
            th,
            page_no=pno,
            heading_path=hpath,
            source_backend="xml_docx_comments",
            source_label="docx_comment",
            source_id=f"docx_cm_{th.comment_id or idx}",
        )
        comments_by_page.setdefault(pno, []).append(cblk)

    # Insert each page's comment blocks right after the last block of that page
    if not pages_order:
        blocks.extend(comments_by_page.get(None, []))
    else:
        last_idx_for_page: dict[int, int] = {}
        for i, blk in enumerate(blocks):
            pno = (blk.get("provenance") or {}).get("page_no")
            if pno is not None:
                last_idx_for_page[int(pno)] = i

        new_blocks: list[dict[str, Any]] = []
        emitted_pages: set[int] = set()
        for i, blk in enumerate(blocks):
            new_blocks.append(blk)
            pno = (blk.get("provenance") or {}).get("page_no")
            if pno is not None and last_idx_for_page.get(int(pno)) == i:
                pno_i = int(pno)
                if pno_i in comments_by_page:
                    new_blocks.extend(comments_by_page[pno_i])
                    emitted_pages.add(pno_i)
        for pno_k, cblks in comments_by_page.items():
            if pno_k not in emitted_pages:
                new_blocks.extend(cblks)
        blocks = new_blocks

    for idx, blk in enumerate(blocks, start=1):
        blk["id"] = f"b_{idx:04d}"
        blk["order"] = idx
    unified["blocks"] = blocks
    return len(threads)

