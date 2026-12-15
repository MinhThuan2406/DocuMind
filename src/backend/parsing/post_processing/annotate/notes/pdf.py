"""PDF Sticky Notes, Markup Comments, and non-duplicated FreeText annotations via PyMuPDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.parsing.post_processing.annotate.notes.linker import (
    match_block_by_bbox,
    scale_pdf_rect_to_page,
)
from backend.parsing.post_processing.annotate.notes.schema import (
    CommentItem,
    CommentReply,
    clean_ws,
    compact_text,
    searchable_block_text,
)

_COMMENT_ANNOT_TYPES = {"Text", "Highlight", "Underline", "Squiggly", "StrikeOut", "FreeText"}


def _is_freetext_already_in_blocks(
    text: str,
    page_no: int,
    blocks: list[dict[str, Any]],
) -> bool:
    """Return True if a FreeText annotation's text was already OCR'd into a block on `page_no`."""
    needle = compact_text(text)[:40]
    if len(needle) < 4:
        return False
    for blk in blocks:
        if (blk.get("provenance") or {}).get("page_no") != page_no:
            continue
        if needle in compact_text(searchable_block_text(blk)):
            return True
    return False


def link_pdf_comments(
    doc: dict[str, Any],
    pdf_path: str | Path,
) -> list[tuple[CommentItem, int | None, int | None, list[float] | None]]:
    """Extract PDF Sticky Notes / Markup Comments (skipping Popup & duplicate FreeText) and link by 2D bbox."""
    src = Path(pdf_path)
    if not src.exists() or src.suffix.lower() != ".pdf":
        return []

    try:
        import pymupdf

        fitz_doc = pymupdf.open(str(src))
    except Exception:
        return []

    blocks: list[dict[str, Any]] = doc.get("blocks") or []
    pages_by_no = {
        int(p["page_no"]): (p.get("width"), p.get("height"))
        for p in (doc.get("pages") or [])
        if isinstance(p, dict) and p.get("page_no") is not None
    }

    results: list[tuple[CommentItem, int | None, int | None, list[float] | None]] = []
    try:
        for p_idx in range(len(fitz_doc)):
            page_no = p_idx + 1
            page = fitz_doc[p_idx]
            pdf_w = float(page.rect.width)
            pdf_h = float(page.rect.height)
            pw, ph = pages_by_no.get(page_no, (pdf_w, pdf_h))

            raw_annots: list[dict[str, Any]] = []
            for annot in page.annots() or []:
                atype = annot.type[1] if annot.type else ""
                if atype not in _COMMENT_ANNOT_TYPES:
                    continue
                info = annot.info or {}
                content = clean_ws(info.get("content") or "")
                if not content:
                    continue
                if atype == "FreeText" and _is_freetext_already_in_blocks(content, page_no, blocks):
                    continue

                author = (info.get("title") or "").strip()
                date = (info.get("creationDate") or info.get("modDate") or "").strip()
                r = annot.rect * page.rotation_matrix if page.rotation else annot.rect
                pdf_rect = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))

                anchor_text = ""
                if atype in ("Highlight", "Underline", "Squiggly", "StrikeOut"):
                    try:
                        anchor_text = clean_ws(page.get_text("text", clip=annot.rect))
                    except Exception:
                        anchor_text = ""

                irt = getattr(annot, "irt_xref", 0) or 0
                raw_annots.append({
                    "xref": int(annot.xref),
                    "irt": int(irt),
                    "atype": atype,
                    "author": author,
                    "date": date,
                    "content": content,
                    "anchor": anchor_text,
                    "rect": pdf_rect,
                })

            if not raw_annots:
                continue

            by_xref: dict[int, tuple[CommentItem, list[float]]] = {}
            ordered_roots: list[tuple[CommentItem, list[float]]] = []

            for ent in raw_annots:
                if ent["irt"]:
                    continue
                scaled = scale_pdf_rect_to_page(ent["rect"], pdf_w, pdf_h, pw, ph)
                kind = "sticky_note" if ent["atype"] == "Text" else "comment"
                ci = CommentItem(
                    comment_id=f"pdf_p{page_no}_{ent['xref']}",
                    author=ent["author"],
                    date=ent["date"],
                    text=ent["content"],
                    resolved=False,
                    kind=kind,
                    anchor_text=ent["anchor"][:140] if ent["anchor"] else "",
                    host_text=ent["anchor"],
                    page_no=page_no,
                    pdf_rect=ent["rect"],
                    source_backend="pdf_annots",
                    source_label=f"pdf_{ent['atype'].lower()}",
                    source_id=f"pdf_p{page_no}_xref_{ent['xref']}",
                )
                by_xref[ent["xref"]] = (ci, scaled)
                ordered_roots.append((ci, scaled))

            for ent in raw_annots:
                if not ent["irt"]:
                    continue
                parent = by_xref.get(ent["irt"])
                if parent is not None:
                    parent[0].replies.append(
                        CommentReply(author=ent["author"], date=ent["date"], text=ent["content"])
                    )
                else:
                    # Orphan reply -> keep as standalone comment so nothing is dropped
                    scaled = scale_pdf_rect_to_page(ent["rect"], pdf_w, pdf_h, pw, ph)
                    ci = CommentItem(
                        comment_id=f"pdf_p{page_no}_{ent['xref']}",
                        author=ent["author"],
                        date=ent["date"],
                        text=ent["content"],
                        resolved=False,
                        kind="sticky_note" if ent["atype"] == "Text" else "comment",
                        page_no=page_no,
                        pdf_rect=ent["rect"],
                        source_backend="pdf_annots",
                        source_label=f"pdf_{ent['atype'].lower()}",
                        source_id=f"pdf_p{page_no}_xref_{ent['xref']}",
                    )
                    ordered_roots.append((ci, scaled))

            for ci, scaled in ordered_roots:
                tgt_idx = match_block_by_bbox(blocks, page_no, scaled)
                results.append((ci, tgt_idx, page_no, scaled))
    finally:
        fitz_doc.close()

    return results
