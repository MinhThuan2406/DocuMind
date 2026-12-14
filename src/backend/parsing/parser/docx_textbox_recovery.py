"""Recover text lost to overlapping DOCX textboxes when a `.docx` is parsed via PDF/OCR."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from backend.parsing.parser.unify import _normalize_text

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
_NS = {"w": _W_NS, "wp": _WP_NS}

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[\s/|:：\-—–·•.,;!?()（）\[\]【】「」『』]+")


@dataclass(frozen=True)
class _DocxTextbox:
    segment: int
    order_idx: int
    x1: int
    y1: int
    x2: int
    y2: int
    text: str

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


def _compact(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", _normalize_text(text or "")).lower()


def _overlap_ratio(a: _DocxTextbox, b: _DocxTextbox) -> float:
    ix = min(a.x2, b.x2) - max(a.x1, b.x1)
    iy = min(a.y2, b.y2) - max(a.y1, b.y1)
    if ix <= 0 or iy <= 0:
        return 0.0
    min_area = min(a.area, b.area)
    if min_area <= 0:
        return 0.0
    return (ix * iy) / min_area


def _char_recall(needle: str, haystack: str) -> float:
    """Fraction of characters in `needle` (compact) that appear in `haystack` (multiset overlap)."""
    nc = _compact(needle)
    hc = _compact(haystack)
    if not nc or not hc:
        return 0.0
    if nc in hc:
        return 1.0
    counts: dict[str, int] = {}
    for ch in hc:
        counts[ch] = counts.get(ch, 0) + 1
    matched = 0
    for ch in nc:
        if counts.get(ch, 0) > 0:
            matched += 1
            counts[ch] -= 1
    return matched / len(nc)


def _iter_anchors_no_fallback(elem: ET.Element):
    """Yield `wp:anchor` elements while skipping `mc:Fallback` to avoid VML duplicates."""
    for ch in elem:
        if ch.tag.endswith("}Fallback"):
            continue
        if ch.tag == f"{{{_WP_NS}}}anchor":
            yield ch
        else:
            yield from _iter_anchors_no_fallback(ch)


def _extract_overlapping_textbox_clusters(docx_path: Path, *, min_overlap: float = 0.12) -> list[list[_DocxTextbox]]:
    """Extract connected clusters (size >= 2) of overlapping single textboxes from `word/document.xml`."""
    try:
        with zipfile.ZipFile(docx_path) as zf:
            if "word/document.xml" not in zf.namelist():
                return []
            xml_bytes = zf.read("word/document.xml")
    except (OSError, zipfile.BadZipFile):
        return []

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    body = root.find("w:body", _NS)
    if body is None:
        return []

    boxes: list[_DocxTextbox] = []
    seg = 1
    order_idx = 0
    for child in body:
        for anc in _iter_anchors_no_fallback(child):
            txbxs = anc.findall(".//w:txbxContent", _NS)
            # Only single textboxes (skip multi-shape diagrams and embedded tables)
            if len(txbxs) != 1 or txbxs[0].find(".//w:tbl", _NS) is not None:
                continue
            paras = [
                _WS_RE.sub(" ", "".join(p.itertext())).strip()
                for p in txbxs[0].findall(".//w:p", _NS)
            ]
            txt = _normalize_text("\n".join(p for p in paras if p)).strip()
            if not txt:
                continue

            pos_h = anc.find("wp:positionH/wp:posOffset", _NS)
            pos_v = anc.find("wp:positionV/wp:posOffset", _NS)
            ext = anc.find("wp:extent", _NS)
            if pos_h is None or pos_v is None or ext is None or pos_h.text is None or pos_v.text is None:
                continue
            try:
                x = int(pos_h.text)
                y = int(pos_v.text)
                w = int(ext.attrib["cx"])
                h = int(ext.attrib["cy"])
            except (ValueError, KeyError):
                continue
            if w <= 0 or h <= 0:
                continue
            order_idx += 1
            boxes.append(_DocxTextbox(seg, order_idx, x, y, x + w, y + h, txt))

        has_br = any(
            br.attrib.get(f"{{{_W_NS}}}type") == "page"
            for br in child.findall(".//w:br", _NS)
        )
        has_sect = child.find(".//w:sectPr", _NS) is not None
        if has_br or has_sect:
            seg += 1

    if len(boxes) < 2:
        return []

    # Group by segment and build connected components of significantly overlapping boxes
    by_seg: dict[int, list[_DocxTextbox]] = {}
    for b in boxes:
        by_seg.setdefault(b.segment, []).append(b)

    clusters: list[list[_DocxTextbox]] = []
    for seg_boxes in by_seg.values():
        n = len(seg_boxes)
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if _overlap_ratio(seg_boxes[i], seg_boxes[j]) >= min_overlap:
                    adj[i].append(j)
                    adj[j].append(i)
        visited = [False] * n
        for i in range(n):
            if visited[i] or not adj[i]:
                continue
            comp: list[_DocxTextbox] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(seg_boxes[cur])
                for nb in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            if len(comp) >= 2:
                comp.sort(key=lambda b: b.order_idx)
                clusters.append(comp)
    return clusters


def _line_or_block_match(tb_text: str, btxt: str) -> bool:
    """Return True if `tb_text` closely matches `btxt` or one of its lines (guards against long unrelated paragraphs)."""
    tc = _compact(tb_text)
    if len(tc) < 3 or not btxt:
        return False
    lines = [ln.strip() for ln in btxt.splitlines() if ln.strip()]
    candidates = [btxt] if len(lines) <= 1 else [btxt, *lines]
    for cand in candidates:
        cc = _compact(cand)
        if not cc:
            continue
        if tc == cc:
            return True
        if tc in cc and len(tc) / len(cc) >= 0.45:
            return True
        if _char_recall(tb_text, cand) >= 0.85 and 0.45 <= (len(tc) / len(cc)) <= 1.8:
            return True
    return False


def _garbled_overlap_score(comp: list[_DocxTextbox], cand: str) -> float:
    """Score how well a short garbled OCR line/block `cand` represents the merged glyphs of `comp`."""
    cc = _compact(cand)
    if len(cc) < 4:
        return 0.0
    total_len = sum(len(_compact(tb.text)) for tb in comp)
    if total_len <= 0 or len(cc) > max(total_len * 1.6, 40):
        return 0.0
    recalls = [_char_recall(tb.text, cand) for tb in comp]
    strong = [r for r in recalls if r >= 0.35]
    if len(strong) < 2:
        return 0.0
    # Precision: fraction of characters in `cand` that belong to the union of `comp`
    union_text = "".join(tb.text for tb in comp)
    prec = _char_recall(cand, union_text)
    if prec < 0.55:
        return 0.0
    avg_rec = sum(strong) / len(comp)
    return 2 * prec * avg_rec / (prec + avg_rec)


def _text_present_on_page(target_text: str, page_blocks: list[dict[str, Any]]) -> bool:
    tc = _compact(target_text)
    if not tc:
        return True
    for blk in page_blocks:
        btxt = blk.get("text") or ""
        if not btxt:
            continue
        if tc in _compact(btxt) or _line_or_block_match(target_text, btxt):
            return True
    return False


def _make_recovered_block(template_blk: dict[str, Any], text: str) -> dict[str, Any]:
    prov = dict(template_blk.get("provenance") or {})
    prov["source_backend"] = "xml_docx_recovery"
    prov["source_label"] = "overlapping_textbox"
    prov["source_id"] = ""
    return {
        "id": "b_0000",
        "order": 0,
        "type": "paragraph",
        "heading_path": list(template_blk.get("heading_path") or []),
        "text": text,
        "payload": {},
        "enrichment": None,
        "provenance": prov,
        "include_in_markdown": True,
    }


def _dedupe_clusters_by_texts(clusters: list[list[_DocxTextbox]]) -> list[list[_DocxTextbox]]:
    """Keep clusters distinct per `(segment, tuple_of_texts)` so off-page clones don't duplicate."""
    seen: set[tuple[int, tuple[str, ...]]] = set()
    out: list[list[_DocxTextbox]] = []
    for comp in clusters:
        key = (comp[0].segment, tuple(sorted(_compact(b.text) for b in comp)))
        if key in seen:
            continue
        seen.add(key)
        out.append(comp)
    return out


def recover_docx_overlapping_textboxes(
    unified: dict[str, Any],
    docx_path: str | Path,
) -> int:
    """Recover missing/garbled overlapping DOCX textboxes in `unified` in-place.

    Returns the number of blocks inserted or repaired.
    """
    src = Path(docx_path)
    if not src.exists() or src.suffix.lower() != ".docx":
        return 0

    clusters = _dedupe_clusters_by_texts(_extract_overlapping_textbox_clusters(src))
    if not clusters:
        return 0

    blocks: list[dict[str, Any]] = unified.get("blocks") or []
    if not blocks:
        return 0

    # Group text-bearing blocks by page_no
    pages_order: list[int] = []
    blocks_by_page: dict[int, list[dict[str, Any]]] = {}
    for blk in blocks:
        pno = int((blk.get("provenance") or {}).get("page_no") or 1)
        if pno not in blocks_by_page:
            pages_order.append(pno)
            blocks_by_page[pno] = []
        blocks_by_page[pno].append(blk)

    # Track which (page_no, block_id_or_obj_id) anchors were already matched to a cluster
    used_anchor_ids: set[int] = set()
    # Pending operations: (anchor_obj_id, mode, payload)
    #   mode == "insert_before": list[str]
    #   mode == "insert_after": list[str]
    #   mode == "replace_and_insert": (new_anchor_text, list[str] to insert after)
    inserts_before: dict[int, list[str]] = {}
    inserts_after: dict[int, list[str]] = {}
    replacements: dict[int, str] = {}
    changed = 0

    for comp in clusters:
        # Case A: At least one member of the cluster was read cleanly (or near-cleanly) on some page.
        matched_page: int | None = None
        matched_blk: dict[str, Any] | None = None
        matched_member_idx: int = -1

        for pno in pages_order:
            p_blks = blocks_by_page[pno]
            for m_idx, tb in enumerate(comp):
                for blk in p_blks:
                    if id(blk) in used_anchor_ids:
                        continue
                    if blk.get("type") in ("header", "footer", "table", "figure"):
                        continue
                    btxt = blk.get("text") or ""
                    if _line_or_block_match(tb.text, btxt):
                        matched_page = pno
                        matched_blk = blk
                        matched_member_idx = m_idx
                        break
                if matched_blk is not None:
                    break
            if matched_blk is not None:
                break

        if matched_blk is not None and matched_page is not None:
            p_blks = blocks_by_page[matched_page]
            missing_before: list[str] = []
            missing_after: list[str] = []
            for m_idx, tb in enumerate(comp):
                if m_idx == matched_member_idx:
                    continue
                if _text_present_on_page(tb.text, p_blks):
                    continue
                if m_idx < matched_member_idx:
                    missing_before.append(tb.text)
                else:
                    missing_after.append(tb.text)
            if missing_before or missing_after:
                used_anchor_ids.add(id(matched_blk))
                # If the matched block had a slightly garbled line for the matched member, clean that line too
                matched_tb = comp[matched_member_idx]
                old_txt = matched_blk.get("text") or ""
                old_lines = [ln.strip() for ln in old_txt.splitlines() if ln.strip()]
                if _compact(matched_tb.text) not in _compact(old_txt):
                    if len(old_lines) >= 2:
                        cleaned_lines = [
                            matched_tb.text if _line_or_block_match(matched_tb.text, ln) else ln
                            for ln in old_lines
                        ]
                        replacements[id(matched_blk)] = "\n".join(cleaned_lines)
                    else:
                        replacements[id(matched_blk)] = matched_tb.text
                if missing_before:
                    inserts_before.setdefault(id(matched_blk), []).extend(missing_before)
                if missing_after:
                    inserts_after.setdefault(id(matched_blk), []).extend(missing_after)
                changed += len(missing_before) + len(missing_after)
            continue

        # Case B: None of the overlapping members were read cleanly (OCR garbled them together).
        # Look for a single short OCR block/line with high precision + recall against >= 2 members.
        best_score = 0.0
        best_blk: dict[str, Any] | None = None
        best_page: int | None = None
        for pno in pages_order:
            for blk in blocks_by_page[pno]:
                if id(blk) in used_anchor_ids:
                    continue
                btxt = blk.get("text") or ""
                if not btxt or blk.get("type") in ("header", "footer", "table", "figure"):
                    continue
                lines = [ln.strip() for ln in btxt.splitlines() if ln.strip()]
                for candidate_txt in ([btxt] if len(lines) <= 1 else [btxt, *lines]):
                    score = _garbled_overlap_score(comp, candidate_txt)
                    if score > best_score:
                        best_score = score
                        best_blk = blk
                        best_page = pno

        if best_blk is not None and best_page is not None:
            p_blks = blocks_by_page[best_page]
            missing = [tb.text for tb in comp if not _text_present_on_page(tb.text, p_blks)]
            if len(missing) >= 2:
                used_anchor_ids.add(id(best_blk))
                old_lines = [ln.strip() for ln in (best_blk.get("text") or "").splitlines() if ln.strip()]
                if len(old_lines) >= 2:
                    clean_prefix = [
                        ln for ln in old_lines
                        if _garbled_overlap_score(comp, ln) <= 0.0
                    ]
                    if clean_prefix:
                        replacements[id(best_blk)] = "\n".join(clean_prefix)
                        inserts_after.setdefault(id(best_blk), []).extend(missing)
                        changed += len(missing)
                        continue
                replacements[id(best_blk)] = missing[0]
                inserts_after.setdefault(id(best_blk), []).extend(missing[1:])
                changed += len(missing)

    if changed == 0:
        return 0

    new_blocks: list[dict[str, Any]] = []
    for blk in blocks:
        bid = id(blk)
        for txt in inserts_before.get(bid, []):
            new_blocks.append(_make_recovered_block(blk, txt))
        if bid in replacements:
            blk["text"] = replacements[bid]
        new_blocks.append(blk)
        for txt in inserts_after.get(bid, []):
            new_blocks.append(_make_recovered_block(blk, txt))

    for idx, blk in enumerate(new_blocks, start=1):
        blk["id"] = f"b_{idx:04d}"
        blk["order"] = idx
    unified["blocks"] = new_blocks
    return changed
