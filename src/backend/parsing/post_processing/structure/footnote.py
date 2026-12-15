"""3-tier EN/JA footnote extraction and promotion on Unified Schema blocks."""

from __future__ import annotations

import re
from typing import Any

_SUPERSCRIPT_DIGIT_TABLE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

# Tier 2: Unambiguous footnote markers (safe anywhere in a document; EN + JA).
_TIER2_EXPLICIT_FOOTNOTE_RE = re.compile(
    r"^\s*("
    r"[（(]\s*[*＊※†‡§¶]\s*\d+\s*[）)]"  # (*1), （*1）, （＊1）, (※1)
    r"|\[\s*[*＊※†‡§¶]\s*\d+\s*\]"  # [*1], [※1]
    r"|(?:※\s*)?(?:注記|注)(?:\s*\d+\s*[:：)）\s]|\s*[:：)）])"  # 注:, 注1:, 注）, 注記:, ※注: (never 注意事項/注文書)
    r"|[※†‡§¶]{1,3}\s*\d*(?:\s*[:：)）])?"  # ※, ※1, †, ††, ‡, §2, ¶1
    r"|[*＊]{1,2}\s*\d+(?:\s*[:：)）])?"  # *1, ＊1, **1 (requires digits)
    r"|[¹²³⁴⁵⁶⁷⁸⁹⁰]+(?=\s*\S)"  # ¹ See Appendix A
    r")\s*"
)

# Tier 3: Ambiguous markers & positional English note labels (require negative guards + corroboration).
_TIER3_STAR_RE = re.compile(r"^\s*([*＊]{1,3})(?=\s|\S)")
_TIER3_NUM_RE = re.compile(r"^\s*([（(]\s*(\d+)\s*[）)]|\[\s*(\d+)\s*\]|(\d+)\))\s*")
_TIER3_LETTER_RE = re.compile(r"^\s*([（(]\s*([a-zA-Z])\s*[）)]|\[\s*([a-zA-Z])\s*\]|([a-zA-Z])\))\s+")
_TIER3_EN_NOTE_RE = re.compile(
    r"^\s*((?:Notes?|Footnote|Remark|Source)(?:\s*\d+)?\s*[:：])\s*",
    re.IGNORECASE,
)

# Inline reference patterns collected from preceding blocks in the same section.
_INLINE_NUM_REF_RE = re.compile(
    r"[（(]\s*[*＊※†‡]?\s*(\d+)\s*[）)]"
    r"|\[\s*[*＊※†‡]?\s*(\d+)\s*\]"
    r"|[※†‡]\s*(\d+)"
    r"|([¹²³⁴⁵⁶⁷⁸⁹⁰]+)"
)
_INLINE_STAR_REF_RE = re.compile(r"(?<=\S)([*＊]{1,3})(?=[\s,.;:。、）)\]」』]|$)")
_INLINE_LETTER_REF_RE = re.compile(r"(?<=\S)(?:[（(]\s*([a-zA-Z])\s*[）)]|\[\s*([a-zA-Z])\s*\])")

# Negative guard: Markdown emphasis/bold at start of a paragraph (e.g. *italic* or **Bold**).
_MD_BOLD_START_RE = re.compile(r"^\s*\*\*(?=\S)[^\n]+?\*\*")
_MD_ITALIC_START_RE = re.compile(r"^\s*\*(?=[^\s*\d])[^\n*]+?\*")
_MD_INLINE_EMPHASIS_RE = re.compile(
    r"(?:^|(?<=[\s(\[「『（]))(?:\*\*[^\s*][^\n*]*?\*\*|\*[^\s*][^\n*]*?\*)"
)
_BULLET_STAR_START_RE = re.compile(r"^\s*[*＊]\s+")


def _is_markdown_emphasis(text: str) -> bool:
    """Return True if `text` starts with Markdown bold (`**...**`) or italic (`*...*`)."""
    if not text:
        return False
    return bool(_MD_BOLD_START_RE.match(text) or _MD_ITALIC_START_RE.match(text))


def extract_footnote_marker(text: str) -> str:
    """Extract leading footnote marker for native/promoted footnote blocks (EN + JA)."""
    if not text or _is_markdown_emphasis(text):
        return ""
    for pat in (_TIER2_EXPLICIT_FOOTNOTE_RE, _TIER3_EN_NOTE_RE, _TIER3_NUM_RE, _TIER3_LETTER_RE, _TIER3_STAR_RE):
        m = pat.match(text)
        if m:
            return m.group(1).strip()
    return ""


def _vertical_gap_between(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    """Compute vertical gap between two blocks' bboxes (0.0 if overlapping, None if bbox missing)."""
    ba = (a.get("provenance") or {}).get("bbox")
    bb = (b.get("provenance") or {}).get("bbox")
    if not ba or not bb or len(ba) < 4 or len(bb) < 4:
        return None
    ay1, ay2 = float(ba[1]), float(ba[3])
    by1, by2 = float(bb[1]), float(bb[3])
    if ay2 <= by1:
        return by1 - ay2
    if by2 <= ay1:
        return ay1 - by2
    return 0.0


def _marker_to_ref_key(marker: str) -> str | None:
    """Normalize a footnote marker (`(*1)`, `※1`, `¹`, `*`, `(a)`) to a `section_inline_refs` lookup key."""
    if not marker:
        return None
    m_sup = re.search(r"([¹²³⁴⁵⁶⁷⁸⁹⁰]+)", marker)
    if m_sup:
        return f"num:{m_sup.group(1).translate(_SUPERSCRIPT_DIGIT_TABLE)}"
    m_num = re.search(r"(\d+)", marker)
    if m_num:
        return f"num:{m_num.group(1)}"
    m_star = re.search(r"([*＊]{1,3})", marker)
    if m_star:
        return f"star:{'*' * len(m_star.group(1))}"
    m_let = re.fullmatch(r"[（(\[]?\s*([a-zA-Z])\s*[）)\]]?", marker.strip())
    if m_let:
        return f"let:{m_let.group(1).lower()}"
    return None


def _match_tier3_marker(text: str) -> tuple[str, str, str] | None:
    """Match an ambiguous Tier 3 marker. Returns `(family, key, display_marker)` or None."""
    m = _TIER3_EN_NOTE_RE.match(text)
    if m:
        return ("en_note", "en_note", m.group(1).strip())

    m = _TIER3_NUM_RE.match(text)
    if m:
        num = m.group(2) or m.group(3) or m.group(4) or ""
        return ("num", f"num:{num}", m.group(1).strip())

    m = _TIER3_LETTER_RE.match(text)
    if m:
        let = (m.group(2) or m.group(3) or m.group(4) or "").lower()
        return ("let", f"let:{let}", m.group(1).strip())

    m = _TIER3_STAR_RE.match(text)
    if m:
        raw = m.group(1).strip()
        norm_stars = "*" * len(raw)
        return ("star", f"star:{norm_stars}", raw)

    return None


def promote_footnotes(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Promote mislabeled `paragraph` blocks into `type="footnote"` using a 3-tier standard (EN + JA)."""
    page_heights: dict[int, float] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        ph = pm.get("height")
        if pno is not None and ph:
            page_heights[int(pno)] = float(ph)

    blocks_by_id: dict[str, dict[str, Any]] = {
        str(b["id"]): b for b in blocks if b.get("id")
    }
    section_inline_refs: dict[str, str] = {}

    def _link_footnote_to_ref(fn_blk: dict[str, Any], marker: str, *, key_override: str | None = None) -> None:
        key = key_override or _marker_to_ref_key(marker)
        if not key or key not in section_inline_refs:
            return
        ref_id = section_inline_refs[key]
        fn_id = fn_blk.get("id") or ""
        if not ref_id or ref_id == fn_id:
            return
        fn_blk.setdefault("payload", {})["ref_block_id"] = ref_id
        ref_blk = blocks_by_id.get(ref_id)
        if ref_blk is not None and fn_id:
            fn_ids: list[str] = ref_blk.setdefault("payload", {}).setdefault("footnote_ids", [])
            if fn_id not in fn_ids:
                fn_ids.append(fn_id)

    def _collect_inline_refs(txt: str, block_id: str, *, skip_leading: bool = False) -> None:
        if not txt:
            return
        start_pos = 0
        if skip_leading:
            lead = _TIER3_NUM_RE.match(txt) or _TIER3_LETTER_RE.match(txt) or _BULLET_STAR_START_RE.match(txt)
            if lead:
                start_pos = lead.end()
        for m in _INLINE_NUM_REF_RE.finditer(txt, pos=start_pos):
            if m.start() == 0 and skip_leading:
                continue
            num = m.group(1) or m.group(2) or m.group(3)
            if not num and m.group(4):
                num = m.group(4).translate(_SUPERSCRIPT_DIGIT_TABLE)
            if num:
                section_inline_refs.setdefault(f"num:{num}", block_id)
        star_scan_txt = _MD_INLINE_EMPHASIS_RE.sub(" ", txt[start_pos:])
        for m in _INLINE_STAR_REF_RE.finditer(star_scan_txt):
            norm_stars = "*" * len(m.group(1))
            section_inline_refs.setdefault(f"star:{norm_stars}", block_id)
        for m in _INLINE_LETTER_REF_RE.finditer(txt, pos=start_pos):
            let = (m.group(1) or m.group(2) or "").lower()
            if let:
                section_inline_refs.setdefault(f"let:{let}", block_id)

    def _is_bottom_of_page(blk: dict[str, Any]) -> bool:
        prov = blk.get("provenance") or {}
        bbox = prov.get("bbox")
        pno = prov.get("page_no")
        ph = page_heights.get(int(pno)) if pno is not None else None
        if not bbox or len(bbox) < 4 or not ph or ph <= 0:
            return False
        return float(bbox[1]) >= 0.78 * ph

    def _is_post_table_or_figure(idx: int, family: str) -> bool:
        if idx <= 0:
            return False
        prev = blocks[idx - 1]
        if prev.get("type") not in ("table", "figure"):
            return False
        cur = blocks[idx]
        cur_pno = (cur.get("provenance") or {}).get("page_no")
        prev_pno = (prev.get("provenance") or {}).get("page_no")
        if cur_pno is not None and prev_pno is not None and cur_pno != prev_pno:
            return False
        ph = page_heights.get(int(cur_pno)) if cur_pno is not None else None
        gap = _vertical_gap_between(prev, cur)
        if ph and gap is not None:
            return 0.0 <= gap <= 0.08 * ph
        return family in ("en_note", "star", "let")

    def _is_consecutive_footnote(idx: int) -> bool:
        if idx <= 0:
            return False
        prev = blocks[idx - 1]
        if prev.get("type") != "footnote":
            return False
        cur_pno = (blocks[idx].get("provenance") or {}).get("page_no")
        prev_pno = (prev.get("provenance") or {}).get("page_no")
        if cur_pno is not None and prev_pno is not None and cur_pno != prev_pno:
            return False
        return True

    def _is_bullet_list_cluster(idx: int) -> bool:
        txt = (blocks[idx].get("text") or "").strip()
        marker = _match_tier3_marker(txt)
        if marker is None or marker[0] not in ("star", "num", "let"):
            return False
        cur_pno = (blocks[idx].get("provenance") or {}).get("page_no")
        for n_idx in (idx - 1, idx + 1):
            if 0 <= n_idx < len(blocks):
                nb = blocks[n_idx]
                if nb.get("type") != "paragraph":
                    continue
                nb_pno = (nb.get("provenance") or {}).get("page_no")
                if cur_pno is not None and nb_pno is not None and cur_pno != nb_pno:
                    continue
                neighbor = _match_tier3_marker((nb.get("text") or "").strip())
                if neighbor and neighbor[0] == marker[0] and (
                    marker[0] == "star"
                    or (marker[0] == "num" and int(neighbor[1][4:]) - int(marker[1][4:]) == n_idx - idx)
                    or (marker[0] == "let" and ord(neighbor[1][-1]) - ord(marker[1][-1]) == n_idx - idx)
                ):
                    return True
        return False

    for idx, blk in enumerate(blocks):
        btype = blk.get("type")
        if btype == "heading":
            section_inline_refs.clear()
            continue

        bid = blk.get("id") or ""
        if btype == "paragraph":
            txt = (blk.get("text") or "").strip()
            if not txt:
                continue

            if not _is_markdown_emphasis(txt):
                t2 = _TIER2_EXPLICIT_FOOTNOTE_RE.match(txt)
                if t2:
                    marker = t2.group(1).strip()
                    blk["type"] = "footnote"
                    payload = blk.setdefault("payload", {})
                    payload["marker"] = marker
                    payload["detection_source"] = "explicit"
                    _link_footnote_to_ref(blk, marker)
                    continue

                t3 = _match_tier3_marker(txt)
                if t3 is not None:
                    family, key, marker = t3
                    if family != "en_note" and key in section_inline_refs:
                        blk["type"] = "footnote"
                        payload = blk.setdefault("payload", {})
                        payload["marker"] = marker
                        payload["detection_source"] = "contextual"
                        _link_footnote_to_ref(blk, marker, key_override=key)
                        continue

                    layout_ok = (
                        _is_bottom_of_page(blk)
                        or _is_post_table_or_figure(idx, family)
                        or _is_consecutive_footnote(idx)
                    )
                    if layout_ok and not _is_bullet_list_cluster(idx):
                        blk["type"] = "footnote"
                        payload = blk.setdefault("payload", {})
                        payload["marker"] = marker
                        payload["detection_source"] = "layout"
                        _link_footnote_to_ref(blk, marker, key_override=key if family != "en_note" else None)
                        continue

            _collect_inline_refs(txt, bid, skip_leading=True)
        elif btype == "footnote":
            payload = blk.setdefault("payload", {})
            marker = payload.get("marker") or extract_footnote_marker((blk.get("text") or "").strip())
            if marker:
                payload["marker"] = marker
                _link_footnote_to_ref(blk, marker)
        elif btype == "list":
            for item in (blk.get("payload") or {}).get("items") or []:
                itxt = item.get("text", "") if isinstance(item, dict) else str(item)
                _collect_inline_refs(itxt, bid, skip_leading=True)
        elif btype == "table":
            payload = blk.get("payload") or {}
            raw = payload.get("markdown") or re.sub(r"<[^>]+>", " ", payload.get("html") or "")
            _collect_inline_refs(raw, bid, skip_leading=False)
        elif btype == "figure":
            ocr_txt = (blk.get("payload") or {}).get("ocr_text") or ""
            _collect_inline_refs(ocr_txt, bid, skip_leading=False)

    return blocks
