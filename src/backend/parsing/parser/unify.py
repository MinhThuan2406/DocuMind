"""Unify `xml_docling` and `pdf_paddle` raw JSON outputs into DocuMind Unified Schema v1.0.0."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any

from backend.parsing.post_processing.render.formula import sanitize_latex

SCHEMA_VERSION = "1.0.0"

_DOCLING_HEADING_LABELS = {"title", "section_header"}
_DOCLING_CAPTION_LABELS = {"caption"}
_PADDLE_HEADING_MAP = {"doc_title": 1, "paragraph_title": 2}
_PADDLE_PARAGRAPH_LABELS = {"text", "abstract", "aside_text"}
_PADDLE_LIST_LABELS = {"reference", "content"}
_PADDLE_FIGURE_LABELS = {"image", "chart", "seal"}
_PADDLE_FOOTNOTE_LABELS = {"footnote", "vision_footnote"}
_PADDLE_CAPTION_LABELS = {"figure_title", "table_title", "chart_title"}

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

_FULLWIDTH_ALNUM_TABLE = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)
_RE_NUM_FW_COMMA = re.compile(r"(?<=\d)，(?=\d)")
_RE_NUM_FW_DOT = re.compile(r"(?<=\d)．(?=\d)")
_RE_NUM_FW_PERCENT = re.compile(r"(?<=\d)％")


def _normalize_text(text: str) -> str:
    """Normalize full-width ASCII alphanumerics (`０-９`, `Ａ-Ｚ`, `ａ-ｚ`) and
    numeric punctuation (`3，000` -> `3,000`, `10．5` -> `10.5`, `50％` -> `50%`) to half-width.

    Preserves CJK sentence punctuation (`，`, `。`, `、`, `（`, `）`), circled numbers
    (`①`, `②`), and superscripts (`m²`) that broad NFKC normalization would alter.
    """
    if not text:
        return text
    out = text.translate(_FULLWIDTH_ALNUM_TABLE)
    out = _RE_NUM_FW_COMMA.sub(",", out)
    out = _RE_NUM_FW_DOT.sub(".", out)
    out = _RE_NUM_FW_PERCENT.sub("%", out)
    return out


def _make_block(
    order: int,
    btype: str,
    heading_path: list[str],
    text: str,
    payload: dict[str, Any],
    provenance: dict[str, Any],
    *,
    include_in_markdown: bool = True,
) -> dict[str, Any]:
    return {
        "id": f"b_{order:04d}",
        "order": order,
        "type": btype,
        "heading_path": list(heading_path),
        "text": text,
        "payload": payload,
        "enrichment": None,
        "provenance": provenance,
        "include_in_markdown": include_in_markdown,
    }


def _is_markdown_emphasis(text: str) -> bool:
    """Return True if `text` starts with Markdown bold (`**...**`) or italic (`*...*`)."""
    if not text:
        return False
    return bool(_MD_BOLD_START_RE.match(text) or _MD_ITALIC_START_RE.match(text))


def _extract_footnote_marker(text: str) -> str:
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


def _promote_footnotes(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Promote mislabeled `paragraph` blocks into `type="footnote"` using a 3-tier standard (EN + JA).

    - Tier 1 (already `type="footnote"`): preserved as-is (`detection_source="native"`).
    - Tier 2 (unambiguous markers: `※`, `†`, `‡`, `§`, `¶`, `(*1)`, `*1`, `¹`, `注:`, `注記:`):
      promoted anywhere if not Markdown emphasis (`detection_source="explicit"`).
    - Tier 3 (ambiguous markers: `*`, `(1)`, `[1]`, `1)`, `a)`, `Note:`, `Source:`):
      guarded against Markdown emphasis & bullet-list clusters, and promoted only with >= 1 corroboration:
        * Signal A: matching inline reference earlier in the same section (`detection_source="contextual"`).
        * Signal B: bottom-of-page (`y1 >= 0.78 * page_h`) or immediately after a `table`/`figure`
          (`gap <= 0.08 * page_h`) (`detection_source="layout"`).
        * Signal C: immediately follows an already-promoted `footnote` on the same page
          (`detection_source="layout"`).
    """
    page_heights: dict[int, float] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        ph = pm.get("height")
        if pno is not None and ph:
            page_heights[int(pno)] = float(ph)

    section_inline_refs: dict[str, str] = {}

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
        # No bbox metadata (e.g., Docling DOCX): allow explicit post-table note/star/letter,
        # but avoid bare `(1)` which is commonly the next numbered item after a table.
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
                    or marker[0] == "num" and int(neighbor[1][4:]) - int(marker[1][4:]) == n_idx - idx
                    or marker[0] == "let" and ord(neighbor[1][-1]) - ord(marker[1][-1]) == n_idx - idx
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
                # Tier 2: Unambiguous explicit footnote marker
                t2 = _TIER2_EXPLICIT_FOOTNOTE_RE.match(txt)
                if t2:
                    marker = t2.group(1).strip()
                    blk["type"] = "footnote"
                    payload = blk.setdefault("payload", {})
                    payload["marker"] = marker
                    payload["detection_source"] = "explicit"
                    continue

                # Tier 3: Ambiguous marker / positional English note label
                t3 = _match_tier3_marker(txt)
                if t3 is not None:
                    family, key, marker = t3
                    # Signal A: Inline reference match (not used for `en_note`)
                    if family != "en_note" and key in section_inline_refs:
                        blk["type"] = "footnote"
                        payload = blk.setdefault("payload", {})
                        payload["marker"] = marker
                        payload["ref_block_id"] = section_inline_refs[key]
                        payload["detection_source"] = "contextual"
                        continue

                    # Signal B & C: Layout position (bottom of page / post-table / consecutive footnote)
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
                        continue

            _collect_inline_refs(txt, bid, skip_leading=True)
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


def _attach_captions(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Attach standalone `caption` blocks to an adjacent `figure` or `table` block when unambiguous.

    Orphan captions that have no adjacent target remain as `type="caption"` blocks instead of
    degrading into `paragraph`. Remaining blocks are re-indexed sequentially (`b_0001..`).
    """
    if not blocks or not any(b.get("type") == "caption" for b in blocks):
        return blocks

    page_heights: dict[int, float] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        ph = pm.get("height")
        if pno is not None and ph:
            page_heights[int(pno)] = float(ph)

    def _vertical_gap(a: dict[str, Any], b: dict[str, Any]) -> float | None:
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

    attached_indices: set[int] = set()
    n = len(blocks)

    for idx, blk in enumerate(blocks):
        if blk.get("type") != "caption":
            continue
        cap_text = (blk.get("text") or "").strip()
        if not cap_text:
            attached_indices.add(idx)
            continue

        prov = blk.get("provenance") or {}
        page_no = prov.get("page_no")
        src_lbl = (prov.get("source_label") or "").strip().lower()
        ph = page_heights.get(int(page_no)) if page_no is not None else None
        max_gap = 0.14 * ph if ph else None

        if src_lbl == "table_title":
            preferred_types = ("table",)
            neighbor_order = (idx + 1, idx - 1)
        elif src_lbl in ("figure_title", "chart_title"):
            preferred_types = ("figure",)
            neighbor_order = (idx - 1, idx + 1)
        else:
            preferred_types = ("figure", "table")
            neighbor_order = (idx - 1, idx + 1)

        candidates: list[tuple[int, float, int]] = []
        for rank, n_idx in enumerate(neighbor_order):
            if n_idx < 0 or n_idx >= n:
                continue
            nb = blocks[n_idx]
            nb_type = nb.get("type")
            if nb_type not in ("figure", "table"):
                continue
            nb_page = (nb.get("provenance") or {}).get("page_no")
            if page_no is not None and nb_page is not None and nb_page != page_no:
                continue
            nb_payload = nb.get("payload") or {}
            if (nb_payload.get("caption") or "").strip():
                continue

            gap = _vertical_gap(blk, nb)
            if max_gap is not None and gap is not None and gap > max_gap:
                continue

            type_penalty = 0 if nb_type in preferred_types else 1
            dist_score = gap if gap is not None else float(rank)
            candidates.append((type_penalty, dist_score, n_idx))

        if candidates:
            candidates.sort()
            target_idx = candidates[0][2]
            blocks[target_idx]["payload"]["caption"] = cap_text
            attached_indices.add(idx)

    if not attached_indices:
        return blocks

    reindexed: list[dict[str, Any]] = []
    for new_order, blk in enumerate(
        (b for i, b in enumerate(blocks) if i not in attached_indices), start=1
    ):
        blk["order"] = new_order
        blk["id"] = f"b_{new_order:04d}"
        reindexed.append(blk)
    return reindexed


def _update_heading_path(path: list[str], level: int, title: str) -> list[str]:
    lvl = max(1, min(level, 6))
    new_path = path[: lvl - 1]
    new_path.append(title)
    return new_path


def _docling_table_to_html_md(table_item: dict[str, Any]) -> tuple[str, str, bool]:
    """Build semantic HTML (preserving `<th>`, `rowspan`, `colspan`) & Markdown from Docling `data.table_cells`."""
    data = table_item.get("data") or {}
    cells = data.get("table_cells") or []
    if not cells:
        return "", "", False

    max_r = max((c.get("end_row_offset_idx", 0) for c in cells), default=0)
    max_c = max((c.get("end_col_offset_idx", 0) for c in cells), default=0)
    if max_r == 0 or max_c == 0:
        return "", "", False

    has_merged = any(
        c.get("row_span", 1) > 1 or c.get("col_span", 1) > 1 for c in cells
    )
    grid: list[list[str]] = [["" for _ in range(max_c)] for _ in range(max_r)]
    cell_at: dict[tuple[int, int], dict[str, Any]] = {}
    covered: set[tuple[int, int]] = set()

    for c in cells:
        r0 = c.get("start_row_offset_idx", 0)
        c0 = c.get("start_col_offset_idx", 0)
        rs = max(1, int(c.get("row_span", 1) or 1))
        cs = max(1, int(c.get("col_span", 1) or 1))
        txt = (c.get("text") or "").replace("\r\n", "\n").replace("\r", "\n")
        txt = html.escape(txt).replace("\n", "<br/>")
        if 0 <= r0 < max_r and 0 <= c0 < max_c:
            cell_at[(r0, c0)] = c
            for dr in range(rs):
                for dc in range(cs):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < max_r and 0 <= cc < max_c:
                        grid[rr][cc] = txt
                        if dr > 0 or dc > 0:
                            covered.add((rr, cc))

    # Semantic HTML preserving real `column_header`/`row_header` -> <th> and `rowspan`/`colspan`
    html_rows = ["<table>"]
    for r_idx in range(max_r):
        parts: list[str] = []
        for c_idx in range(max_c):
            if (r_idx, c_idx) in covered:
                continue
            c = cell_at.get((r_idx, c_idx))
            if c is None:
                parts.append("<td></td>")
                continue
            tag = "th" if (c.get("column_header") or c.get("row_header")) else "td"
            attrs = ""
            rs = max(1, int(c.get("row_span", 1) or 1))
            cs = max(1, int(c.get("col_span", 1) or 1))
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            if cs > 1:
                attrs += f' colspan="{cs}"'
            val = grid[r_idx][c_idx]
            parts.append(f"<{tag}{attrs}>{val}</{tag}>")
        html_rows.append(f"<tr>{''.join(parts)}</tr>")
    html_rows.append("</table>")

    # Flat Markdown fallback
    grid = [[value.replace("|", r"\|") for value in row] for row in grid]
    md_lines = [
        "| " + " | ".join(grid[0]) + " |",
        "| " + " | ".join(["---"] * max_c) + " |",
    ]
    for row in grid[1:]:
        md_lines.append("| " + " | ".join(row) + " |")

    return "".join(html_rows), "\n".join(md_lines), has_merged


def _save_data_uri(uri: str, out_dir: Path, stem: str) -> str:
    """Decode a `data:image/<ext>;base64,...` URI into `out_dir/imgs/` and return relative path."""
    if not uri.startswith("data:image/") or ";base64," not in uri:
        return ""
    header, b64 = uri.split(";base64,", 1)
    ext = header.split("/", 1)[1].split(";", 1)[0].lower()
    if ext == "jpeg":
        ext = "jpg"
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{stem}.{ext}"
    (imgs_dir / fname).write_bytes(base64.b64decode(b64))
    return f"imgs/{fname}"


def from_docling(
    raw: dict[str, Any] | str | Path,
    *,
    source_file: str = "",
    source_format: str = "docx",
    sheet_name: str | None = None,
    red_flags: list[str] | tuple[str, ...] = (),
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Convert Docling `export_to_dict()` JSON into Unified Schema v1.0.0."""
    doc = json.loads(Path(raw).read_text(encoding="utf-8")) if isinstance(raw, (str, Path)) else raw
    out_dir = Path(output_dir).resolve() if output_dir is not None else None

    ref_map: dict[str, dict[str, Any]] = {}
    for bucket in ("texts", "tables", "pictures", "groups"):
        for item in doc.get(bucket) or []:
            if "self_ref" in item:
                ref_map[item["self_ref"]] = item

    blocks: list[dict[str, Any]] = []
    heading_path: list[str] = [_normalize_text(sheet_name)] if sheet_name else []
    order = 0
    visited: set[str] = set()

    def _prov(item: dict[str, Any]) -> dict[str, Any]:
        prov_list = item.get("prov") or []
        p0 = prov_list[0] if prov_list else {}
        bbox_obj = p0.get("bbox")
        bbox = None
        if isinstance(bbox_obj, dict):
            bbox = [bbox_obj.get("l", 0), bbox_obj.get("t", 0), bbox_obj.get("r", 0), bbox_obj.get("b", 0)]
        return {
            "page_no": p0.get("page_no"),
            "page_end": None,
            "bbox": bbox,
            "source_backend": "xml_docling",
            "source_label": item.get("label", ""),
            "source_id": item.get("self_ref", ""),
        }

    def _collect_list(group_item: dict[str, Any], depth: int = 0) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for ch in group_item.get("children") or []:
            ref = ch.get("$ref", "")
            target = ref_map.get(ref)
            if not target:
                continue
            lbl = target.get("label", "")
            if lbl == "list":
                items.extend(_collect_list(target, depth + 1))
            else:
                txt = _normalize_text((target.get("text") or target.get("orig") or "").strip())
                if txt:
                    items.append({"text": txt, "level": depth})
        return items

    def _walk(node: dict[str, Any]) -> None:
        nonlocal order, heading_path
        for ch in node.get("children") or []:
            ref = ch.get("$ref", "")
            if not ref or ref in visited:
                continue
            item = ref_map.get(ref)
            if not item:
                continue
            visited.add(ref)
            lbl = item.get("label", "")

            if ref.startswith("#/groups/"):
                if lbl == "list":
                    list_items = _collect_list(item, depth=0)
                    if list_items:
                        order += 1
                        blocks.append(_make_block(order, "list", heading_path, "", {"ordered": False, "items": list_items}, _prov(item)))
                elif lbl == "sheet":
                    sname = _normalize_text((item.get("name") or "").strip())
                    if sname:
                        heading_path = _update_heading_path(heading_path, 1, sname)
                        order += 1
                        blocks.append(_make_block(order, "heading", heading_path, sname, {"level": 1}, _prov(item)))
                    _walk(item)
                else:
                    _walk(item)
                continue

            if ref.startswith("#/texts/"):
                txt = _normalize_text((item.get("text") or item.get("orig") or "").strip())
                if txt:
                    if lbl in _DOCLING_HEADING_LABELS:
                        lvl = 1 if lbl == "title" else int(item.get("level") or 2)
                        heading_path = _update_heading_path(heading_path, lvl, txt)
                        order += 1
                        blocks.append(_make_block(order, "heading", heading_path, txt, {"level": lvl}, _prov(item)))
                    elif lbl == "formula":
                        order += 1
                        blocks.append(_make_block(order, "formula", heading_path, "", {"latex": sanitize_latex(txt), "display": True}, _prov(item)))
                    elif lbl == "code":
                        order += 1
                        blocks.append(_make_block(order, "code", heading_path, txt, {"language": item.get("code_language", "")}, _prov(item)))
                    elif lbl == "footnote":
                        marker = _extract_footnote_marker(txt)
                        fn_payload: dict[str, Any] = {"detection_source": "native"}
                        if marker:
                            fn_payload["marker"] = marker
                        order += 1
                        blocks.append(_make_block(order, "footnote", heading_path, txt, fn_payload, _prov(item)))
                    elif lbl in _DOCLING_CAPTION_LABELS:
                        order += 1
                        blocks.append(_make_block(order, "caption", heading_path, txt, {}, _prov(item)))
                    elif lbl in ("page_header", "page_footer"):
                        btype = "header" if lbl == "page_header" else "footer"
                        order += 1
                        blocks.append(_make_block(order, btype, heading_path, txt, {}, _prov(item), include_in_markdown=False))
                    else:
                        order += 1
                        blocks.append(_make_block(order, "paragraph", heading_path, txt, {}, _prov(item)))
                _walk(item)

            elif ref.startswith("#/tables/"):
                html_s, md_s, merged = _docling_table_to_html_md(item)
                order += 1
                blocks.append(_make_block(order, "table", heading_path, "", {
                    "caption": "",
                    "html": html_s,
                    "markdown": md_s,
                    "has_merged_cells": merged,
                    "image_path": None,
                }, _prov(item)))

            elif ref.startswith("#/pictures/"):
                order += 1
                img_path = ""
                uri = (item.get("image") or {}).get("uri") or ""
                if uri and out_dir is not None:
                    img_path = _save_data_uri(uri, out_dir, f"fig_{order:04d}")
                blocks.append(_make_block(order, "figure", heading_path, "", {
                    "caption": "",
                    "image_path": img_path,
                    "ocr_text": "",
                }, _prov(item)))

    _walk(doc.get("body") or {})
    blocks = _attach_captions(blocks)
    blocks = _promote_footnotes(blocks)
    doc_name = source_file or doc.get("name") or "document"
    return {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": Path(doc_name).stem,
            "source_file": doc_name,
            "source_format": source_format,
            "parser_backend": "xml_docling",
            "sheet_name": sheet_name,
            "num_pages": len(doc.get("pages") or {}) or None,
            "languages": [],
            "red_flags": list(red_flags),
        },
        "pages": [],
        "blocks": blocks,
    }


def _unrotate_bbox(
    bbox: list[float] | tuple[float, ...] | None,
    angle: int,
    orig_w: float | None,
    orig_h: float | None,
) -> list[float] | None:
    """Map a bbox from Paddle's upright-rotated page coordinates back to the unrotated PDF page."""
    if not bbox or len(bbox) != 4:
        return list(bbox) if isinstance(bbox, tuple) else bbox
    a = angle % 360
    if a == 0 or not orig_w or not orig_h:
        return [float(v) for v in bbox]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    ow, oh = float(orig_w), float(orig_h)
    if a == 90:
        return [round(ow - y2, 2), round(x1, 2), round(ow - y1, 2), round(x2, 2)]
    if a == 180:
        return [round(ow - x2, 2), round(oh - y2, 2), round(ow - x1, 2), round(oh - y1, 2)]
    if a == 270:
        return [round(y1, 2), round(oh - x2, 2), round(y2, 2), round(oh - x1, 2)]
    return [x1, y1, x2, y2]


def _crop_pdf_figure(
    pdf_doc: Any,
    page_cache: dict[int, Any],
    page_no: int,
    bbox: list[float] | tuple[float, ...] | None,
    page_w: float | None,
    page_h: float | None,
    out_dir: Path,
    stem: str,
    angle: int = 0,
) -> str:
    """Crop a figure bbox from a PDF page via pypdfium2 + Pillow and save to `out_dir/imgs/`."""
    from PIL import Image

    if not bbox or len(bbox) != 4:
        return ""
    page_idx = page_no - 1
    if page_idx < 0 or page_idx >= len(pdf_doc):
        return ""
    if page_idx not in page_cache:
        page_cache[page_idx] = pdf_doc[page_idx].render(scale=2.0).to_pil().convert("RGB")
    pil_img = page_cache[page_idx]
    a = angle % 360
    if a == 90:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_90)
    elif a == 180:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_180)
    elif a == 270:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_270)
    iw, ih = pil_img.size
    sx = iw / float(page_w) if page_w and float(page_w) > 0 else 1.0
    sy = ih / float(page_h) if page_h and float(page_h) > 0 else 1.0
    x1, y1, x2, y2 = [float(v) for v in bbox]
    left = max(0, int(x1 * sx) - 4)
    top = max(0, int(y1 * sy) - 4)
    right = min(iw, int(x2 * sx) + 4)
    bottom = min(ih, int(y2 * sy) + 4)
    if right <= left or bottom <= top:
        return ""
    imgs_dir = out_dir / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{stem}.png"
    pil_img.crop((left, top, right, bottom)).save(imgs_dir / fname)
    return f"imgs/{fname}"


_HEADING_LABELS = {"doc_title", "paragraph_title", "title", "section_title"}


def _valid_bbox(blk: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bb = blk.get("block_bbox")
    if isinstance(bb, (list, tuple)) and len(bb) == 4:
        return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    return None


def _x_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    aw = max(1.0, a[2] - a[0])
    bw = max(1.0, b[2] - b[0])
    ov = min(a[2], b[2]) - max(a[0], b[0])
    return ov / min(aw, bw)


def _merge_paddle_reading_order(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order PaddleOCR-VL blocks by `block_order` while placing `block_order=None` blocks
    (e.g. tables, images, charts, headers, footers) using general 2D geometric precedence
    (same-column vertical order, cross-column left-to-right order, and clean horizontal band cuts),
    with `block_id` as tie-breaker.
    """
    ordered = sorted(
        (b for b in res_list if b.get("block_order") is not None),
        key=lambda b: (b["block_order"], b.get("block_id", 0)),
    )
    unordered = sorted(
        (b for b in res_list if b.get("block_order") is None),
        key=lambda b: (
            b.get("block_id", 0),
            float(b["block_bbox"][1]) if isinstance(b.get("block_bbox"), (list, tuple)) and len(b["block_bbox"]) == 4 else 10**9,
        ),
    )
    if not unordered:
        return ordered
    if not ordered:
        return unordered

    all_bboxes = [bb for bb in (_valid_bbox(b) for b in res_list) if bb is not None]

    def _is_band_y_cut(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        """True if `a` sits cleanly above `b` across a page-wide horizontal band boundary
        (not merely a coincident paragraph gap inside a multi-column region).
        """
        if a[3] > b[1] + 4.0:
            return False
        cut_y = 0.5 * (a[3] + b[1])
        # No block may vertically bridge the cut
        if any(bb[1] < cut_y - 2.0 and bb[3] > cut_y + 2.0 for bb in all_bboxes):
            return False
        # If `a` and `b` are horizontally disjoint, guard against coincident gaps inside
        # multi-column regions: if `b`'s column already exists above `cut_y` AND `a`'s column
        # continues below `cut_y` (both disjoint from the opposite column), this is a multi-column
        # band rather than a page-wide horizontal cut.
        if _x_overlap_ratio(a, b) <= 0.0:
            b_col_above = any(
                bb[3] <= cut_y + 4.0 and _x_overlap_ratio(bb, b) >= 0.20 and _x_overlap_ratio(bb, a) <= 0.0
                for bb in all_bboxes
            )
            a_col_below = any(
                bb[1] >= cut_y - 4.0 and _x_overlap_ratio(bb, a) >= 0.20 and _x_overlap_ratio(bb, b) <= 0.0
                for bb in all_bboxes
            )
            if b_col_above and a_col_below:
                return False
        return True

    def _geom_relation(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> int:
        """Return -1 if `a` geometrically precedes `b`, +1 if `b` precedes `a`, 0 if unconstrained."""
        # 1. Clean horizontal band separation across the page (works regardless of X alignment)
        if _is_band_y_cut(a, b):
            return -1
        if _is_band_y_cut(b, a):
            return 1

        # 2. Same-column / horizontally overlapping vertical precedence
        if _x_overlap_ratio(a, b) >= 0.20:
            ay_mid = 0.5 * (a[1] + a[3])
            by_mid = 0.5 * (b[1] + b[3])
            if a[1] < b[1] and ay_mid < by_mid:
                return -1
            if b[1] < a[1] and by_mid < ay_mid:
                return 1

        # 3. Side-by-side column left-to-right precedence (strictly disjoint X, overlapping Y)
        y_ov = min(a[3], b[3]) - max(a[1], b[1])
        if y_ov > 0.0:
            if a[2] <= b[0] + 12.0:
                return -1
            if b[2] <= a[0] + 12.0:
                return 1

        return 0

    result = list(ordered)
    for u in unordered:
        ub = _valid_bbox(u)
        uid = u.get("block_id")
        n = len(result)

        if ub is not None:
            # Compute pairwise relation between each existing block `cur` and `u`:
            # rel[i] == -1 means `cur` must precede `u` (violated if inserted at pos <= i)
            # rel[i] == +1 means `u` must precede `cur` (violated if inserted at pos > i)
            rels: list[int] = []
            for cur in result:
                cb = _valid_bbox(cur)
                rels.append(_geom_relation(cb, ub) if cb is not None else 0)

            best_pos = n
            best_key: tuple[int, int, int] | None = None
            for pos in range(n + 1):
                geom_viol = 0
                id_viol = 0
                for idx, r in enumerate(rels):
                    if idx < pos:
                        if r == 1:
                            geom_viol += 1
                    else:
                        if r == -1:
                            geom_viol += 1
                    if isinstance(uid, int):
                        cid = result[idx].get("block_id")
                        if isinstance(cid, int):
                            if idx < pos and cid > uid:
                                id_viol += 1
                            elif idx >= pos and cid < uid:
                                id_viol += 1
                key = (geom_viol, id_viol, pos)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pos = pos
            result.insert(best_pos, u)
        else:
            insert_at = n
            if isinstance(uid, int):
                for idx, cur in enumerate(result):
                    cid = cur.get("block_id")
                    if isinstance(cid, int) and cid > uid:
                        insert_at = idx
                        break
            result.insert(insert_at, u)

    return result


def _fix_multicolumn_zigzag(
    res_list: list[dict[str, Any]],
    page_w: float | None = None,
    page_h: float | None = None,
) -> list[dict[str, Any]]:
    """Repair fragmented multi-column reading order (e.g. `L1, L2, R1, R2, L3, R3` -> `L1, L2, L3, R1, R2, R3`).

    Operates generally across arbitrary N-column regions separated by clean vertical gutters:
    - Splits the page into macro horizontal bands across large vertical whitespace gaps.
    - Within each band, splits around blocks that horizontally bridge side-by-side column gutters.
    - Only reorders a contiguous sub-slice when columns are genuinely interleaved (`transitions > K - 1`)
      AND vertical column flow is already established (`max_run >= 2`), preserving row-by-row
      borderless key-value tables (`[0, 1, 0, 1, ...]`).
    """
    n = len(res_list)
    if n < 4:
        return list(res_list)

    bboxes = [_valid_bbox(b) for b in res_list]
    valid = [bb for bb in bboxes if bb is not None]
    if len(valid) < 4:
        return list(res_list)

    pw = float(page_w) if page_w and float(page_w) > 0 else max(bb[2] for bb in valid)
    ph = float(page_h) if page_h and float(page_h) > 0 else max(bb[3] for bb in valid)
    heights = sorted(max(1.0, bb[3] - bb[1]) for bb in valid)
    median_h = heights[len(heights) // 2]

    min_gutter = max(20.0, 0.025 * pw)
    macro_y_gap = max(2.5 * median_h, 0.04 * ph)

    # 1. Partition into macro horizontal bands across large clean vertical whitespace gaps
    band_starts = [0]
    for i in range(1, n):
        left_bbs = [bboxes[k] for k in range(band_starts[-1], i) if bboxes[k] is not None]
        right_bbs = [bboxes[k] for k in range(i, n) if bboxes[k] is not None]
        if left_bbs and right_bbs:
            max_top_y2 = max(bb[3] for bb in left_bbs)
            min_bot_y1 = min(bb[1] for bb in right_bbs)
            if min_bot_y1 - max_top_y2 >= macro_y_gap:
                band_starts.append(i)
    band_starts.append(n)

    items = list(res_list)

    def _reorder_subslice(s: int, e: int) -> None:
        if e - s < 4:
            return
        sub_bbs = [bboxes[k] for k in range(s, e)]
        if any(bb is None for bb in sub_bbs):
            return
        typed_bbs = [bb for bb in sub_bbs if bb is not None]

        # Project X-intervals and merge clusters separated by < min_gutter
        intervals = sorted((bb[0], bb[2]) for bb in typed_bbs)
        clusters: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
        for x1, x2 in intervals[1:]:
            if x1 <= clusters[-1][1] + min_gutter:
                clusters[-1][1] = max(clusters[-1][1], x2)
            else:
                clusters.append([x1, x2])
        if len(clusters) < 2:
            return

        def _col_of(bb: tuple[float, float, float, float]) -> int:
            cx = 0.5 * (bb[0] + bb[2])
            for c_idx, (cx1, cx2) in enumerate(clusters):
                if cx1 - 1.0 <= cx <= cx2 + 1.0:
                    return c_idx
            return min(range(len(clusters)), key=lambda idx: abs(cx - 0.5 * (clusters[idx][0] + clusters[idx][1])))

        cols = [_col_of(bb) for bb in typed_bbs]

        # Trim leading/trailing blocks that sit completely above or below all other columns
        a, b = 0, len(cols)
        while a < b:
            c0 = cols[a]
            other_y1 = [typed_bbs[k][1] for k in range(a + 1, b) if cols[k] != c0]
            if other_y1 and typed_bbs[a][3] < min(other_y1):
                a += 1
            else:
                break
        while b > a:
            cl = cols[b - 1]
            other_y2 = [typed_bbs[k][3] for k in range(a, b - 1) if cols[k] != cl]
            if other_y2 and typed_bbs[b - 1][1] > max(other_y2):
                b -= 1
            else:
                break

        if b - a < 4:
            return

        active_cols = cols[a:b]
        distinct_cols = set(active_cols)
        if len(distinct_cols) < 2:
            return

        transitions = sum(1 for k in range(1, len(active_cols)) if active_cols[k] != active_cols[k - 1])
        if transitions <= len(distinct_cols) - 1:
            return

        # Require at least one consecutive vertical run >= 2 so strict [0, 1, 0, 1] key-value rows stay row-by-row
        max_run = 1
        cur_run = 1
        for k in range(1, len(active_cols)):
            if active_cols[k] == active_cols[k - 1]:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 1
        if max_run < 2:
            return

        # Stable group by column index (left-to-right), preserving within-column order
        abs_a, abs_b = s + a, s + b
        grouped = sorted(range(abs_a, abs_b), key=lambda idx: (cols[idx - s], idx))
        items[abs_a:abs_b] = [items[idx] for idx in grouped]
        bboxes[abs_a:abs_b] = [bboxes[idx] for idx in grouped]

    # 2. Within each macro band, find side-by-side gutters and split around bridging blocks
    for b_idx in range(len(band_starts) - 1):
        bs, be = band_starts[b_idx], band_starts[b_idx + 1]
        if be - bs < 4:
            continue

        gutters: list[tuple[float, float]] = []
        for i in range(bs, be):
            bi = bboxes[i]
            if bi is None:
                continue
            for j in range(i + 1, be):
                bj = bboxes[j]
                if bj is None:
                    continue
                if min(bi[3], bj[3]) - max(bi[1], bj[1]) <= 0.0:
                    continue
                if bi[2] + min_gutter <= bj[0]:
                    gutters.append((bi[2], bj[0]))
                elif bj[2] + min_gutter <= bi[0]:
                    gutters.append((bj[2], bi[0]))

        if not gutters:
            continue

        # Identify blocks in this band that horizontally bridge any side-by-side gutter
        seg_start = bs
        for k in range(bs, be):
            bk = bboxes[k]
            is_bridge = bk is None or any(bk[0] < gx1 - 2.0 and bk[2] > gx2 + 2.0 for gx1, gx2 in gutters)
            if is_bridge:
                _reorder_subslice(seg_start, k)
                seg_start = k + 1
        _reorder_subslice(seg_start, be)

    return items


def _fix_local_heading_order(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bubble inverted headings above immediately preceding overlapping blocks that sit geometrically below them.

    Fixes local reading-order inversions (e.g. `paragraph -> subheading -> heading` within the same column)
    without disturbing multi-column left-to-right flow.
    """
    items = list(res_list)
    for i in range(1, len(items)):
        cur = items[i]
        lbl = (cur.get("block_label") or "").strip().lower()
        cb = cur.get("block_bbox")
        if lbl not in _HEADING_LABELS or not isinstance(cb, (list, tuple)) or len(cb) != 4:
            continue
        cx1, cy1, cx2, cy2 = (float(v) for v in cb)
        cw = max(1.0, cx2 - cx1)
        ch = max(1.0, cy2 - cy1)
        max_gap = max(180.0, 4.0 * ch)

        j = i
        while j > 0:
            prev = items[j - 1]
            pb = prev.get("block_bbox")
            if not isinstance(pb, (list, tuple)) or len(pb) != 4:
                break
            px1, py1, px2, py2 = (float(v) for v in pb)
            pw = max(1.0, px2 - px1)
            overlap_x = min(cx2, px2) - max(cx1, px1)
            overlap_ratio = overlap_x / min(cw, pw)
            # Only bubble if horizontally overlapping in same column/span AND strictly above prev within local gap
            if overlap_ratio >= 0.30 and cy2 <= py1 + 8.0 and (py1 - cy2) <= max_gap:
                items[j - 1], items[j] = items[j], items[j - 1]
                j -= 1
            else:
                break
    return items


_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:[-–—]\s*\d{1,4}\s*[-–—]|\d{1,4}|(?:page|p\.?|頁)\s*\d+(?:\s*/\s*\d+)?|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)


def _reclassify_spurious_headers_footers(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Demote mislabeled Paddle `header`/`footer` blocks back to `paragraph` (`include_in_markdown=True`).

    Keeps genuine headers/footers:
    - Page numbers (`source_label == "number"` or page-number regex).
    - Repeating headers/footers appearing on >= 2 distinct pages in multi-page documents.
    - Non-repeating blocks only if they sit inside the extreme margin strip (`header`: y2 <= 8%, `footer`: y1 >= 92%).
    Blocks outside the 15% top/bottom zone are always promoted back to `paragraph`.
    """
    page_heights: dict[int, float] = {}
    for pm in pages_meta or []:
        pno = pm.get("page_no")
        ph = pm.get("height")
        if pno is not None and ph:
            page_heights[int(pno)] = float(ph)

    num_pages = len(page_heights) or len(
        {(b.get("provenance") or {}).get("page_no") for b in blocks if (b.get("provenance") or {}).get("page_no")}
    )

    def _template(txt: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"\d+", "#", txt.strip().lower()))

    pages_by_tmpl: dict[tuple[str, str], set[int]] = {}
    for blk in blocks:
        btype = blk.get("type")
        if btype not in ("header", "footer"):
            continue
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        pno = int((blk.get("provenance") or {}).get("page_no") or 1)
        pages_by_tmpl.setdefault((btype, _template(txt)), set()).add(pno)

    for blk in blocks:
        btype = blk.get("type")
        if btype not in ("header", "footer"):
            continue
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        prov = blk.get("provenance") or {}
        if prov.get("source_label") == "number" or _PAGE_NUMBER_RE.match(txt):
            continue

        pno = int(prov.get("page_no") or 1)
        ph = page_heights.get(pno)
        bbox = prov.get("bbox")
        y1_ratio: float | None = None
        y2_ratio: float | None = None
        if ph and ph > 0 and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            y1_ratio = float(bbox[1]) / ph
            y2_ratio = float(bbox[3]) / ph

        demote = False
        if btype == "footer" and y1_ratio is not None and y1_ratio < 0.85:
            demote = True
        elif btype == "header" and y2_ratio is not None and y2_ratio > 0.15:
            demote = True
        elif num_pages >= 2:
            repeats = len(pages_by_tmpl.get((btype, _template(txt)), set())) >= 2
            if not repeats:
                if btype == "footer" and (y1_ratio is None or y1_ratio < 0.92):
                    demote = True
                elif btype == "header" and (y2_ratio is None or y2_ratio > 0.08):
                    demote = True

        if demote:
            blk["type"] = "paragraph"
            blk["include_in_markdown"] = True

    return blocks


def from_paddle(
    pages_raw: list[dict[str, Any]] | str | Path,
    *,
    source_file: str = "",
    source_format: str = "pdf",
    sheet_name: str | None = None,
    red_flags: list[str] | tuple[str, ...] = (),
    pdf_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Convert PaddleOCR-VL-1.6 per-page JSON list into Unified Schema v1.0.0."""
    pages_data = json.loads(Path(pages_raw).read_text(encoding="utf-8")) if isinstance(pages_raw, (str, Path)) else pages_raw
    if isinstance(pages_data, dict):
        pages_data = [pages_data]

    out_dir = Path(output_dir).resolve() if output_dir is not None else None
    pdf_doc = None
    page_cache: dict[int, Any] = {}
    if pdf_path is not None and out_dir is not None and Path(pdf_path).exists():
        import pypdfium2 as pdfium

        pdf_doc = pdfium.PdfDocument(str(pdf_path))

    blocks: list[dict[str, Any]] = []
    pages_meta: list[dict[str, Any]] = []
    heading_path: list[str] = [_normalize_text(sheet_name)] if sheet_name else []
    order = 0
    sheet_prefix = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', sheet_name)}_" if sheet_name else ""

    try:
        for p_idx, raw_page in enumerate(pages_data, start=1):
            page = raw_page["res"] if isinstance(raw_page, dict) and isinstance(raw_page.get("res"), dict) else raw_page
            page_no = (page.get("page_index") or 0) + 1 if page.get("page_index") is not None else p_idx
            page_w = page.get("width")
            page_h = page.get("height")
            angle = int(((page.get("doc_preprocessor_res") or {}).get("angle")) or 0) % 360
            orig_w, orig_h = (page_h, page_w) if angle in (90, 270) else (page_w, page_h)
            pages_meta.append({"page_no": page_no, "width": orig_w, "height": orig_h})
            res_list = _fix_local_heading_order(
                _fix_multicolumn_zigzag(
                    _merge_paddle_reading_order(page.get("parsing_res_list") or []),
                    page_w=page_w,
                    page_h=page_h,
                )
            )
            # A separate title box can repeat the first line of an overlapping text region.
            page_start = len(blocks)
            for blk in res_list:
                lbl = (blk.get("block_label") or "text").strip()
                content = _normalize_text((blk.get("block_content") or "").strip())
                raw_bbox = blk.get("block_bbox")
                prov = {
                    "page_no": page_no,
                    "page_end": None,
                    "bbox": _unrotate_bbox(raw_bbox, angle, orig_w, orig_h),
                    "source_backend": "pdf_paddle",
                    "source_label": lbl,
                    "source_id": str(blk.get("block_id", "")),
                }

                if lbl in _PADDLE_HEADING_MAP:
                    lvl = _PADDLE_HEADING_MAP[lbl]
                    heading_path = _update_heading_path(heading_path, lvl, content)
                    order += 1
                    blocks.append(_make_block(order, "heading", heading_path, content, {"level": lvl}, prov))
                elif lbl in _PADDLE_LIST_LABELS:
                    items = [{"text": re.sub(r"^[-*•]\s+", "", ln.strip()), "level": 0} for ln in content.splitlines() if ln.strip()]
                    order += 1
                    blocks.append(_make_block(order, "list", heading_path, "", {"ordered": False, "items": items}, prov))
                elif lbl == "table":
                    is_html = "<table" in content.lower()
                    has_merged = "colspan" in content.lower() or "rowspan" in content.lower()
                    order += 1
                    blocks.append(_make_block(order, "table", heading_path, "", {
                        "caption": "",
                        "html": content if is_html else "",
                        "markdown": "" if is_html else content,
                        "has_merged_cells": has_merged,
                        "image_path": None,
                    }, prov))
                elif lbl in ("display_formula", "inline_formula"):
                    latex = sanitize_latex(content)
                    order += 1
                    blocks.append(_make_block(order, "formula", heading_path, "", {"latex": latex, "display": lbl == "display_formula"}, prov))
                elif lbl == "algorithm":
                    order += 1
                    blocks.append(_make_block(order, "code", heading_path, content, {"language": ""}, prov))
                elif lbl in _PADDLE_FIGURE_LABELS:
                    order += 1
                    img_path = ""
                    if pdf_doc is not None and out_dir is not None:
                        img_path = _crop_pdf_figure(
                            pdf_doc, page_cache, page_no, raw_bbox,
                            page_w, page_h, out_dir, f"{sheet_prefix}p{page_no:02d}_fig_{order:04d}",
                            angle=angle,
                        )
                    blocks.append(_make_block(order, "figure", heading_path, "", {"caption": "", "image_path": img_path, "ocr_text": content}, prov))
                elif lbl in _PADDLE_FOOTNOTE_LABELS:
                    if content:
                        marker = _extract_footnote_marker(content)
                        fn_payload: dict[str, Any] = {"detection_source": "native"}
                        if marker:
                            fn_payload["marker"] = marker
                        order += 1
                        blocks.append(_make_block(order, "footnote", heading_path, content, fn_payload, prov))
                elif lbl in _PADDLE_CAPTION_LABELS:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "caption", heading_path, content, {}, prov))
                elif lbl in ("header", "footer", "number"):
                    btype = "header" if lbl == "header" else "footer"
                    order += 1
                    blocks.append(_make_block(order, btype, heading_path, content, {}, prov, include_in_markdown=False))
                else:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "paragraph", heading_path, content, {}, prov))
            page_blocks = blocks[page_start:]
            filtered = []
            for block in page_blocks:
                text = block["text"]
                box = block["provenance"]["bbox"]
                if block["type"] == "paragraph" and text and "\n" not in text and box:
                    area = (box[2] - box[0]) * (box[3] - box[1])
                    for other in page_blocks:
                        other_box = other["provenance"]["bbox"]
                        lines = other["text"].splitlines()
                        if other["type"] != "paragraph" or not other_box or len(lines) < 2 or lines[0] != text:
                            continue
                        overlap = (
                            max(0, min(box[2], other_box[2]) - max(box[0], other_box[0]))
                            * max(0, min(box[3], other_box[3]) - max(box[1], other_box[1]))
                        )
                        if area > 0 and overlap / area >= 0.5:
                            break
                    else:
                        filtered.append(block)
                    continue
                filtered.append(block)
            blocks[page_start:] = filtered
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    blocks = _reclassify_spurious_headers_footers(blocks, pages_meta=pages_meta)
    heights = {page["page_no"]: page["height"] for page in pages_meta}

    def _footer_at_bottom(block: dict[str, Any]) -> bool:
        prov = block["provenance"]
        bbox = prov.get("bbox")
        height = heights.get(prov["page_no"])
        return bool(block["type"] == "footer" and bbox and height and bbox[1] >= 0.92 * height)

    blocks.sort(key=lambda block: (block["provenance"]["page_no"], _footer_at_bottom(block)))
    for n, block in enumerate(blocks, 1):
        block["id"] = f"b_{n:04d}"
        block["order"] = n
    blocks = _attach_captions(blocks, pages_meta=pages_meta)
    blocks = _promote_footnotes(blocks, pages_meta=pages_meta)
    doc_name = source_file or "document.pdf"
    return {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": Path(doc_name).stem,
            "source_file": doc_name,
            "source_format": source_format,
            "parser_backend": "pdf_paddle",
            "sheet_name": sheet_name,
            "num_pages": len(pages_data),
            "languages": [],
            "red_flags": list(red_flags),
        },
        "pages": pages_meta,
        "blocks": blocks,
    }
