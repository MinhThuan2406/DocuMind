"""Document-wide heading level assignment (H1-H6) and `heading_path` rebuild."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from statistics import median
from typing import Any

_CIRCLED_RE = re.compile(r"^[①-⑳㉑-㉟]")
_NUMBERING_PATTERNS: tuple[tuple[re.Pattern[str], str | None], ...] = (
    (re.compile(r"^第\s*[0-9一二三四五六七八九十百千]+\s*([章節条款編部項])"), None),
    (re.compile(r"^(\d+(?:\.\d+)*)(?:[.)]\s*|\s+)(?=\S)"), "decimal"),
    (re.compile(r"^\(\d+\)"), "paren"),
    (re.compile(r"^[IVX]+[.)]\s"), "roman"),
    (re.compile(r"^[A-Z][.)]\s"), "letter"),
)


def _numbering_scheme(text: str) -> tuple[str, int] | None:
    if _CIRCLED_RE.match(text):
        return "circled", 1
    norm = unicodedata.normalize("NFKC", text).strip()
    for pat, scheme in _NUMBERING_PATTERNS:
        m = pat.match(norm)
        if m:
            if scheme == "decimal":
                return scheme, m.group(1).count(".") + 1
            return scheme or m.group(1), 1
    return None


def _heading_line_height(blk: dict[str, Any]) -> float:
    bbox = (blk.get("provenance") or {}).get("bbox")
    if not bbox or len(bbox) < 4:
        return 0.0
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    lines = (blk.get("text") or "").count("\n") + 1
    return max(0.0, min(x1 - x0, y1 - y0)) / lines


def _size_ranks(sizes: list[float], limit: int = 4) -> dict[float, int]:
    ranks: dict[float, int] = {}
    anchor: float | None = None
    rank = 0
    for size in sorted(set(sizes), reverse=True):
        if anchor is None:
            anchor = size
        elif size < 0.9 * anchor and rank < limit - 1:
            anchor = size
            rank += 1
        ranks[size] = rank
    return ranks


def assign_heading_levels(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign document-wide H1-H6 levels from numbering schemes + line-height clusters and rebuild `heading_path`."""
    headings = [
        b
        for b in blocks
        if b.get("type") == "heading"
        and b.get("include_in_markdown", True)
        and (b.get("provenance") or {}).get("source_label") != "sheet"
        and (b.get("text") or "").strip()
    ]
    if not headings:
        return blocks

    paddle_headings = [h for h in headings if (h.get("provenance") or {}).get("source_backend") == "pdf_paddle"]
    if paddle_headings:
        has_sheet_roots = any(
            b.get("type") == "heading" and (b.get("provenance") or {}).get("source_label") == "sheet"
            for b in blocks
        )
        base_offset = 1 if has_sheet_roots else 0

        schemes = [_numbering_scheme((h.get("text") or "").strip()) for h in paddle_headings]
        sizes = [_heading_line_height(h) for h in paddle_headings]
        ranks = _size_ranks(sizes)

        depths: dict[str, int] = {}
        heights: dict[str, list[int]] = defaultdict(list)
        for scheme, size in zip(schemes, sizes, strict=True):
            if scheme:
                depths[scheme[0]] = max(depths.get(scheme[0], 0), scheme[1])
                heights[scheme[0]].append(ranks[size])

        order = sorted(depths, key=lambda name: median(heights[name]))
        offsets: dict[str, int] = {}
        total = 0
        for name in order:
            offsets[name] = total
            total += depths[name]

        # Chapters and articles form their own hierarchy, independent of unrelated numbering styles.
        legal_schemes = [name for name in "編部章節款条項" if name in depths]
        for index, name in enumerate(legal_schemes):
            offsets[name] = index

        numbered_by_rank: dict[int, list[int]] = defaultdict(list)
        for h, scheme, size in zip(paddle_headings, schemes, sizes, strict=True):
            is_doc_title = (h.get("provenance") or {}).get("source_label") == "doc_title"
            if scheme and not is_doc_title:
                numbered_by_rank[ranks[size]].append(offsets[scheme[0]] + scheme[1])

        for h, scheme, size in zip(paddle_headings, schemes, sizes, strict=True):
            is_doc_title = (h.get("provenance") or {}).get("source_label") == "doc_title"
            if is_doc_title:
                lvl = 1 + base_offset
            elif scheme:
                lvl = base_offset + offsets[scheme[0]] + scheme[1]
            elif numbered_by_rank[ranks[size]]:
                lvl = base_offset + min(numbered_by_rank[ranks[size]])
            else:
                r = ranks[size]
                lvl = base_offset + 1 + sum(depths[name] for name in order if median(heights[name]) < r)
            h.setdefault("payload", {})["level"] = lvl

    # Rebuild consistent `heading_path` for every block in document order
    stack: list[tuple[int, str]] = []
    end_page = None
    for blk in blocks:
        prov = blk.get("provenance") or {}
        page = prov.get("page_no")
        if end_page is not None and page and page > end_page:
            stack.clear()
            blk.setdefault("provenance", {})["section_start"] = True
            end_page = None
        if blk.get("type") == "footer" and re.fullmatch(
            r"Page\s+([1-9]\d*)\s*(?:/|of)\s*\1", (blk.get("text") or "").strip(), re.I
        ):
            end_page = page
        if blk.get("type") == "heading" and blk.get("include_in_markdown", True):
            txt = (blk.get("text") or "").strip()
            rank = int((blk.get("payload") or {}).get("level") or 1)
            inferred = (blk.get("provenance") or {}).get("source_backend") == "pdf_paddle"
            if not inferred:
                rank = max(1, min(rank, 6))
            while stack and stack[-1][0] >= rank:
                stack.pop()
            if txt:
                # Compare inferred ranks before compressing gaps so sibling headings stay siblings.
                if inferred:
                    del stack[5:]
                    blk.setdefault("payload", {})["level"] = len(stack) + 1
                stack.append((rank, txt))
            blk["heading_path"] = [t for _, t in stack]
        elif blk.get("include_in_markdown", True):
            blk["heading_path"] = [t for _, t in stack]

    return blocks
