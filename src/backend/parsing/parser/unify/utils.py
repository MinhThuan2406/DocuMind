"""Shared Unified Schema v1.0.0 builders and text/heading helpers."""

from __future__ import annotations

import re
from typing import Any

SCHEMA_VERSION = "1.0.0"

_DOCLING_HEADING_LABELS = {"title", "section_header"}
_DOCLING_CAPTION_LABELS = {"caption"}
_PADDLE_HEADING_MAP = {"doc_title": 1, "paragraph_title": 2}
_PADDLE_PARAGRAPH_LABELS = {"text", "abstract", "aside_text"}
_PADDLE_LIST_LABELS = {"reference", "content"}
_PADDLE_FIGURE_LABELS = {"image", "chart", "seal"}
_PADDLE_FOOTNOTE_LABELS = {"footnote", "vision_footnote"}
_PADDLE_CAPTION_LABELS = {"figure_title", "table_title", "chart_title"}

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


def _update_heading_path(path: list[str], level: int, title: str) -> list[str]:
    lvl = max(1, min(level, 6))
    new_path = path[: lvl - 1]
    new_path.append(title)
    return new_path


