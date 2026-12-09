"""Unified strikethrough post-processor (Office XML `⟦DEL⟧` markers + PDF vector/vision)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.parsing.post_processing.annotate.strikethrough.pdf.run import annotate_pdf_strikethrough
from backend.parsing.post_processing.annotate.strikethrough.xml import DEL_END, DEL_START

_DEL_RE = re.compile(re.escape(DEL_START) + r"(.*?)" + re.escape(DEL_END), re.DOTALL)


def _replace_del_markers(text: str, *, html_mode: bool = False) -> str:
    if not text or DEL_START not in text:
        return text
    if html_mode:
        return _DEL_RE.sub(r"<del>\1</del>", text)
    return _DEL_RE.sub(r"~~\1~~", text)


def normalize_del_markers(doc: dict[str, Any]) -> int:
    """Convert `⟦DEL⟧...⟦/DEL⟧` markers (from `xml.py`) into `~~...~~` or `<del>...</del>`."""
    updated = 0
    for blk in doc.get("blocks") or []:
        btype = blk.get("type", "")
        changed = False
        if blk.get("text") and DEL_START in blk["text"]:
            blk["text"] = _replace_del_markers(blk["text"], html_mode=False)
            changed = True
        payload = blk.get("payload") or {}
        if btype == "table":
            for key, is_html in (("html", True), ("markdown", False)):
                val = payload.get(key) or ""
                if DEL_START in val:
                    payload[key] = _replace_del_markers(val, html_mode=is_html)
                    changed = True
        elif btype == "list":
            for it in payload.get("items") or []:
                if isinstance(it, dict) and it.get("text") and DEL_START in it["text"]:
                    it["text"] = _replace_del_markers(it["text"], html_mode=False)
                    changed = True
        elif btype == "formula":
            val = payload.get("latex") or ""
            if DEL_START in val:
                payload["latex"] = _replace_del_markers(val, html_mode=False)
                changed = True
        if changed:
            updated += 1
    return updated


def run_strikethrough(
    unified_json_path: str | Path,
    *,
    pdf_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run both XML marker normalization and PDF strikethrough annotation."""
    src = Path(unified_json_path).resolve()
    doc = json.loads(src.read_text(encoding="utf-8"))

    xml_updated = normalize_del_markers(doc)
    pdf_stats = {"scanned": 0, "direct_wrapped": 0, "vision_annotated": 0}

    if pdf_path:
        resolved_pdf: Path | None = Path(pdf_path).resolve()
    else:
        resolved_pdf = next(
            (p for p in (src.parent / f"{src.stem}_dirty.pdf", src.parent / f"{src.stem}.pdf") if p.exists()),
            None,
        )

    if resolved_pdf is not None and resolved_pdf.exists():
        pdf_stats = annotate_pdf_strikethrough(doc, resolved_pdf, **kwargs)

    src.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"xml_updated": xml_updated, **pdf_stats}
