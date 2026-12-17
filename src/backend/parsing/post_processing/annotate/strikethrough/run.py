"""Unified strikethrough post-processor (Office XML `⟦DEL⟧` markers + PDF vector/vision)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.parsing.post_processing.annotate.strikethrough.pdf.run import (
    annotate_pdf_strikethrough,
)
from backend.parsing.post_processing.annotate.strikethrough.source import project_strikes
from backend.parsing.post_processing.annotate.strikethrough.xml import (
    DEL_END,
    DEL_START,
)

_DEL_RE = re.compile(re.escape(DEL_START) + r"(.*?)" + re.escape(DEL_END), re.DOTALL)


def _wrap_md_strike(inner: str) -> str:
    """Wrap struck text with `~~...~~` per non-empty line so `remark-gfm` renders cleanly."""
    if not inner:
        return ""
    lines = inner.split("\n")
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue
        lead_len = len(line) - len(line.lstrip())
        trail_len = len(line) - len(line.rstrip())
        lead = line[:lead_len]
        trail = line[len(line) - trail_len :] if trail_len else ""
        out.append(f"{lead}~~{stripped}~~{trail}")
    return "\n".join(out)


def _replace_del_markers(text: str, *, html_mode: bool = False) -> str:
    if not text or DEL_START not in text:
        return text
    if html_mode:
        return _DEL_RE.sub(r"<del>\1</del>", text)
    return _DEL_RE.sub(lambda m: _wrap_md_strike(m.group(1)), text)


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


def _resolve_strikethrough_pdf(src_json: Path, pdf_path: str | Path | None) -> Path | None:
    if pdf_path is not None:
        cand = Path(pdf_path).resolve()
        return cand if cand.exists() else None
    for cand in (src_json.parent / f"{src_json.stem}_dirty.pdf", src_json.parent / f"{src_json.stem}.pdf"):
        if cand.exists():
            return cand
    return None


def run_strikethrough(
    unified_json_path: str | Path,
    *,
    pdf_path: str | Path | None = None,
    source_path: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run both XML marker normalization and PDF strikethrough annotation (`<stem>_dirty.pdf` or `<stem>.pdf`)."""
    src = Path(unified_json_path).resolve()
    doc = json.loads(src.read_text(encoding="utf-8"))

    xml_updated = normalize_del_markers(doc)
    pdf_stats = {"scanned": 0, "direct_wrapped": 0, "vision_annotated": 0}

    resolved_pdf = _resolve_strikethrough_pdf(src, pdf_path)
    if resolved_pdf is not None and doc.get("document", {}).get("parser_backend") != "xml_docling":
        pdf_stats = annotate_pdf_strikethrough(doc, resolved_pdf, **kwargs)
        if source_path:
            count = project_strikes(source_path, doc["blocks"])
            if source_path.suffix.lower() == ".pdf":
                pdf_stats["direct_wrapped"] += count
            else:
                xml_updated += count

    src.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"xml_updated": xml_updated, **pdf_stats}
