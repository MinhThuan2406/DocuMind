from __future__ import annotations

import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from PIL import Image

from src.markdown import _deprecated, _page_number
from src.models import UnifiedDocumentIR

from .documind_markdown import (
    _bench_element_block,
    _is_furniture,
    bench_ir_to_markdown,
    export_ir_blocks,
)

PARSEBENCH_SUBSETS = (
    "text",
    "headings",
    "strikeout",
    "underline",
    "tables",
    "complex_table_headers",
    "financial_tables",
    "insurance_filing_tables",
    "dense_tables",
    "charts",
    "layout",
    "forms",
    "fillable_forms",
)
SMOKE_PARSEBENCH_SUBSETS = ("text", "tables", "charts", "layout", "forms", "strikeout")

_LAYOUT_TYPE_MAP = {
    "title": "title",
    "section_header": "section-header",
    "list_item": "list-item",
    "table": "table",
    "formula": "formula",
    "code": "code",
    "figure": "picture",
    "chart": "picture",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "page-header",
    "page_footer": "page-footer",
}


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ir_page_markdowns(
    ir: UnifiedDocumentIR, *, include_furniture: bool = False
) -> dict[int, str]:
    tables = {t.id: t for t in ir.tables if not _deprecated(t)}
    diagrams = {d.id: d for d in ir.diagrams if not _deprecated(d)}
    num_pages = ir.metadata.pages_or_slides or max(
        (_page_number(e) or 1 for e in ir.elements), default=1
    )
    by_page: dict[int, list[str]] = defaultdict(list)
    for element in ir.elements:
        if _deprecated(element):
            continue
        if not include_furniture and _is_furniture(element):
            continue
        pno = _page_number(element) or 1
        rendered = _bench_element_block(element, tables, diagrams)
        if rendered:
            by_page[pno].append(rendered)
    out: dict[int, str] = {}
    for pno in range(1, num_pages + 1):
        chunks = by_page.get(pno, [])
        out[pno] = ("\n\n".join(chunks) + "\n") if chunks else ""
    return out


def _image_to_pdf(image_path: Path, pdf_path: Path) -> None:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.save(pdf_path, "PDF", resolution=72.0)


def _build_parsebench_result(
    ir: UnifiedDocumentIR,
    *,
    example_id: str,
    source_file_path: str,
    started_at: str,
    completed_at: str,
    latency_ms: int,
) -> dict[str, Any]:
    full_md = bench_ir_to_markdown(ir, include_furniture=False)
    page_mds = _ir_page_markdowns(ir, include_furniture=False)
    exported = export_ir_blocks(ir, include_furniture=True)

    pages_ir = [
        {"page_index": pno - 1, "markdown": page_mds.get(pno, "")}
        for pno in sorted(page_mds)
    ]

    blocks_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for blk in exported["blocks"]:
        pno = blk.get("page") or 1
        blocks_by_page[pno].append(blk)

    layout_pages: list[dict[str, Any]] = []
    for pinfo in exported["pages"]:
        pno = int(pinfo["page"])
        size = pinfo.get("page_size_pt") or [0.0, 0.0]
        pw, ph = float(size[0] or 0.0), float(size[1] or 0.0)
        items: list[dict[str, Any]] = []
        for blk in blocks_by_page.get(pno, []):
            bbox = blk.get("bbox_pt")
            if not bbox or len(bbox) != 4 or pw <= 0 or ph <= 0:
                continue
            x0, y0, x1, y1 = [float(v) for v in bbox]
            w = max(0.0, x1 - x0)
            h = max(0.0, y1 - y0)
            if w <= 0 or h <= 0:
                continue
            btype = _LAYOUT_TYPE_MAP.get(blk.get("type", "text"), "text")
            md_val = (
                blk.get("table_html") or blk.get("markdown") or blk.get("text") or ""
            )
            seg = {"x": x0, "y": y0, "w": w, "h": h, "label": btype}
            items.append(
                {
                    "type": btype,
                    "md": md_val,
                    "html": blk.get("table_html") or "",
                    "value": blk.get("text") or "",
                    "bbox": seg,
                    "layout_segments": [seg],
                }
            )
        layout_pages.append(
            {
                "page_number": pno,
                "width": pw if pw > 0 else None,
                "height": ph if ph > 0 else None,
                "md": page_mds.get(pno, ""),
                "items": items,
            }
        )

    return {
        "request": {
            "example_id": example_id,
            "source_file_path": source_file_path,
            "product_type": "parse",
        },
        "pipeline_name": "documind",
        "product_type": "parse",
        "raw_output": {},
        "output": {
            "task_type": "parse",
            "example_id": example_id,
            "pipeline_name": "documind",
            "markdown": full_md,
            "pages": pages_ir,
            "layout_pages": layout_pages,
        },
        "started_at": started_at,
        "completed_at": completed_at,
        "latency_in_ms": max(0, int(latency_ms)),
    }
