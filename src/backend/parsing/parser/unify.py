"""Unify `xml_docling` and `pdf_paddle` raw JSON outputs into DocuMind Unified Schema v1.0.0."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"

_DOCLING_HEADING_LABELS = {"title", "section_header"}
_PADDLE_HEADING_MAP = {"doc_title": 1, "paragraph_title": 2}
_PADDLE_PARAGRAPH_LABELS = {"text", "abstract", "aside_text"}
_PADDLE_LIST_LABELS = {"reference", "content"}
_PADDLE_FIGURE_LABELS = {"image", "chart", "seal"}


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
        txt = (c.get("text") or "").strip().replace("\n", " ")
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
            val = (c.get("text") or "").strip().replace("\n", " ")
            parts.append(f"<{tag}{attrs}>{val}</{tag}>")
        html_rows.append(f"<tr>{''.join(parts)}</tr>")
    html_rows.append("</table>")

    # Flat Markdown fallback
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
    heading_path: list[str] = [sheet_name] if sheet_name else []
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
                txt = (target.get("text") or target.get("orig") or "").strip()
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
                    sname = (item.get("name") or "").strip()
                    if sname:
                        heading_path = _update_heading_path(heading_path, 1, sname)
                        order += 1
                        blocks.append(_make_block(order, "heading", heading_path, sname, {"level": 1}, _prov(item)))
                    _walk(item)
                else:
                    _walk(item)
                continue

            if ref.startswith("#/texts/"):
                txt = (item.get("text") or item.get("orig") or "").strip()
                if txt:
                    if lbl in _DOCLING_HEADING_LABELS:
                        lvl = 1 if lbl == "title" else int(item.get("level") or 2)
                        heading_path = _update_heading_path(heading_path, lvl, txt)
                        order += 1
                        blocks.append(_make_block(order, "heading", heading_path, txt, {"level": lvl}, _prov(item)))
                    elif lbl == "formula":
                        order += 1
                        blocks.append(_make_block(order, "formula", heading_path, "", {"latex": txt, "display": True}, _prov(item)))
                    elif lbl == "code":
                        order += 1
                        blocks.append(_make_block(order, "code", heading_path, txt, {"language": item.get("code_language", "")}, _prov(item)))
                    elif lbl == "footnote":
                        order += 1
                        blocks.append(_make_block(order, "footnote", heading_path, txt, {}, _prov(item)))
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


def _merge_paddle_reading_order(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order PaddleOCR-VL blocks by `block_order` while placing `block_order=None` blocks (e.g. images/charts)
    in their true geometric/column position instead of shoving them to the end of the page.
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

    result = list(ordered)
    for u in unordered:
        ub = _valid_bbox(u)
        uid = u.get("block_id")
        insert_at: int | None = None

        if ub is not None:
            uy1, uy_mid = ub[1], 0.5 * (ub[1] + ub[3])
            last_col_above: int | None = None
            for idx, cur in enumerate(result):
                cb = _valid_bbox(cur)
                if cb is None:
                    continue
                if _x_overlap_ratio(ub, cb) >= 0.25:
                    cy1, cy_mid = cb[1], 0.5 * (cb[1] + cb[3])
                    if uy1 < cy1 and uy_mid < cy_mid:
                        insert_at = idx
                        break
                    last_col_above = idx
            if insert_at is None and last_col_above is not None:
                insert_at = last_col_above + 1

        if insert_at is None and isinstance(uid, int):
            for idx, cur in enumerate(result):
                cid = cur.get("block_id")
                if isinstance(cid, int) and cid > uid:
                    insert_at = idx
                    break

        if insert_at is None:
            result.append(u)
        else:
            result.insert(insert_at, u)

    return result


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
    heading_path: list[str] = [sheet_name] if sheet_name else []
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
                _merge_paddle_reading_order(page.get("parsing_res_list") or [])
            )
            for blk in res_list:
                lbl = (blk.get("block_label") or "text").strip()
                content = (blk.get("block_content") or "").strip()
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
                    latex = content.strip("$").strip()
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
                elif lbl == "footnote":
                    order += 1
                    blocks.append(_make_block(order, "footnote", heading_path, content, {}, prov))
                elif lbl in ("header", "footer", "number"):
                    btype = "header" if lbl == "header" else "footer"
                    order += 1
                    blocks.append(_make_block(order, btype, heading_path, content, {}, prov, include_in_markdown=False))
                else:
                    if content:
                        order += 1
                        blocks.append(_make_block(order, "paragraph", heading_path, content, {}, prov))
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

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
