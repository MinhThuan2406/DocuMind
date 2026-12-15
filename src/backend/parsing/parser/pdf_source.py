"""Recover native PDF content and keep raster inputs available for vision."""

from __future__ import annotations

from difflib import SequenceMatcher
import html
from pathlib import Path
import unicodedata

import pymupdf
from PIL import Image, ImageOps, ImageSequence

from backend.parsing.parser.ooxml_comments import CommentThread, _build_comment_block
from backend.parsing.parser.unify import _make_block
from backend.parsing.post_processing.render.table import _HTMLTableParser


def _renumber(blocks: list[dict]) -> None:
    for order, block in enumerate(blocks, 1):
        block["id"], block["order"] = f"b_{order:04d}", order


def _scale(page, metadata: dict) -> tuple[float, float]:
    return ((metadata.get("width") or page.rect.width) / page.rect.width,
            (metadata.get("height") or page.rect.height) / page.rect.height)


def attach_pdf_annotations(document: dict, source: Path) -> int:
    blocks = document["blocks"]
    sizes = {page["page_no"]: page for page in document["pages"]}
    count = 0
    with pymupdf.open(source) as pdf:
        for page in pdf:
            page_no = page.number + 1
            sx, sy = _scale(page, sizes.get(page_no, {}))
            for annotation in page.annots() or ():
                subtype = annotation.type[1]
                info = annotation.info
                if not info.get("content") and subtype != "Ink":
                    continue
                rect = annotation.rect * page.rotation_matrix
                bbox = [rect.x0 * sx, rect.y0 * sy, rect.x1 * sx, rect.y1 * sy]
                reference = info.get("id") or str(annotation.xref)
                thread = CommentThread(reference, info.get("title", ""), info.get("creationDate", ""),
                                       info.get("content", ""))
                position = next((index for index, block in enumerate(blocks)
                                 if (block["provenance"].get("page_no") or page_no) > page_no or
                                 (block["provenance"].get("page_no") == page_no and
                                  block["provenance"].get("bbox") and block["provenance"]["bbox"][1] > bbox[3])),
                                len(blocks))
                preceding = blocks[position - 1] if position else None
                heading = preceding["heading_path"] if preceding and preceding["provenance"].get("page_no") == page_no else []
                block = _build_comment_block(thread, page_no=page_no, heading_path=heading, source_backend="pdf_native",
                                             source_label="pdf_annotation", source_id=reference)
                block["provenance"]["bbox"] = bbox
                block["payload"]["subtype"] = subtype
                if subtype == "Ink":
                    # Paddle can label the visible stroke as a figure. Keep the native ink instead.
                    for candidate in blocks[:]:
                        candidate_provenance = candidate["provenance"]
                        if candidate["type"] != "figure" or candidate_provenance.get("page_no") != page_no:
                            continue
                        figure_bbox = candidate_provenance.get("bbox")
                        if figure_bbox:
                            figure = pymupdf.Rect(figure_bbox)
                            if figure.get_area() and (pymupdf.Rect(bbox) & figure).get_area() / figure.get_area() >= .9:
                                index = blocks.index(candidate)
                                blocks.pop(index)
                                if index < position:
                                    position -= 1
                    strokes = []
                    for stroke in annotation.vertices or []:
                        points = [pymupdf.Point(x, y) * page.rotation_matrix for x, y in stroke]
                        strokes.append([[point.x * sx, point.y * sy] for point in points])
                    block["payload"]["ink_strokes"] = strokes
                blocks.insert(position, block)
                count += 1
            for link_idx, link in enumerate(page.get_links() or (), 1):
                target = link.get("uri") or link.get("file") or ""
                if not target or link.get("from") is None:
                    continue
                rect = pymupdf.Rect(link["from"]) * page.rotation_matrix
                bbox = [rect.x0 * sx, rect.y0 * sy, rect.x1 * sx, rect.y1 * sy]
                reference = link.get("id") or f"p{page_no}_link_{link_idx}"
                thread = CommentThread(reference, "", "", target)
                position = next((index for index, block in enumerate(blocks)
                                 if (block["provenance"].get("page_no") or page_no) > page_no or
                                 (block["provenance"].get("page_no") == page_no and
                                  block["provenance"].get("bbox") and block["provenance"]["bbox"][1] > bbox[3])),
                                len(blocks))
                preceding = blocks[position - 1] if position else None
                heading = preceding["heading_path"] if preceding and preceding["provenance"].get("page_no") == page_no else []
                block = _build_comment_block(thread, page_no=page_no, heading_path=heading, source_backend="pdf_native",
                                             source_label="pdf_annotation", source_id=reference)
                block["provenance"]["bbox"] = bbox
                block["payload"]["subtype"] = "Link"
                block["payload"]["uri"] = target
                blocks.insert(position, block)
                count += 1
    if count:
        _renumber(blocks)
    return count


def _comparison_key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def _restore_native_table(page, region: pymupdf.Rect, block: dict) -> bool:
    payload = block["payload"]
    parser = _HTMLTableParser()
    parser.feed(payload.get("html") or "")
    if page.rotation or not parser.rows or payload.get("has_merged_cells"):
        return False
    cols = len(parser.rows[0])
    if any(len(row) != cols or any(c["rowspan"] != 1 or c["colspan"] != 1 for c in row) for row in parser.rows):
        return False
    clip = pymupdf.Rect(region.x0 - 2, region.y0 - 2, region.x1 + 2, region.y1 + 2) & page.rect
    for table in page.find_tables(clip=clip, strategy="lines_strict").tables:
        if table.row_count != len(parser.rows) or table.col_count != cols:
            continue
        bounds = pymupdf.Rect(table.bbox)
        if (bounds & region).get_area() < .8 * max(bounds.get_area(), region.get_area()):
            continue
        native = table.extract()
        if not all(_comparison_key(cell["text"]) == _comparison_key(value or "")
                   for cell, value in zip(parser.rows[0], native[0])):
            continue
        rows = []
        for existing, values in zip(parser.rows, native):
            cells = []
            for cell, value in zip(existing, values):
                tag = "th" if cell["is_header"] else "td"
                text = html.escape(value or "").replace("\n", "<br/>")
                cells.append(f"<{tag}>{text}</{tag}>")
            rows.append(f"<tr>{''.join(cells)}</tr>")
        payload["html"] = f"<table>{''.join(rows)}</table>"
        payload["markdown"] = ""
        return True
    return False


def restore_pdf_text_layer(document: dict, source: Path) -> int:
    """Prefer native text only when a PDF text region can be aligned with its OCR block."""
    pages = {page["page_no"]: page for page in document["pages"]}
    replacements = 0
    headings: dict[str, str] = {}
    with pymupdf.open(source) as pdf:
        for page in pdf:
            page_no = page.number + 1
            sx, sy = _scale(page, pages.get(page_no, {}))
            native_lines = [(pymupdf.Rect(line["bbox"]) * page.rotation_matrix,
                             "".join(span["text"] for span in line["spans"]))
                            for group in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
                            for line in group.get("lines", [])]
            if not native_lines:
                continue
            highlight_rects = [
                a.rect * page.rotation_matrix
                for a in page.annots() or ()
                if a.type[1] == "Highlight"
            ]
            image_rects = [
                r * page.rotation_matrix
                for img in page.get_images()
                for r in page.get_image_rects(img[0])
            ]
            taken = set()
            for block in document["blocks"]:
                provenance = block["provenance"]
                if provenance.get("page_no") != page_no or not provenance.get("bbox"):
                    continue
                x0, y0, x1, y1 = provenance["bbox"]
                region = pymupdf.Rect(x0 / sx - 2, y0 / sy - 2, x1 / sx + 2, y1 / sy + 2)
                if block["type"] == "table":
                    if _restore_native_table(page, region, block):
                        provenance["text_source"] = "pdf_text_layer"
                        replacements += 1
                    continue
                if block["type"] == "figure" and highlight_rects:
                    has_highlight = any((region & hr).get_area() > 0 for hr in highlight_rects)
                    has_raster = any((region & ir).get_area() > 0 for ir in image_rects)
                    if has_highlight and not has_raster:
                        selected = [i for i, (rect, _) in enumerate(native_lines) if i not in taken and
                                    rect.get_area() and (region & rect).get_area() / rect.get_area() >= 0.55]
                        if selected:
                            taken.update(selected)
                            block["type"] = "paragraph"
                            block["text"] = "\n".join(native_lines[i][1] for i in selected).strip()
                            block["payload"] = {}
                            provenance["text_source"] = "pdf_text_layer"
                            replacements += 1
                    continue
                if block["type"] not in ("paragraph", "heading", "header", "footer", "caption", "footnote"):
                    continue
                selected = [i for i, (rect, _) in enumerate(native_lines) if i not in taken and
                            rect.get_area() and (region & rect).get_area() / rect.get_area() >= 0.55]
                if not selected:
                    continue
                reading = "\n".join(native_lines[i][1] for i in selected).strip()
                current = block["text"]
                a, b = _comparison_key(current), _comparison_key(reading)
                if not a or not b or (a != b and (min(len(a), len(b)) < 10 or SequenceMatcher(None, a, b).ratio() < .94)):
                    continue
                taken.update(selected)
                if current != reading:
                    block["text"] = reading
                    if block["type"] == "heading":
                        headings[current] = reading
                    provenance["text_source"] = "pdf_text_layer"
                    replacements += 1
    if headings:
        for block in document["blocks"]:
            block["heading_path"] = [headings.get(value, value) for value in block["heading_path"]]
    return replacements


def attach_raster_figures(document: dict, source: Path, output_dir: Path) -> int:
    """Use the original raster if the OCR layout did not expose a visual region."""
    blocks = document["blocks"]
    figure_pages = {b["provenance"]["page_no"] for b in blocks if b["type"] == "figure" and b["payload"].get("image_path")}
    count = 0
    with Image.open(source) as image:
        for page_no, frame in enumerate(ImageSequence.Iterator(image), 1):
            if page_no in figure_pages:
                continue
            rel_path = Path("imgs") / f"raster_page_{page_no:02d}.png"
            path = output_dir / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            ImageOps.exif_transpose(frame).save(path, format="PNG")
            position = next((i for i, b in enumerate(blocks) if (b["provenance"].get("page_no") or page_no) > page_no), len(blocks))
            blocks.insert(position, _make_block(0, "figure", [], "", {
                "image_path": rel_path.as_posix(), "caption": "", "ocr_text": "",
            }, {"page_no": page_no, "page_end": None, "bbox": None, "source_backend": "native_raster",
                "source_label": "raster_page", "source_id": str(page_no)}))
            count += 1
    if count:
        _renumber(blocks)
    return count
