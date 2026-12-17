from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from backend.parsing.parser.unify.utils import SCHEMA_VERSION

from .schema import Finding, Location, summarize
from .table import check_table

_MARKER = re.compile(r"⟦(?:CM:[^⟧]*|/?DEL)⟧")
_TYPES = {
    "heading",
    "paragraph",
    "list",
    "table",
    "formula",
    "code",
    "figure",
    "caption",
    "footnote",
    "header",
    "footer",
    "comment",
    "note",
}


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _pages(doc: dict, loc: Location, preview_count: int | None) -> tuple[dict, int | None]:
    meta = doc.get("document")
    if not isinstance(meta, dict):
        loc.add("invalid_document", "document", "Expected document metadata.")
        meta = {}
    for key in ("doc_id", "source_file", "source_format", "parser_backend"):
        if not _string(meta.get(key)):
            loc.add("missing_metadata", f"document.{key}", "Expected a non-empty string.")
    count = meta.get("num_pages")
    if count is not None and not _positive(count):
        loc.add("invalid_page_count", "document.num_pages", "Expected a positive page count.")
        count = None
    pages = doc.get("pages")
    if not isinstance(pages, list):
        loc.add("invalid_pages", "pages", "Expected a list of pages.")
        pages = []
    sizes = {}
    for i, page in enumerate(pages):
        field = f"pages[{i}]"
        if not isinstance(page, dict) or not _positive(page.get("page_no")):
            loc.add("invalid_page", field, "Expected a positive page number.")
            continue
        number = page["page_no"]
        if number in sizes:
            loc.add("duplicate_page", field, f"Page {number} occurs more than once.")
        size = page.get("width"), page.get("height")
        if not all(_number(x) and x > 0 for x in size):
            loc.add("invalid_page_size", field, f"Page {number} needs positive dimensions.")
            sizes[number] = None
        else:
            sizes[number] = size
    limit = preview_count or count or len(sizes) or None
    if preview_count and count != preview_count:
        loc.add("page_count_mismatch", "document.num_pages", f"Preview contains {preview_count} pages.")
    if not limit and meta.get("source_format") in ("pdf", "pptx"):
        loc.add("missing_page_metadata", "pages", "No page dimensions are available.", "warning")
    if limit and (len(sizes) != limit or any(n > limit for n in sizes)):
        loc.add("page_metadata_mismatch", "pages", f"Expected metadata for pages 1 through {limit}.")
    return sizes, limit


def _region(region: dict, loc: Location, sizes: dict, limit: int | None, required: bool) -> None:
    page = region.get("page_no")
    box = region.get("bbox")
    if not _positive(page) or (limit and page > limit) or (sizes and page not in sizes):
        loc.add("invalid_page_ref", "page_no", "Block does not reference an existing page.")
        return
    if box is None:
        if required:
            loc.add("missing_bbox", "bbox", "No region was located on the page.", "warning")
        return
    if not isinstance(box, list) or len(box) != 4 or not all(_number(x) for x in box):
        loc.add("invalid_bbox", "bbox", "Expected four finite coordinates.")
        return
    x, y, right, bottom = box
    if x >= right or y >= bottom:
        loc.add("invalid_bbox", "bbox", "Region has zero or negative area.")
    elif x < 0 or y < 0 or (sizes.get(page) and (right > sizes[page][0] or bottom > sizes[page][1])):
        loc.add("bbox_out_of_bounds", "bbox", "Region exceeds the page bounds.")


def _geometry(block: dict, loc: Location, sizes: dict, limit: int | None) -> None:
    prov = block.get("provenance")
    if not isinstance(prov, dict):
        loc.add("invalid_provenance", "provenance", "Expected source information.")
        return
    page, end = prov.get("page_no"), prov.get("page_end")
    region = Location(loc.findings, loc.path + ".provenance", loc.block_id, loc.page_no)
    required = block.get("type") != "note" and prov.get("source_label") not in ("sheet", "pptx_slide_comment")
    if limit is not None or page is not None or prov.get("bbox") is not None:
        _region(prov, region, sizes, limit, required)
    if end is not None and not (
        _positive(page)
        and _positive(end)
        and page < end
        and limit
        and end <= limit
        and (not sizes or end in sizes)
    ):
        region.add("invalid_page_end", "page_end", "Invalid last page for multi-page block.")
    extra = prov.get("extra_bboxes", [])
    if not isinstance(extra, list):
        region.add("invalid_regions", "extra_bboxes", "Expected a list of regions.")
        return
    for i, item in enumerate(extra):
        field = f"extra_bboxes[{i}]"
        if not isinstance(item, dict):
            region.add("invalid_region", field, "Expected a page and a bounding box.")
            continue
        n = item.get("page_no")
        sub = Location(loc.findings, f"{region.path}.{field}", loc.block_id, n if _positive(n) else None)
        _region(item, sub, sizes, limit, True)
        if _positive(n) and _positive(page) and (n < page or (_positive(end) and n > end)):
            sub.add("region_outside_span", "page_no", "Region lies outside the block page range.")


def _links(block: dict, payload: dict, loc: Location, index: dict) -> None:
    target = payload.get("target_block_id")
    if block.get("type") == "comment":
        prov = block.get("provenance") or {}
        if isinstance(prov, dict):
            if not target and prov.get("source_label") != "pptx_slide_comment":
                loc.add(
                    "unlinked_comment", "payload.target_block_id", "No target block was found.", "warning"
                )
            if prov.get("bbox_source") == "table" and payload.get("cell_ref"):
                loc.add(
                    "table_level_anchor",
                    "provenance.bbox",
                    "The region covers the entire table. Use cell_ref for the exact cell.",
                    "warning",
                )
    for key in ("target_block_id", "parent_comment_id", "caption_block_id", "ref_block_id"):
        value = payload.get(key)
        if value is None:
            continue
        linked = index.get(value) if _string(value) else None
        if (
            linked is None
            or linked is block
            or (key == "parent_comment_id" and linked.get("type") != "comment")
        ):
            loc.add("invalid_block_ref", f"payload.{key}", "Expected a different existing target block.")
        elif key == "target_block_id" and block.get("type") == "comment":
            sheet = payload.get("sheet_name")
            path = linked.get("heading_path")
            if _string(sheet) and isinstance(path, list) and path and path[0] != sheet:
                loc.add("comment_sheet_mismatch", f"payload.{key}", "Comment and target belong to different sheets.")
            reverse = linked.get("payload")
            backrefs = reverse.get("comment_ids") if isinstance(reverse, dict) else None
            if not isinstance(backrefs, list) or loc.block_id not in backrefs:
                loc.add(
                    "missing_comment_backref",
                    f"payload.{key}",
                    "Target does not reference this comment.",
                    "warning",
                )
    ids = payload.get("comment_ids", [])
    if not isinstance(ids, list):
        loc.add("invalid_comment_ids", "payload.comment_ids", "Expected a list of comment IDs.")
        return
    for i, value in enumerate(ids):
        comment = index.get(value) if _string(value) else None
        if (
            not comment
            or comment.get("type") != "comment"
            or not isinstance(comment.get("payload"), dict)
            or comment["payload"].get("target_block_id") != loc.block_id
        ):
            loc.add(
                "invalid_comment_ref",
                f"payload.comment_ids[{i}]",
                "Comment does not link back to this block.",
            )


def _marker_field(value: Any, path: str = "") -> str | None:
    if isinstance(value, str):
        return path if _MARKER.search(value) else None
    if isinstance(value, dict):
        children = ((v, f"{path}.{k}" if path else k) for k, v in value.items())
    elif isinstance(value, list):
        children = ((v, f"{path}[{i}]") for i, v in enumerate(value))
    else:
        return None
    for child, field in children:
        match = _marker_field(child, field)
        if match:
            return match
    return None


def _content(block: dict, payload: dict, loc: Location, root: Path) -> None:
    marker = _marker_field(block)
    if marker:
        loc.add("internal_marker", marker, "An internal annotation marker remains in the block.")
    image = payload.get("image_path")
    if block.get("type") == "figure" or image:
        found = False
        if _string(image):
            try:
                path = (root / image).resolve()
                found = path.is_relative_to(root) and path.is_file()
            except (OSError, ValueError, RuntimeError):
                found = False
        if not found:
            loc.add(
                "missing_image", "payload.image_path", "Image is missing from the document folder.", "warning"
            )
    markup = payload.get("html")
    if block.get("type") == "table":
        if _string(markup):
            check_table(markup, loc, "payload.html")
        elif not _string(payload.get("markdown")):
            loc.add("empty_table", "payload", "Table has no HTML or Markdown.", "warning")
    enrichment = block.get("enrichment")
    if isinstance(enrichment, dict) and isinstance(enrichment.get("tables"), list):
        for i, table in enumerate(enrichment["tables"]):
            if _string(table):
                check_table(table, loc, f"enrichment.tables[{i}]")


def validate_document(doc: dict, asset_root: Path, *, preview_count: int | None = None) -> dict:
    findings: list[Finding] = []
    document = Location(findings)
    if not isinstance(doc, dict):
        document.add("invalid_document", "$", "Expected a JSON object.")
        return {**summarize(findings), "warnings": findings}
    if doc.get("schema_version") != SCHEMA_VERSION:
        document.add("invalid_schema_version", "schema_version", f"Expected schema version {SCHEMA_VERSION}.")
    sizes, limit = _pages(doc, document, preview_count)
    blocks = doc.get("blocks")
    if not isinstance(blocks, list):
        document.add("invalid_blocks", "blocks", "Expected a list of blocks.")
        blocks = []
    elif not blocks:
        document.add("empty_document", "blocks", "No blocks were recovered.", "warning")
    index = {}
    for i, block in enumerate(blocks):
        if not isinstance(block, dict):
            document.add("invalid_block", f"blocks[{i}]", "Expected an object.")
            continue
        bid = block.get("id")
        if not _string(bid):
            document.add("missing_block_id", f"blocks[{i}].id", "Expected a non-empty ID.")
        elif bid in index:
            Location(findings, f"blocks[{i}]", bid).add(
                "duplicate_block_id", "id", "Block ID already exists."
            )
        else:
            index[bid] = block

    headings = []
    root = asset_root.resolve()
    for i, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        bid = block.get("id")
        prov = block.get("provenance")
        if isinstance(prov, dict) and prov.get("section_start"):
            headings.clear()
        page = prov.get("page_no") if isinstance(prov, dict) else None
        loc = Location(
            findings, f"blocks[{i}]", bid if _string(bid) else None, page if _positive(page) else None
        )
        if not _positive(block.get("order")) or block["order"] != i + 1:
            loc.add("invalid_reading_order", "order", f"Expected reading order {i + 1}.")
        kind = block.get("type")
        if not _string(kind) or kind not in _TYPES:
            loc.add("invalid_block_type", "type", "Unknown block type.")
        payload = block.get("payload")
        if not isinstance(payload, dict):
            loc.add("invalid_payload", "payload", "Expected a payload object.")
            payload = {}
        if not isinstance(block.get("text"), str):
            loc.add("invalid_text", "text", "Expected a string.")
        if kind == "heading":
            level = payload.get("level")
            if not _positive(level) or level > 6 or not _string(block.get("text")):
                loc.add("invalid_heading", "payload.level", "Heading needs a title and level 1 to 6.")
            else:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                if level > (headings[-1][0] if headings else 0) + 1:
                    loc.add("heading_level_jump", "payload.level", "Heading skips a level.", "warning")
                headings.append((level, block["text"].strip()))
        if kind not in ("comment", "note", "header", "footer") and block.get("heading_path") != [
            title for _, title in headings
        ]:
            loc.add(
                "heading_path_mismatch",
                "heading_path",
                "Section path differs from the active headings.",
                "warning",
            )
        _geometry(block, loc, sizes, limit)
        _links(block, payload, loc, index)
        _content(block, payload, loc, root)
    return {**summarize(findings), "warnings": findings}
