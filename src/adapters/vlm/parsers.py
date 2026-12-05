from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from lxml import etree, html

from src.adapters.vlm.base import (
    LayoutBlock,
    VlmBlock,
    VlmError,
    clip_layout,
    to_points,
)

type LayoutParser = Callable[[str], list[LayoutBlock]]
type PageParser = Callable[
    [str, tuple[float, float], Mapping[str, str]], list[VlmBlock]
]

_BOX_TOKEN = re.compile(r"(?<=<\|box_start\|>)([^<]+)(?=<\|box_end\|>)")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_LOC_TAG = re.compile(r"<loc_(\d+)>")
_NEMOTRON_BLOCK = re.compile(
    r"<x_([0-9.]+)><y_([0-9.]+)>(.*?)<x_([0-9.]+)><y_([0-9.]+)><class_([^>]+)>",
    re.DOTALL,
)
_DOCLANG_GRID = 512.0
_DOCLANG_SKIP = {"doclang", "doctag", "document", "location", "page"}
_DOCLANG_CONTAINERS = {"group", "body"}
_DOCLANG_LISTS = {"list", "ordered_list", "unordered_list"}
_DOCLANG_ATTACHED = {"caption", "footnote"}
_DOCLANG_INLINE = {"formula", "b", "i", "u", "sub", "sup", "code", "span", "a"}
_DOCLANG_TABLE_TAGS = {"table", "otsl"}


def _scale_box(coords: list[float], *, default_scale: float = 1000.0) -> list[float]:
    scale = default_scale if max(coords) > 1.0 else 1.0
    return [value / scale for value in coords]


def _map_label(label: str, label_map: Mapping[str, str]) -> str:
    key = label.strip().lower().replace("-", "_").replace(" ", "_")
    return label_map.get(label, label_map.get(key, key))


def _load_json_records(text: str) -> list[dict[str, Any]]:
    cleaned = _FENCE.sub("", text.strip()).strip()
    data = json.loads(cleaned)
    if isinstance(data, dict) and isinstance(data.get("blocks"), list):
        data = data["blocks"]
    if not isinstance(data, list):
        raise TypeError("expected a JSON list of blocks")
    return data


def parse_json_layout(text: str) -> list[LayoutBlock]:
    try:
        records = _load_json_records(text)
        blocks = []
        for item in records:
            bbox = [float(value) for value in item["bbox"]]
            label = str(item.get("type") or item.get("label")).lower()
            block = clip_layout(
                label,
                _scale_box(bbox),
                int(item.get("angle") or 0),
                bool(item.get("merge_prev")),
            )
            if block:
                blocks.append(block)
        return blocks
    except (TypeError, KeyError, ValueError, AttributeError) as error:
        raise VlmError("VLM returned malformed layout records") from error


def parse_mineru_layout(text: str) -> list[LayoutBlock]:
    if text.lstrip().startswith("["):
        return parse_json_layout(text)

    from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS, MinerUClientHelper

    helper = MinerUClientHelper(
        backend="http-client",
        prompts=DEFAULT_PROMPTS,
        sampling_params={},
        layout_image_size=(1036, 1036),
        min_image_edge=64,
        max_image_edge_ratio=50,
        simple_post_process=False,
        handle_equation_block=False,
        abandon_list=False,
        abandon_paratext=False,
        image_analysis=False,
        debug=False,
    )

    def clamp_box(match: re.Match[str]) -> str:
        raw = match[1].split()
        try:
            coords = [float(value) for value in raw]
        except ValueError:
            return match[1]
        if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
            return match[1]
        normalized = max(map(abs, coords)) <= 2 and any("." in value for value in raw)
        scale = 1000 if normalized else 1
        return " ".join(
            str(round(max(0, min(1000, value * scale)))) for value in coords
        )

    text = re.sub(
        r"(?<=<\|ref_start\|>)(?:interline_equation|isolated_equation|display_formula)(?=<\|ref_end\|>)",
        "equation",
        text,
    )
    blocks = []
    for item in helper.parse_layout_output(_BOX_TOKEN.sub(clamp_box, text)):
        block = clip_layout(
            item.type, item.bbox, item.angle or 0, item.get("merge_prev", False)
        )
        if block:
            blocks.append(block)
    return blocks


def parse_json_page(
    text: str,
    page_size_pt: tuple[float, float],
    label_map: Mapping[str, str],
) -> list[VlmBlock]:
    try:
        records = _load_json_records(text)
    except (ValueError, TypeError) as error:
        raise VlmError("VLM returned malformed JSON page blocks") from error

    blocks: list[VlmBlock] = []
    for item in records:
        try:
            bbox = [float(value) for value in item["bbox"]]
            raw_label = str(item.get("type") or item.get("label") or "text")
        except (KeyError, TypeError, ValueError) as error:
            raise VlmError("VLM JSON block is missing valid label or bbox") from error
        layout = clip_layout(_map_label(raw_label, label_map), _scale_box(bbox))
        if not layout:
            continue
        content = str(item.get("text") if "text" in item else item.get("content", ""))
        confidence = float(item.get("confidence", 0.95))
        blocks.append(
            VlmBlock(
                label=layout.label,
                bbox=to_points(layout.bbox, page_size_pt),
                text=content.strip(),
                confidence=max(0.0, min(1.0, confidence)),
                merge_prev=bool(item.get("merge_prev")),
            )
        )
    return blocks


def _doclang_box(node: etree._Element) -> list[float] | None:
    locs = [
        float(child.get("value"))
        for child in node
        if isinstance(child.tag, str)
        and child.tag.lower() == "location"
        and child.get("value") is not None
    ]
    if len(locs) >= 4:
        return _scale_box(locs[:4], default_scale=_DOCLANG_GRID)
    raw = etree.tostring(node, encoding="unicode")
    legacy = [float(val) for val in _LOC_TAG.findall(raw)]
    if len(legacy) >= 4:
        scale = 500.0 if max(legacy[:4]) <= 500.0 else 1000.0
        return _scale_box(legacy[:4], default_scale=scale)
    return None


def _doclang_text(node: etree._Element, *, is_table: bool) -> str:
    if is_table:
        parts: list[str] = []
        if node.text and node.text.strip():
            parts.append(node.text)
        for child in node:
            if not isinstance(child.tag, str):
                continue
            tag = child.tag.lower()
            if tag == "location" or _LOC_TAG.fullmatch(f"<{tag}>"):
                if child.tail:
                    parts.append(child.tail)
                continue
            parts.append(etree.tostring(child, encoding="unicode"))
        return "".join(parts).strip()

    chunks: list[str] = []
    if node.text:
        chunks.append(node.text)
    for child in node:
        if not isinstance(child.tag, str):
            continue
        tag = child.tag.lower()
        if tag == "location" or tag.startswith("loc_"):
            if child.tail:
                chunks.append(child.tail)
            continue
        if tag == "formula":
            inner = "".join(child.itertext()).strip()
            if inner:
                chunks.append(f"${inner}$")
        else:
            chunks.append(_doclang_text(child, is_table=False))
        if child.tail:
            chunks.append(child.tail)
    return _LOC_TAG.sub("", "".join(chunks)).strip()


# Each <ldiv> opens a list item whose location and content follow it as siblings.
def _doclang_list_items(node: etree._Element) -> list[etree._Element]:
    items: list[etree._Element] = []
    current: etree._Element | None = None
    for child in list(node):
        if not isinstance(child.tag, str):
            continue
        tag = child.tag.lower()
        if tag == "ldiv":
            current = etree.Element("list_item")
            marker = "".join(child.itertext()).strip()
            current.text = f"{marker} " if marker else ""
            if child.tail:
                current.text += child.tail
            items.append(current)
        elif tag in _DOCLANG_LISTS:
            items.append(child)
            current = None
        elif current is not None:
            current.append(child)
    return items


def parse_doclang_page(
    text: str,
    page_size_pt: tuple[float, float],
    label_map: Mapping[str, str],
) -> list[VlmBlock]:
    stripped = text.strip()
    if not stripped:
        return []
    xml_source = f"<root>{stripped}</root>"
    parser = etree.XMLParser(recover=True, huge_tree=True)
    try:
        root = etree.fromstring(xml_source.encode("utf-8"), parser=parser)
    except etree.Error:
        root = html.fragment_fromstring(stripped, create_parent=True)

    blocks: list[VlmBlock] = []

    def emit(node: etree._Element, tag: str, coords: list[float]) -> None:
        mapped = _map_label(tag, label_map)
        layout = clip_layout(mapped, coords)
        if not layout:
            return
        is_table = tag in _DOCLANG_TABLE_TAGS or mapped == "table"
        blocks.append(
            VlmBlock(
                label=layout.label,
                bbox=to_points(layout.bbox, page_size_pt),
                text=_doclang_text(node, is_table=is_table),
                confidence=0.95,
            )
        )

    def walk(parent: etree._Element) -> None:
        for child in parent:
            if not isinstance(child.tag, str):
                continue
            tag = child.tag.lower()
            if tag in _DOCLANG_SKIP or tag.startswith("loc_"):
                walk(child)
                continue
            if tag in _DOCLANG_LISTS:
                walk_list(child)
                continue
            if tag in _DOCLANG_CONTAINERS:
                walk(child)
                continue
            walk_one(child)

    def walk_list(node: etree._Element) -> None:
        for item in _doclang_list_items(node):
            if item.tag == "list_item":
                emit(item, "list_item", _doclang_box(item) or [0.0, 0.0, 1.0, 1.0])
            else:
                walk_list(item)

    def walk_one(child: etree._Element) -> None:
        tag = child.tag.lower()
        coords = _doclang_box(child)
        if coords is None:
            has_block_children = any(
                isinstance(grandchild.tag, str)
                and grandchild.tag.lower() not in _DOCLANG_INLINE
                and grandchild.tag.lower() != "location"
                for grandchild in child
            )
            if (
                has_block_children
                and not (child.text and child.text.strip())
                and tag not in _DOCLANG_TABLE_TAGS
            ):
                walk(child)
                return
            coords = [0.0, 0.0, 1.0, 1.0]
        # Captions nest inside the element they describe; emit them on the side they sit on.
        attached = [
            (node, box)
            for node in child
            if isinstance(node.tag, str)
            and node.tag.lower() in _DOCLANG_ATTACHED
            and (box := _doclang_box(node)) is not None
        ]
        for node, _ in attached:
            if node.tail:
                previous = node.getprevious()
                if previous is not None:
                    previous.tail = (previous.tail or "") + node.tail
                else:
                    child.text = (child.text or "") + node.tail
            child.remove(node)
        middle = (coords[1] + coords[3]) / 2
        for node, box in attached:
            if box[1] < middle:
                emit(node, node.tag.lower(), box)
        emit(child, tag, coords)
        for node, box in attached:
            if box[1] >= middle:
                emit(node, node.tag.lower(), box)

    walk(root)
    return blocks


def parse_nemotron_page(
    text: str,
    page_size_pt: tuple[float, float],
    label_map: Mapping[str, str],
) -> list[VlmBlock]:
    blocks: list[VlmBlock] = []
    for match in _NEMOTRON_BLOCK.finditer(text):
        x0, y0, body, x1, y1, raw_label = match.groups()
        coords = _scale_box([float(x0), float(y0), float(x1), float(y1)])
        layout = clip_layout(_map_label(raw_label, label_map), coords)
        if not layout:
            continue
        blocks.append(
            VlmBlock(
                label=layout.label,
                bbox=to_points(layout.bbox, page_size_pt),
                text=body.strip(),
                confidence=0.95,
            )
        )
    return blocks


_LAYOUT_PARSERS: dict[str, LayoutParser] = {
    "mineru": parse_mineru_layout,
    "json": parse_json_layout,
}
_PAGE_PARSERS: dict[str, PageParser] = {
    "doclang": parse_doclang_page,
    "json": parse_json_page,
    "nemotron": parse_nemotron_page,
}


def register_layout_parser(name: str, parser: LayoutParser) -> None:
    _LAYOUT_PARSERS[name] = parser


def register_page_parser(name: str, parser: PageParser) -> None:
    _PAGE_PARSERS[name] = parser


def parse_layout(name: str, text: str) -> list[LayoutBlock]:
    if name not in _LAYOUT_PARSERS:
        raise ValueError(f"Unknown VLM layout parser: {name}")
    return _LAYOUT_PARSERS[name](text)


def parse_page_output(
    name: str,
    text: str,
    page_size_pt: tuple[float, float],
    label_map: Mapping[str, str],
) -> list[VlmBlock]:
    if name not in _PAGE_PARSERS:
        raise ValueError(f"Unknown VLM page parser: {name}")
    return _PAGE_PARSERS[name](text, page_size_pt, label_map)
