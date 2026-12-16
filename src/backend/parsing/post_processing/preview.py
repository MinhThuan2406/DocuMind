from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from html import unescape
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageChops, ImageStat

from backend.parsing.post_processing.annotate.notes.schema import compact_text


def pdf_pages(pdf: pymupdf.Document) -> list[dict[str, Any]]:
    return [
        {
            "page_no": page.number + 1,
            "width": page.rect.width,
            "height": page.rect.height,
            "unit": "pt",
        }
        for page in pdf
    ]


def _key(value: str) -> str:
    return compact_text(value).replace("*", "")


def _text_keys(block: dict[str, Any]) -> list[str]:
    payload = block["payload"]
    if block["type"] == "table":
        return [_key(unescape(re.sub(r"<[^>]+>", " ", payload.get("html") or "")))]
    if block["type"] == "list":
        return [_key(item["text"]) for item in payload["items"]]
    return [_key(block["text"])]


def _image_match(
    pdf: pymupdf.Document, path: Path, images: list[tuple[int, dict]]
) -> tuple[int, list] | None:
    if not path.is_file():
        return None
    try:
        original = pymupdf.Pixmap(str(path))
        digest = original.digest
        hits = [(page, info) for page, info in images if info["digest"] == digest]
        if not hits:
            # Word can recompress images during PDF export.
            hits = [
                (page, info)
                for page, info in images
                if (info["width"], info["height"]) == (original.width, original.height)
            ]
            if len(hits) != 1 or not hits[0][1]["xref"]:
                return None
            copy = pymupdf.Pixmap(pdf, hits[0][1]["xref"])
            with Image.open(path) as source:
                diff = ImageChops.difference(
                    source.convert("RGB"), copy.pil_image().convert("RGB")
                )
                if max(ImageStat.Stat(diff).mean) > 5:
                    return None
        if len(hits) == 1:
            page, info = hits[0]
            return page, list(info["bbox"])
    except (ValueError, RuntimeError, OSError):
        return None
    return None


def _align_word_blocks(pdf: pymupdf.Document, folder: Path, blocks: list[dict]) -> None:
    parts = []
    locations = []
    images = []
    lines = defaultdict(list)
    for page in pdf:
        number = page.number + 1
        line_words = defaultdict(list)
        for x0, y0, x1, y1, word, group, line, _ in page.get_text("words"):
            token = _key(word)
            parts.append(token)
            box = (x0, y0, x1, y1)
            locations.extend([(number, box)] * len(token))
            line_words[group, line].append((token, box))
        for row in line_words.values():
            label = "".join(token for token, _ in row)
            rect = pymupdf.Rect()
            for _, box in row:
                rect |= pymupdf.Rect(box)
            lines[label].append((number, list(rect)))
        images.extend((number, info) for info in page.get_image_info(xrefs=True))

    text = "".join(parts)
    headings = Counter(_key(b["text"]) for b in blocks if b["type"] == "heading")
    for block in blocks:
        prov = block["provenance"]
        if prov.get("page_no") or block["type"] == "comment":
            continue
        if block["type"] == "figure":
            match = _image_match(
                pdf, folder / (block["payload"].get("image_path") or ""), images
            )
            if match:
                prov.update(page_no=match[0], bbox=match[1])
            continue

        keys = _text_keys(block)
        if (
            block["type"] == "heading"
            and keys[0]
            and headings[keys[0]]
            and len(lines[keys[0]]) == headings[keys[0]]
        ):
            number, box = lines[keys[0]].pop(0)
            headings[keys[0]] -= 1
            prov.update(page_no=number, bbox=box)
            continue

        boxes = defaultdict(pymupdf.Rect)
        for key in keys:
            start = text.find(key)
            if len(key) < 3 or start < 0 or text.find(key, start + 1) >= 0:
                continue
            for number, box in locations[start : start + len(key)]:
                boxes[number] |= pymupdf.Rect(box)
        if boxes:
            first = min(boxes)
            prov.update(page_no=first, bbox=list(boxes[first]))
            if len(boxes) > 1:
                prov["page_end"] = max(boxes)
                prov["extra_bboxes"] = [
                    {"page_no": n, "bbox": list(box)}
                    for n, box in boxes.items()
                    if n != first
                ]


def align_word_preview(path: Path, preview: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    with pymupdf.open(preview) as pdf:
        doc["pages"] = pdf_pages(pdf)
        doc["document"]["num_pages"] = len(pdf)
        _align_word_blocks(pdf, path.parent, doc["blocks"])

    blocks = {b["id"]: b for b in doc["blocks"]}
    for block in blocks.values():
        if block["type"] != "comment":
            continue
        target = blocks.get(block["payload"].get("target_block_id"))
        if target and not block["provenance"].get("page_no"):
            block["provenance"]["page_no"] = target["provenance"].get("page_no")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
