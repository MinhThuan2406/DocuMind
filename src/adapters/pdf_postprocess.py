from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import median

from pdf._pdf_io import bbox_inter_area
from src.adapters.vlm_content import (
    is_continued_caption,
    join_text,
    normalize_list,
    resolve_ditto,
)
from src.models import Element, Table

_CALLOUT = re.compile(
    r"^[\s\-–—▲△⚠・【\[]*(危険|警告|注意|要点|注記|参考)(?=$|[\s:：\-–—】\]]|[ぁ-龯])"
)
_CALLOUT_HEADING = re.compile(
    r"^[\s\-–—▲△⚠!！・【\[]*(危険|警告|注意|要点|注記|参考)[\s\-–—:：!！】\]]*$"
)
_LIST = re.compile(r"^(?:[•●・▪◦‣]\s*|[-+*]\s+|\d+[.)]\s*(?=[^\d\s]))")
_HEADING = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+|^第\d+[章節]|^\(\d+\)")
_SECTION_ID = re.compile(r"\b[A-Z]{2,}\d{4,}\b")
_TERMINAL = (".", "。", "!", "?", "！", "？", ":", "：")
_MEDIA = {"figure", "chart", "table"}
_TEXT_FURNITURE = {"text", "page_header", "page_footer"}


def classify_text(elements: list[Element]) -> None:
    fonts = [
        element.metadata["font_size"]
        for element in elements
        if element.type == "text" and "font_size" in element.metadata
    ]
    body_font = median(fonts) if fonts else 0.0
    for element in elements:
        text = element.text
        if element.type in ("section_header", "title") and (
            callout := _CALLOUT_HEADING.fullmatch(text)
        ):
            element.type = "callout"
            element.metadata["callout_kind"] = callout[1]
            element.metadata.pop("heading_level", None)
            element.text = callout[1]
        elif element.type in ("text", "callout") and (callout := _CALLOUT.match(text)):
            element.type = "callout"
            element.metadata["callout_kind"] = callout[1]
            element.text = callout[1] + text[callout.end() :]
        elif element.type == "list_item" or (
            element.type == "text" and _LIST.match(text)
        ):
            element.type = "list_item"
            element.text = normalize_list(text)
        elif element.type in ("section_header", "title"):
            numbered = _HEADING.match(text)
            if element.type == "title":
                level = 0
            elif numbered:
                level = (numbered[1] or "").count(".") + 1
            else:
                font = element.metadata.get("font_size", 0)
                level = 1 if font > 1.35 * body_font or not font else 2
            element.metadata["heading_level"] = min(level, 6)
            element.text = re.sub(r"^<([^<>]+)>$", r"＜\1＞", text)


def tag_furniture(elements: list[Element], pages: dict[int, dict]) -> None:
    texts: dict[tuple[str, str], set[int]] = defaultdict(set)
    candidates = []
    for element in elements:
        page = pages[element.page]
        if element.type in {"title", "section_header", "page_header"} and re.fullmatch(
            r"(?:目次|もくじ|メモ)", element.text
        ):
            page["is_non_technical_page"] = True
        if element.type in {"title", "section_header"}:
            continue
        if element.type not in _TEXT_FURNITURE or not element.text:
            continue
        height = page["height_pt"]
        if element.bbox[3] <= 0.10 * height:
            side = "page_header"
        elif element.bbox[1] >= 0.90 * height:
            side = "page_footer"
        else:
            continue
        key = side, re.sub(r"\d+", "#", " ".join(element.text.casefold().split()))
        texts[key].add(element.page)
        candidates.append((element, key))

    for element, key in candidates:
        count = len(texts[key])
        explicit = element.type in ("page_header", "page_footer")
        if explicit or count >= 3 or (len(pages) >= 4 and count * 2 >= len(pages)):
            side, _ = key
            element.type = side
            element.metadata["is_running_furniture"] = True
    for element in elements:
        if not element.metadata.get("is_running_furniture"):
            continue
        page = pages[element.page]
        if number := re.fullmatch(r"(?:[-–]\s*)?(\d+)(?:\s*[-–])?", element.text):
            page.setdefault("printed_page", int(number[1]))
        for section in _SECTION_ID.findall(element.text):
            ids = page.setdefault("section_ids", [])
            if section not in ids:
                ids.append(section)
    for element in elements:
        if element.type in ("title", "section_header"):
            page = pages[element.page]
            if page.get("section_ids"):
                element.metadata["section_ids"] = page["section_ids"].copy()


def merge_paragraphs(elements: list[Element], protected: set[int]) -> list[Element]:
    merged: list[Element] = []
    previous = None
    for element in elements:
        if element.metadata.get("is_running_furniture"):
            merged.append(element)
            continue
        if (
            previous is not None
            and previous.type == element.type == "text"
            and id(previous) not in protected
            and id(element) not in protected
            and previous.text
            and element.text
            and previous.metadata["source"] == element.metadata["source"]
            and not previous.text.endswith(_TERMINAL)
            and not _HEADING.match(element.text)
            and element.page
            - previous.metadata.get("continued_on_pages", [previous.page])[-1]
            <= 1
            and (
                element.metadata.get("merge_prev")
                or previous.page != element.page
                or (
                    element.bbox[1] < previous.bbox[1]
                    and element.bbox[0] > previous.bbox[0]
                )
            )
        ):
            previous.text = join_text(previous.text, element.text)
            previous.confidence = min(previous.confidence, element.confidence)
            if element.page == previous.page:
                left, top, right, bottom = zip(previous.bbox, element.bbox, strict=True)
                previous.bbox = [min(left), min(top), max(right), max(bottom)]
                previous.source_ref.bbox = previous.bbox
            else:
                pages = previous.metadata.setdefault("continued_on_pages", [])
                if element.page not in pages:
                    pages.append(element.page)
                refs = previous.metadata.setdefault("continuation_sources", [])
                refs.append(element.source_ref.model_dump(exclude_none=True))
            continue
        merged.append(element)
        previous = element
    return merged


def order_elements(elements: list[Element]) -> list[dict]:
    outline = []
    parents = []
    orders: Counter[int] = Counter()
    for index, element in enumerate(elements, start=1):
        element.id = f"elem_{index:04d}"
        element.reading_order = orders[element.page]
        orders[element.page] += 1
        if (level := element.metadata.get("heading_level")) is not None:
            while parents and parents[-1]["level"] >= level:
                parents.pop()
            item = {
                "id": element.id,
                "title": element.text,
                "page": element.page,
                "level": level,
                "parent_id": parents[-1]["id"] if parents else None,
            }
            outline.append(item)
            parents.append(item)
        elif parents and not element.metadata.get("is_running_furniture"):
            element.metadata["section_parent_id"] = parents[-1]["id"]
    return outline


def _row_signature(table: Table, row: int) -> list[str]:
    values = [""] * table.num_cols
    for cell in table.cells:
        if cell.row <= row < cell.row + cell.rowspan:
            values[cell.col : cell.col + cell.colspan] = [
                cell.text.casefold()
            ] * cell.colspan
    return values


def _repeated_headers(previous: Table, current: Table) -> list[int]:
    if previous.num_cols != current.num_cols:
        return []
    repeated = []
    for row in range(min(previous.num_rows, current.num_rows)):
        if not any(cell.row == row and cell.is_header for cell in previous.cells):
            break
        first, second = _row_signature(previous, row), _row_signature(current, row)
        pairs = [(a, b) for a, b in zip(first, second, strict=True) if a or b]
        if not pairs or sum(a == b for a, b in pairs) / len(pairs) < 0.8:
            break
        repeated.append(row)
    return repeated


def _matching_columns(previous: Table, current: Table) -> bool:
    left, _, right, _ = previous.bbox
    next_left, _, next_right, _ = current.bbox
    width = right - left
    if width <= 0 or max(abs(left - next_left), abs(right - next_right)) > 0.05 * width:
        return False

    def edges(table: Table) -> dict[int, list[float]]:
        columns: dict[int, list[float]] = defaultdict(list)
        for cell in table.cells:
            if cell.bbox:
                columns[cell.col].append(cell.bbox[0])
                columns[cell.col + cell.colspan].append(cell.bbox[2])
        return columns

    a, b = edges(previous), edges(current)
    shared = a.keys() & b.keys()
    if not shared:
        return previous.num_cols == current.num_cols
    return all(abs(median(a[col]) - median(b[col])) <= 0.05 * width for col in shared)


def link_tables(elements: list[Element], tables: dict[str, Table]) -> None:
    body: dict[int, list[Element]] = defaultdict(list)
    for element in elements:
        if element.metadata.get("is_running_furniture"):
            continue
        if element.type == "caption" and is_continued_caption(element.text):
            continue
        body[element.page].append(element)
    for page, items in body.items():
        following = body.get(page + 1)
        if not following or not items[-1].table_id or not following[0].table_id:
            continue
        previous, current = tables[items[-1].table_id], tables[following[0].table_id]
        difference = abs(previous.num_cols - current.num_cols)
        full_span = any(
            cell.colspan == table.num_cols
            for table in (previous, current)
            for cell in table.cells
        )
        if difference and not (difference == 1 and full_span):
            continue
        repeated = _repeated_headers(previous, current)
        if _matching_columns(previous, current) or repeated:
            group = previous.metadata.setdefault("table_group_id", previous.id)
            current.metadata.update(continuation_of=previous.id, table_group_id=group)
            if repeated:
                current.metadata["repeated_header_rows"] = repeated
    for table in tables.values():
        resolve_ditto(table)


def link_media(elements: list[Element], tables: dict[str, Table]) -> None:
    media: dict[int, list[Element]] = defaultdict(list)
    for element in elements:
        if element.type in _MEDIA:
            media[element.page].append(element)
    captions = []
    for element in elements:
        if element.type != "caption":
            continue
        x0, y0, x1, y1 = element.bbox
        for anchor in media[element.page]:
            ax0, ay0, ax1, ay1 = anchor.bbox
            gap = max(y0 - ay1, ay0 - y1, 0.0)
            if gap <= 36 and min(x1, ax1) > max(x0, ax0):
                captions.append(
                    (
                        gap,
                        abs((y0 + y1) - (ay0 + ay1)),
                        element.id,
                        anchor.id,
                        element,
                        anchor,
                    )
                )
    for _, _, _, _, caption, anchor in sorted(captions, key=lambda item: item[:4]):
        if "caption_of" in caption.metadata or "caption_id" in anchor.metadata:
            continue
        caption.metadata["caption_of"] = anchor.id
        anchor.metadata.update(caption_id=caption.id, caption_text=caption.text)
        if anchor.table_id:
            tables[anchor.table_id].metadata.update(
                caption_id=caption.id, caption_text=caption.text
            )


def nearby_labels(figure: Element, candidates: list[Element]) -> list[str]:
    x0, y0, x1, y1 = figure.bbox
    expanded = (x0 - 12, y0 - 12, x1 + 12, y1 + 12)
    return list(
        dict.fromkeys(
            element.text
            for element in candidates
            if element.page == figure.page
            and element.type == "text"
            and not element.metadata.get("is_running_furniture")
            and 0 < len(element.text) <= 30
            and bbox_inter_area(element.bbox, expanded) > 0
        )
    )
