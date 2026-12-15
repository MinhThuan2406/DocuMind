from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import median

from pdf._pdf_io import bbox_area, bbox_inter_area, bbox_iou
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
_NUMBERING = (
    (re.compile(r"^第\s*[0-9一二三四五六七八九十百千]+\s*([章節条款編部項])"), None),
    (re.compile(r"^(\d+(?:\.\d+)*)(?:[.)]\s*|\s+)(?=\S)"), "decimal"),
    (re.compile(r"^\(\d+\)"), "paren"),
    (re.compile(r"^[IVX]+[.)]\s"), "roman"),
    (re.compile(r"^[A-Z][.)]\s"), "letter"),
)
_CIRCLED = re.compile(r"^[①-⑳㉑-㉟]")
_TERMINAL = (".", "。", "!", "?", "！", "？", ":", "：")
_MEDIA = {"figure", "chart", "table"}
_TEXT_FURNITURE = {"text", "page_header", "page_footer"}
FORMULA_LAYOUTS = {"formula", "equation", "interline_equation", "equation_block"}
_TAG_WRAPPERS = (("(", ")"), ("（", "）"), ("[", "]"), ("［", "］"))


def _numbering(text: str) -> tuple[str, int] | None:
    if _CIRCLED.match(text):
        return "circled", 1
    text = unicodedata.normalize("NFKC", text).strip()
    for pattern, scheme in _NUMBERING:
        if match := pattern.match(text):
            if scheme == "decimal":
                return scheme, match[1].count(".") + 1
            return scheme or match[1], 1
    return None


def _line_height(element: Element) -> float:
    if not element.bbox:
        return 0.0
    x0, y0, x1, y1 = element.bbox
    return min(x1 - x0, y1 - y0) / (element.text.count("\n") + 1)


def _size_ranks(sizes: list[float], limit: int = 4) -> dict[float, int]:
    ranks: dict[float, int] = {}
    anchor, rank = None, 0
    for size in sorted(set(sizes), reverse=True):
        if anchor is None:
            anchor = size
        elif size < 0.9 * anchor and rank < limit - 1:
            anchor, rank = size, rank + 1
        ranks[size] = rank
    return ranks


# Numbering schemes nest by typical line height, then first appearance; unnumbered headings follow height clusters.
def assign_heading_levels(headings: list[Element]) -> None:
    schemes = [_numbering(element.text) for element in headings]
    sizes = [_line_height(element) for element in headings]
    ranks = _size_ranks(sizes)
    depths: dict[str, int] = {}
    heights: dict[str, list[int]] = defaultdict(list)
    for scheme, size in zip(schemes, sizes, strict=True):
        if scheme:
            depths[scheme[0]] = max(depths.get(scheme[0], 0), scheme[1])
            heights[scheme[0]].append(ranks[size])
    order = sorted(depths, key=lambda name: median(heights[name]))
    offsets, total = {}, 0
    for name in order:
        offsets[name], total = total, total + depths[name]
    numbered: dict[int, list[int]] = defaultdict(list)
    for element, scheme, size in zip(headings, schemes, sizes, strict=True):
        if scheme and element.type != "title":
            numbered[ranks[size]].append(offsets[scheme[0]] + scheme[1])
    for element, scheme, size in zip(headings, schemes, sizes, strict=True):
        if element.type == "title":
            level = 0
        elif scheme:
            level = offsets[scheme[0]] + scheme[1]
        elif numbered[rank := ranks[size]]:
            level = min(numbered[rank])
        else:
            level = 1 + sum(
                depths[name] for name in order if median(heights[name]) < rank
            )
        element.metadata["heading_level"] = min(level, 6)


def classify_text(elements: list[Element]) -> None:
    headings = []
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
            element.text = re.sub(r"^<([^<>]+)>$", r"＜\1＞", text)
            headings.append(element)
    assign_heading_levels(headings)


def _title_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if c.isalnum())


def recover_margin_text(elements: list[Element], pages: dict[int, dict]) -> None:
    margins = [
        e
        for e in elements
        if e.type in {"page_header", "page_footer"} and e.bbox and e.text
    ]
    if not margins:
        return
    header_count = Counter(e.page for e in margins if e.type == "page_header")
    titled_or_tabular = {
        e.page for e in elements if e.type in {"title", "section_header", "table"}
    }
    keys = Counter(re.sub(r"\d+", "#", _title_key(e.text)) for e in margins)
    body = defaultdict(list)
    for e in elements:
        if e.type not in {"page_header", "page_footer"} and e.text:
            body[e.page].append(_title_key(e.text))
    for e in margins:
        key = _title_key(e.text)
        if not 4 <= len(key) <= 160 or keys[re.sub(r"\d+", "#", key)] != 1:
            continue
        if re.search(r"https?://|www\.|@|\|", e.text, re.IGNORECASE) or any(
            key in s for s in body[e.page]
        ):
            continue
        page = pages[e.page]
        w, h = page["width_pt"], page["height_pt"]
        x, y, right, bottom = e.bbox
        if e.type == "page_footer":
            if not (
                0.5 * h < y < bottom < 0.89 * h
                and len(key) >= 10
                and e.text.endswith(("?", "？"))
            ):
                continue
            e.type = "text"
        else:
            if not (0.02 * h <= y < bottom <= 0.18 * h and right - x > 0.18 * w):
                continue
            numbered = bottom - y > 0.035 * h and re.fullmatch(
                r"(?:revision|lesson|unit|chapter|section|exercise|example|problem)\s+\d+(?:\.\d+)*",
                e.text,
                re.IGNORECASE,
            )
            centered = (
                e.page not in titled_or_tabular
                and header_count[e.page] == 1
                and e.metadata.get("source_line_count") == 2
                and abs(x + right - w) < 0.14 * w
                and bottom - y >= 0.028 * h
                and sum(map(len, body[e.page])) <= 100
                and any(c.isalpha() for c in key)
            )
            if not (numbered or centered):
                continue
            e.type = "section_header"
            e.metadata["heading_level"] = 1
        e.metadata.pop("is_running_furniture", None)


def order_numbered_pairs(elements: list[Element]) -> None:
    def marker(e):
        if e.type not in {"text", "list_item"} or not e.bbox:
            return None
        return re.match(r"^(\d{2})\s+\S", e.text)

    start = 0
    while start < len(elements):
        end = start
        numbers = []
        while (
            end < len(elements)
            and elements[start].page == elements[end].page
            and (m := marker(elements[end]))
        ):
            numbers.append(int(m[1]))
            end += 1
        run = elements[start:end]
        start = max(start + 1, end)
        if (
            len(run) < 4
            or len(run) % 2
            or sorted(numbers) != list(range(1, len(run) + 1))
        ):
            continue
        half = len(run) // 2
        if numbers != [*range(1, len(run), 2), *range(2, len(run) + 1, 2)]:
            continue
        pairs = list(zip(run[:half], run[half:], strict=True))
        if any(
            l.bbox[2] >= r.bbox[0]
            or abs(l.bbox[1] - r.bbox[1])
            > 0.5 * min(l.bbox[3] - l.bbox[1], r.bbox[3] - r.bbox[1])
            for l, r in pairs
        ):
            continue
        if any(
            max(l.bbox[3], r.bbox[3]) > min(u.bbox[1], v.bbox[1])
            for (l, r), (u, v) in itertools.pairwise(pairs)
        ):
            continue
        elements[end - len(run) : end] = [e for pair in pairs for e in pair]


def _promote_header_titles(elements: list[Element], pages: dict[int, dict]) -> None:
    headers = [e for e in elements if e.type == "page_header" and e.text and e.bbox]
    if not headers:
        return
    occurrences = Counter(re.sub(r"\d+", "#", _title_key(e.text)) for e in headers)
    body = defaultdict(list)
    for e in elements:
        if e.type not in {"page_header", "page_footer"} and e.text:
            body[e.page].append(_title_key(e.text))
    for e in headers:
        if e.metadata.get("source_line_count", 1) > 1 or len(e.text) > 80:
            continue
        page = pages[e.page]
        width, height = page["width_pt"], page["height_pt"]
        x0, y0, x1, y1 = e.bbox
        if not (0.03 * height <= y0 < y1 <= 0.16 * height):
            continue
        if y1 - y0 <= 0.035 * height or x1 - x0 <= 0.16 * width:
            continue
        numbered = re.fullmatch(
            r"(?:example|exercise|problem|chapter|section)\s+\d+(?:\.\d+)*",
            e.text,
            re.IGNORECASE,
        )
        centered = abs(x0 + x1 - width) <= 0.12 * width and y1 - y0 >= 0.04 * height
        if not (numbered or centered) or re.search(
            r"\n|https?://|www\.|@|\||[.!?。]$", e.text, re.IGNORECASE
        ):
            continue
        key = _title_key(e.text)
        if (
            len(key) < 4
            or not any(c.isalpha() for c in key)
            or occurrences[re.sub(r"\d+", "#", key)] != 1
        ):
            continue
        if any(key in text for text in body[e.page]):
            continue
        e.type = "section_header"
        e.metadata.pop("is_running_furniture", None)
        e.metadata["heading_level"] = 1


def tag_furniture(elements: list[Element], pages: dict[int, dict]) -> None:
    _promote_header_titles(elements, pages)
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


def _same_column_continuation(previous: Element, current: Element) -> bool:
    if previous.page != current.page:
        return False
    if (
        _LIST.match(current.text)
        or _CALLOUT.match(current.text)
        or current.text.startswith("\u3000")
    ):
        return False
    prev_font = previous.metadata.get("font_size")
    curr_font = current.metadata.get("font_size")
    if prev_font and curr_font and abs(prev_font - curr_font) > 1.0:
        return False
    gap = current.bbox[1] - previous.bbox[3]
    max_gap = max(prev_font * 0.65, 6.0) if prev_font else 8.0
    if not (0.0 <= gap <= max_gap):
        return False
    if abs(current.bbox[0] - previous.bbox[0]) > 12.0:
        return False
    overlap = min(previous.bbox[2], current.bbox[2]) - max(
        previous.bbox[0], current.bbox[0]
    )
    min_width = min(
        previous.bbox[2] - previous.bbox[0], current.bbox[2] - current.bbox[0]
    )
    return min_width > 0 and overlap >= 0.5 * min_width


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
                or _same_column_continuation(previous, element)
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


def merge_formula_numbers(elements: list[Element]) -> list[Element]:
    formulas_by_page: dict[int, list[Element]] = defaultdict(list)
    for element in elements:
        if element.type == "formula" and element.metadata.get("latex"):
            formulas_by_page[element.page].append(element)
    absorbed: set[int] = set()
    used_formulas: set[int] = set()
    for element in elements:
        if element.metadata.get("layout_label") != "formula_number":
            continue
        raw = element.text.strip().strip("$").strip()
        if not raw:
            continue
        ny = 0.5 * (element.bbox[1] + element.bbox[3])
        best: tuple[float, float, Element] | None = None
        for formula in formulas_by_page[element.page]:
            if id(formula) in used_formulas:
                continue
            fy0, fy1 = formula.bbox[1], formula.bbox[3]
            fy = 0.5 * (fy0 + fy1)
            v_overlap = min(element.bbox[3], fy1) - max(element.bbox[1], fy0)
            v_dist = abs(ny - fy)
            if v_overlap <= 0 and v_dist > max(0.5 * (fy1 - fy0), 12.0):
                continue
            h_gap = max(
                element.bbox[0] - formula.bbox[2],
                formula.bbox[0] - element.bbox[2],
                0.0,
            )
            candidate = (v_dist, h_gap, formula)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        if best is None:
            continue
        formula = best[2]
        tag = raw
        for start, end in _TAG_WRAPPERS:
            if tag.startswith(start) and tag.endswith(end) and len(tag) > 2:
                tag = tag[1:-1].strip()
                break
        latex = formula.metadata["latex"]
        if tag and r"\tag{" not in latex:
            latex = f"{latex} \\tag{{{tag}}}"
            formula.metadata["latex"] = latex
            formula.text = "$$" + latex + "$$"
        formula.metadata["formula_number"] = raw
        left, top, right, bottom = zip(formula.bbox, element.bbox, strict=True)
        formula.bbox = [min(left), min(top), max(right), max(bottom)]
        formula.source_ref.bbox = formula.bbox
        absorbed.add(id(element))
        used_formulas.add(id(formula))
    return [element for element in elements if id(element) not in absorbed]


def absorb_table_figures(
    elements: list[Element], tables: dict[str, Table]
) -> list[Element]:
    tables_by_page: dict[int, list[Element]] = defaultdict(list)
    for element in elements:
        if element.type == "table" and element.table_id in tables:
            tables_by_page[element.page].append(element)
    dropped: set[int] = set()
    for element in elements:
        if (
            element.type != "figure"
            or element.metadata.get("diagram_id")
            or element.metadata.get("layout_label") in FORMULA_LAYOUTS | {"table"}
        ):
            continue
        area = bbox_area(element.bbox)
        if area <= 0:
            continue
        host = next(
            (
                table_el
                for table_el in tables_by_page[element.page]
                if bbox_inter_area(element.bbox, table_el.bbox) >= 0.8 * area
            ),
            None,
        )
        if host is None:
            continue
        table = tables[host.table_id]
        table.metadata.setdefault("embedded_figures", []).append(
            {
                "bbox": list(element.bbox),
                "text": element.text,
                "layout_label": element.metadata.get("layout_label"),
            }
        )
        if element.text.strip():
            element.metadata["inside_table_id"] = table.id
        else:
            dropped.add(id(element))
    return [element for element in elements if id(element) not in dropped]


def filter_figure_noise(
    elements: list[Element], pages: dict[int, dict]
) -> list[Element]:
    candidates: list[tuple[Element, tuple[float, float, float, float], float]] = []
    dropped: set[int] = set()
    for element in elements:
        if (
            element.type != "figure"
            or element.text.strip()
            or element.metadata.get("diagram_id")
            or element.metadata.get("layout_label")
            in FORMULA_LAYOUTS | {"table", "page_image"}
        ):
            continue
        info = pages.get(element.page) or {}
        pw, ph = info.get("width_pt") or 0.0, info.get("height_pt") or 0.0
        if pw <= 0 or ph <= 0 or not element.bbox:
            continue
        x0, y0, x1, y1 = element.bbox
        w, h = max(x1 - x0, 0.0), max(y1 - y0, 0.0)
        area_ratio = (w * h) / (pw * ph)
        aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
        if area_ratio < 0.0004 or aspect > 15.0:
            dropped.add(id(element))
            continue
        if area_ratio < 0.0025:
            candidates.append(
                (element, (x0 / pw, y0 / ph, x1 / pw, y1 / ph), area_ratio)
            )
    for element, norm_box, _ in candidates:
        matched_pages = {
            other.page
            for other, other_box, _ in candidates
            if bbox_iou(norm_box, other_box) >= 0.7
        }
        if len(matched_pages) >= 5:
            dropped.add(id(element))
    return [element for element in elements if id(element) not in dropped]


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


_SUPERSCRIPT = r"[0-9]{1,3}|[a-z]|\*{1,3}|\\ast|\\dagger|\\ddagger|[†‡§¶]"
_NOTE_MARK = (
    r"[(（]注\s*([0-9０-９]{0,3})[)）]"
    r"|([※*＊][0-9０-９]{1,3})"
    rf"|(?<![0-9m])(?:\$|\\\()\s*\{{?\}}?\^\{{?\s*({_SUPERSCRIPT})\s*\}}?\s*(?:\$|\\\))"
    r"|(?<![0-9m])([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})"
    r"|([†‡§¶])"
)
_NOTE_REF = re.compile(
    rf"{_NOTE_MARK}|(?<=[^\s\d*])(\*{{1,3}})(?![\w*])|\$[^$\n]+\$|\\\(.+?\\\)"
)
_NOTE_DEF = re.compile(
    rf"^[ \t]*(?:{_NOTE_MARK}|(\*{{1,3}})(?=\s)|([0-9]{{1,3}})(?=\s))", re.MULTILINE
)
_LATEX_MARKS = {r"\ast": "*", r"\dagger": "†", r"\ddagger": "‡"}
_NOTE_HOSTS = {"footnote", "text", "list_item"}
_REF_HOSTS = {"text", "list_item", "section_header", "title", "caption", "callout"}


# Other LaTeX spans match without a group so markers inside formulas are skipped.
def _note_key(match: re.Match[str]) -> str | None:
    groups = match.groups()
    if groups[0] is not None:
        return "注" + unicodedata.normalize("NFKC", groups[0])
    value = next((group for group in groups[1:] if group is not None), None)
    return value and unicodedata.normalize("NFKC", _LATEX_MARKS.get(value, value))


# Split a note block at line-start markers; bare stars and digits only mark notes in footnote blocks.
def _note_segments(element: Element) -> list[dict]:
    text, kind = element.text, element.type
    marks = []
    for match in _NOTE_DEF.finditer(text):
        star, digits = match.groups()[-2:]
        if (star or digits) and kind != "footnote":
            continue
        if digits and marks and _note_key(marks[-1]) != str(int(digits) - 1):
            continue
        marks.append(match)
    if not marks or text[: marks[0].start()].strip():
        return []
    bounds = [match.start() for match in marks] + [len(text)]
    return [
        {"key": _note_key(match), "id": None, "text": text[start:end].strip()}
        for match, start, end in zip(marks, bounds, bounds[1:], strict=False)
    ]


# A sole note takes every marker; otherwise the next note within a page wins, then an earlier one on the page.
def _note_target(
    targets: list[tuple[int, int, dict]], page: int, index: int
) -> tuple[int, int, dict] | None:
    if len(targets) == 1:
        return targets[0]
    following = (item for item in targets if item[1] > index and item[0] <= page + 1)
    preceding = [item for item in targets if item[0] == page and item[1] < index]
    return next(following, preceding[-1] if preceding else None)


# Bind note markers in body text and table cells to the note text on the same or next page.
def link_footnotes(elements: list[Element], tables: dict[str, Table]) -> None:
    body = [
        element
        for element in elements
        if element.type not in ("page_header", "page_footer")
        and not element.metadata.get("is_running_furniture")
    ]
    notes: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    hosts: dict[int, tuple[Element, list[dict]]] = {}
    for index, element in enumerate(body):
        if element.type in _NOTE_HOSTS and (segments := _note_segments(element)):
            hosts[index] = (element, segments)
            for segment in segments:
                notes[segment["key"]].append((element.page or 0, index, segment))
    labels = 0
    for index, element in enumerate(body):
        if index in hosts:
            continue
        holders = (
            [(element.metadata, element.text)] if element.type in _REF_HOSTS else []
        )
        if element.table_id in tables:
            holders += [
                (cell.metadata, resolved)
                for cell in tables[element.table_id].cells
                if isinstance(
                    resolved := cell.metadata.get("resolved_text", cell.text), str
                )
            ]
        page = element.page or 0
        for metadata, text in holders:
            for match in _NOTE_REF.finditer(text):
                target = _note_target(notes.get(_note_key(match), []), page, index)
                if target is None:
                    continue
                segment = target[2]
                if segment["id"] is None:
                    labels += 1
                    segment["id"] = str(labels)
                metadata.setdefault("footnote_refs", []).append(
                    [match.start(), match.end(), segment["id"]]
                )
    for element, segments in hosts.values():
        if any(segment["id"] for segment in segments):
            element.type = "footnote"
            element.metadata["footnotes"] = [
                {"id": segment["id"], "text": segment["text"]} for segment in segments
            ]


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
