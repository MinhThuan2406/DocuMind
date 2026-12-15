from __future__ import annotations

import itertools
import re
from dataclasses import replace
from unicodedata import normalize

from PIL import Image

from pdf.models import BBox
from src.adapters.vlm.base import VlmBlock
from src.adapters.vlm.profile import MediaConfig

_CJK = re.compile(r"[\u3400-\u9fff]")


def _rows(text: str) -> list[list[str]]:
    if not text.endswith("<nl>") or not 3 <= text.count("<nl>") <= 80:
        return []
    rows = []
    for line in text[:-4].split("<nl>"):
        cells = re.findall(r"<([fe])cel>([^<>]*)", line)
        if len(cells) < 2 or "".join(f"<{tag}cel>{s}" for tag, s in cells) != line:
            return []
        if any(bool(s) != (tag == "f") for tag, s in cells):
            return []
        if rows and len(cells) != len(rows[0]):
            return []
        rows.append([s for _, s in cells])
    return rows


def _encode(
    rows: list[list[str]], spans: dict[tuple[int, int], str] | None = None
) -> str:
    spans = spans or {}
    return "".join(
        "".join(
            "<fcel>" + s if s else spans.get((r, c), "<ecel>")
            for c, s in enumerate(row)
        )
        + "<nl>"
        for r, row in enumerate(rows)
    )


def _compact(text: str) -> str:
    return "".join(normalize("NFKC", text).split())


def _reconcile(rows: list[list[str]], auxiliary: str) -> bool:
    lines = [_compact(line) for line in auxiliary.splitlines() if line.strip()]
    if len(lines) != len(rows):
        return False
    for i, (line, following) in enumerate(itertools.pairwise(lines)):
        if not _CJK.search(line[-1]) or line.count("(") != line.count(")") + 1:
            continue
        left, right = rows[i : i + 2]
        if not left[-1].endswith((")", "）")) or not right[-1].endswith((")", "）")):
            continue
        expected = _compact("".join(right))
        if line != _compact("".join(left)[:-1]) or following not in (
            expected,
            expected.replace("、", ""),
        ):
            continue
        if following.count(")") != following.count("(") + 1:
            continue
        if not all(_CJK.search(cell) for cell in left + right):
            continue
        left[-1] = left[-1][:-1]
        rows[i : i + 2] = [[x + y for x, y in zip(left, right, strict=True)]]
        return True
    return False


def _rules(gray, count: int, detect_borders: bool = False) -> list[float]:
    import cv2
    import numpy as np

    h, w = gray.shape
    clean = cv2.dilate(gray, np.ones((1, max(6, w // 110)), np.uint8))
    radius = max(4, h // 65)
    profile = cv2.erode(clean, np.ones((radius, 1), np.uint8)).mean(axis=1)
    candidates = []
    for _ in range(count * 3):
        y = int(profile.argmin())
        if profile[y] > 175:
            break
        start, end = max(0, y - radius), min(h, y + radius + 1)
        band = clean[start:end]
        thickness = max(1, w // 400)
        strength = np.partition(band, thickness - 1, axis=0)[:thickness].mean()
        candidates.append((strength, y / h))
        profile[max(0, y - radius * 2) : y + radius * 2 + 1] = 255
    if detect_borders:
        top = [c for c in candidates if c[1] < 0.05 and c[0] <= 190]
        bottom = [c for c in candidates if c[1] > 0.95 and c[0] <= 190]
        if not top or not bottom:
            return []
        candidates = [(0, min(top)[1]), (0, min(bottom)[1])] + [
            c for c in candidates if 0.05 <= c[1] <= 0.95
        ]
    candidates.sort()
    if len(candidates) < count or candidates[count - 1][0] > 185:
        return []
    if len(candidates) > count and candidates[count][0] - candidates[count - 1][0] < 5:
        return []
    positions = sorted(pos for _, pos in candidates[:count])
    return positions if positions[0] < 0.05 and positions[-1] > 0.95 else []


def _grid(rows: list[list[str]], gray, detect_borders: bool) -> list[list[str]]:
    body = rows[1:]
    if len(body) < 4 or len(rows[0]) < 3:
        return rows
    if any(cell and not _CJK.search(cell) for row in body for cell in row):
        return rows
    for step in (2, 3, 4):
        if len(body) % step or len(body) < step * 2:
            continue
        groups = [body[i : i + step] for i in range(0, len(body), step)]
        if not any(
            all(0 < sum(bool(row[col]) for row in group) < step for group in groups)
            for col in range(len(rows[0]))
        ):
            continue
        if not _rules(gray.T, len(rows[0]) + 1, detect_borders):
            return rows
        lines = _rules(gray, len(groups) + 2, detect_borders)
        if not lines or not 0.05 < lines[1] < 0.30:
            continue
        stride = (lines[-1] - lines[1]) / len(groups)
        if any(
            abs(y - lines[1] - i * stride) > stride * 0.15
            for i, y in enumerate(lines[1:])
        ):
            continue
        return [
            rows[0],
            *[["".join(col) for col in zip(*group, strict=True)] for group in groups],
        ]
    return rows


def _span(rows: list[list[str]], gray) -> str | None:
    import cv2
    import numpy as np

    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    def rules(bitmap, count):
        points = np.flatnonzero(
            np.count_nonzero(bitmap, axis=1) > bitmap.shape[1] * 0.55
        )
        runs = np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
        if len(runs) != count or not points.size:
            return []
        lines = [int(group.mean()) for group in runs]
        if (
            lines[0] > 0.04 * len(bitmap)
            or lines[-1] < 0.96 * len(bitmap)
            or min(np.diff(lines)) < 20
        ):
            return []
        return lines

    ys = rules(ink, len(rows) + 1)
    xs = rules(ink.T, len(rows[0]) + 1)
    if not xs or not ys:
        return None
    gap = {}
    for vertical, bitmap, lines, edges in ((False, ink, ys, xs), (True, ink.T, xs, ys)):
        for i, y in enumerate(lines):
            for j, (x, end) in enumerate(itertools.pairwise(edges)):
                band = bitmap[max(0, y - 2) : y + 3, x + 4 : end - 4]
                coverage = np.any(band, axis=0).mean()
                if coverage >= 0.98:
                    continue
                if coverage > 0.02 or gap or i == 0 or i == len(lines) - 1:
                    return None
                r, c = (j, i) if vertical else (i, j)
                if (
                    rows[r][c]
                    or not rows[r if vertical else r - 1][c - 1 if vertical else c]
                ):
                    return None
                gap[r, c] = "<lcel>" if vertical else "<ucel>"
    return _encode(rows, gap) if gap else None


def table_text(
    text: str, auxiliary: str, crop=None, *, detect_borders: bool = False
) -> str:
    rows = _rows(text)
    if not rows:
        return text
    if auxiliary and _reconcile(rows, auxiliary):
        return _encode(rows)
    if not crop or not any("" in row for row in rows):
        return text
    if not any(_CJK.search(cell) for row in rows for cell in row):
        return text
    gray = crop()
    if min(gray.shape) < 160:
        return text
    return _span(rows, gray) or _encode(_grid(rows, gray, detect_borders))


def _inline(block: VlmBlock, blocks: list[VlmBlock]) -> VlmBlock:
    x, y, right, bottom = block.bbox
    height = bottom - y
    tex = block.text.strip()
    if not tex or re.search(r"\\(?:begin|tag|label|\\)|[\n$]", tex):
        return block
    for other in blocks:
        if other.label != "text" or not other.text.strip() or other.angle:
            continue
        l, t, r, b = other.bbox
        if (
            0 <= max(l - right, x - r) <= height
            and min(b, bottom) - max(t, y) >= 0.75 * max(height, b - t) > 0
        ):
            tex = tex.removeprefix(r"\[").removesuffix(r"\]").strip()
            if tex and r"\(" not in tex:
                return replace(block, label="text", text=r"\(" + tex + r"\)")
    return block


def _columns(run: list[VlmBlock], width: float) -> list[VlmBlock]:
    if len(run) < 6 or any(
        len(b.text) < 40 or "\n" in b.text or b.confidence <= 0 for b in run
    ):
        return run
    left = [b for b in run if b.bbox[2] <= width * 0.50]
    right = [b for b in run if b.bbox[0] >= width * 0.50]
    if min(len(left), len(right)) < 3 or len(left) + len(right) != len(run):
        return run
    if run[0] != left[0] or run[-1] != right[-1]:
        return run
    for column in (left, right):
        if any(b.bbox[2] - b.bbox[0] < width * 0.25 for b in column):
            return run
        if any(a.bbox[3] > b.bbox[1] + 2 for a, b in itertools.pairwise(column)):
            return run
    if min(left[-1].bbox[3], right[-1].bbox[3]) <= max(
        left[1].bbox[1], right[1].bbox[1]
    ):
        return run
    return left + right


def refine_page(
    blocks: list[VlmBlock],
    inline: set[BBox],
    image: Image.Image,
    page_size: tuple[float, float],
    auxiliary: dict[BBox, str],
    media: MediaConfig,
) -> list[VlmBlock]:
    result = []
    start = 0
    for i, block in enumerate(blocks):
        if not block.warnings and not block.angle and block.confidence > 0:
            if block.label == "table" and (
                media.recover_table_grid or block.bbox in auxiliary
            ):

                def crop(bbox=block.bbox):
                    import numpy as np

                    box = tuple(
                        round(x * edge / size)
                        for x, edge, size in zip(
                            bbox, image.size * 2, page_size * 2, strict=True
                        )
                    )
                    pic = image.crop(box).convert("L")
                    pic.thumbnail((1600, 1600))
                    return np.asarray(pic)

                text = table_text(
                    block.text,
                    auxiliary.get(block.bbox, ""),
                    crop if media.recover_table_grid else None,
                    detect_borders=media.detect_table_borders,
                )
                block = replace(block, text=text)
            elif (
                media.inline_math and block.bbox in inline and block.label == "formula"
            ):
                block = _inline(block, blocks)
        result.append(block)
        if media.refine_order and (
            block.label != "text" or block.angle or block.merge_prev or block.warnings
        ):
            result[start:i] = _columns(result[start:i], page_size[0])
            start = i + 1
    if media.refine_order:
        result[start:] = _columns(result[start:], page_size[0])
    return result
