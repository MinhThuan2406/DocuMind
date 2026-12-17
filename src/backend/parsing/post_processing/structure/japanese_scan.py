"""Cross-check short Japanese labels on image-only PDF pages."""

import logging
import os
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path

import pymupdf
from opencc import OpenCC

_KANJI = re.compile(r"[一-龯]{2,}")
_NAME = re.compile(r"([一-龯]{2,})([ァ-ヺー]{3,})")
_CELL = re.compile(r"(<td\b[^>]*>)([一-龯]{2,}[ァ-ヺー]{3,})(</td>)", re.I)


@lru_cache(maxsize=1)
def _converters():
    return OpenCC("s2t"), OpenCC("t2jp")


def _heading(text: str, context: str) -> str:
    def recover(match):
        original = match.group()
        if original in context:
            return original
        traditional, japanese = _converters()
        candidate = japanese.convert(traditional.convert(original))
        return candidate if candidate in context and len(candidate) == len(original) else original

    return _KANJI.sub(recover, text)


def _unvoiced(kana: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", kana) if not unicodedata.combining(c))


def _candidate(label: str, context: str) -> str | None:
    prefix, suffix = _NAME.fullmatch(label).groups()
    if label in context:
        return None
    prefixes = {
        start for start, end in _NAME.findall(context)
        if len(start) == len(prefix) and _unvoiced(end) == _unvoiced(suffix)
        and sum(a != b for a, b in zip(start, prefix)) == 1
    }
    return prefixes.pop() + suffix if len(prefixes) == 1 else None


def _read_region(page, meta: dict, bbox: list) -> str:
    paths = [Path(sys.prefix) / "share/tessdata", Path("/usr/share/tesseract-ocr/5/tessdata")]
    if os.getenv("TESSDATA_PREFIX"):
        paths.insert(0, Path(os.environ["TESSDATA_PREFIX"]))
    folder = next((p for p in paths if (p / "jpn.traineddata").is_file()), None)
    if not folder:
        logging.getLogger(__name__).warning("Skipping Japanese region check: missing jpn.traineddata")
        return ""
    width, height = meta.get("width"), meta.get("height")
    if not width or not height or not bbox:
        return ""
    rect = pymupdf.Rect(bbox) * pymupdf.Matrix(page.rect.width / width, page.rect.height / height)
    rect &= page.rect
    if rect.is_empty or rect.get_area() > 2_000_000:
        return ""
    try:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect, annots=False)
        data = pix.pdfocr_tobytes(language="jpn", tessdata=str(folder))
        with pymupdf.open(stream=data, filetype="pdf") as check:
            return check[0].get_text()
    except (RuntimeError, ValueError, OSError):
        logging.getLogger(__name__).warning("Japanese region OCR failed", exc_info=True)
        return ""


def _table(markup: str, context: str, read_table: Callable[[], str]) -> tuple[str, set[str]]:
    candidates = {}
    for _, label, _ in _CELL.findall(markup):
        candidate = _candidate(label, context)
        if candidate and candidate not in markup:
            candidates[label] = candidate
    if not candidates:
        return markup, set()
    verified = set(candidates.values()).intersection(line.strip() for line in read_table().splitlines())

    def replace(match):
        start, label, end = match.groups()
        candidate = candidates.get(label)
        return start + candidate + end if candidate in verified else match.group()

    return _CELL.sub(replace, markup), verified


def _paragraph(text: str, verified: set[str], read_text: Callable[[], str]) -> str:
    replacements = {}
    for prefix, suffix in _NAME.findall(text):
        matches = [
            name for name in verified if name.startswith(prefix)
            and _unvoiced(name[len(prefix):]) == _unvoiced(suffix)
        ]
        if len(matches) == 1 and matches[0] != prefix + suffix:
            replacements[prefix + suffix] = matches[0]
    if not replacements:
        return text
    evidence = "".join(read_text().split())

    def replace(match):
        original = match.group()
        name = replacements.get(original)
        if name and name[len(match[1]) - 1:] in evidence and original not in evidence:
            return name
        return original

    return _NAME.sub(replace, text)


def restore_japanese_scan(doc: dict, source: Path) -> None:
    pages = defaultdict(list)
    for block in doc["blocks"]:
        pages[block["provenance"]["page_no"]].append(block)
    prose = {
        n: "\n".join(b["text"] for b in blocks if b["type"] == "paragraph" and b.get("text"))
        for n, blocks in pages.items()
    }
    with pymupdf.open(source) as pdf:
        for meta in doc["pages"]:
            n = meta["page_no"]
            if not 1 <= n <= len(pdf) or len(re.findall("[ぁ-ゖ]", prose.get(n, ""))) < 5:
                continue
            page = pdf[n - 1]
            if page.get_text().strip():
                continue
            context = "\n".join(prose.get(i, "") for i in (n - 1, n, n + 1))
            verified = set()
            for block in pages[n]:
                if block["type"] == "heading":
                    block["text"] = _heading(block["text"], context)
                elif block["type"] == "table" and block["payload"].get("html"):
                    payload = block["payload"]
                    bbox = block["provenance"].get("bbox")
                    payload["html"], names = _table(
                        payload["html"], prose[n], partial(_read_region, page, meta, bbox)
                    )
                    verified.update(names)
            if verified:
                for block in pages[n]:
                    if block["type"] == "paragraph" and block.get("text"):
                        bbox = block["provenance"].get("bbox")
                        block["text"] = _paragraph(
                            block["text"], verified, partial(_read_region, page, meta, bbox)
                        )
