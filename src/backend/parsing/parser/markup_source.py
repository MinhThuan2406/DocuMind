"""Recover source-level structure dropped by Docling for Markdown, HTML, and plain text."""

from __future__ import annotations

import base64
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil

from backend.parsing.parser.ooxml_comments import CommentThread, _build_comment_block

_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_MD_STRIKE_RE = re.compile(r"~~([^~\n]+)~~")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)")
_DATA_URI_RE = re.compile(r"^data:image/([a-zA-Z0-9+.\-]+);base64,(.+)$", re.DOTALL)
_EXT_MAP = {"jpeg": ".jpg", "svg+xml": ".svg", "x-icon": ".ico"}


def _renumber(blocks: list[dict]) -> None:
    for order, block in enumerate(blocks, 1):
        block["id"] = f"b_{order:04d}"
        block["order"] = order


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _bq_key(text: str) -> str:
    return re.sub(r"[—–\-]+", "-", _norm_ws(text))


def _safe_local_asset(source_dir: Path, raw_src: str) -> Path | None:
    if raw_src.startswith(("http://", "https://", "data:", "/")):
        return None
    base = source_dir.resolve()
    cand = (base / raw_src).resolve()
    try:
        cand.relative_to(base)
    except ValueError:
        return None
    return cand if cand.is_file() else None


def _save_data_uri(data_uri: str, output_dir: Path, seq: int) -> str | None:
    match = _DATA_URI_RE.match(data_uri.strip())
    if not match:
        return None
    raw_ext = match.group(1).lower()
    ext = _EXT_MAP.get(raw_ext, f".{raw_ext}")
    try:
        payload = base64.b64decode(match.group(2), validate=False)
    except Exception:
        return None
    if not payload:
        return None
    rel = Path("imgs") / f"inline_fig_{seq:04d}{ext}"
    dst = output_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    return rel.as_posix()


def _copy_local_asset(asset: Path, output_dir: Path, seq: int) -> str:
    ext = asset.suffix.lower() or ".png"
    rel = Path("imgs") / f"linked_fig_{seq:04d}{ext}"
    dst = output_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(asset, dst)
    return rel.as_posix()


class _FigureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.figures: list[dict[str, str]] = []
        self._cur: dict[str, str] | None = None
        self._in_cap = False
        self._cap_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "figure":
            self._cur = {"src": "", "alt": "", "caption": ""}
        elif t == "img":
            if self._cur is not None and not self._cur["src"]:
                self._cur["src"] = attr_map.get("src", "")
                self._cur["alt"] = attr_map.get("alt", "")
            elif self._cur is None:
                self.figures.append({"src": attr_map.get("src", ""), "alt": attr_map.get("alt", ""), "caption": ""})
        elif t == "figcaption" and self._cur is not None:
            self._in_cap = True
            self._cap_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "figcaption" and self._in_cap:
            if self._cur is not None:
                self._cur["caption"] = _norm_ws("".join(self._cap_buf))
            self._in_cap = False
        elif t == "figure" and self._cur is not None:
            self.figures.append(self._cur)
            self._cur = None

    def handle_data(self, data: str) -> None:
        if self._in_cap:
            self._cap_buf.append(data)


def enrich_markdown_from_source(document: dict, source_path: Path, output_dir: Path) -> int:
    """Restore HTML comments, blockquotes, strikethrough spans, and local/external image refs from `.md`."""
    raw = source_path.read_text(encoding="utf-8", errors="replace")
    blocks = document["blocks"]
    changed = 0

    # 1. Blockquotes
    bq_lines = [
        _bq_key(re.sub(r"\*\*|__|~~|`", "", ln.lstrip()[1:]))
        for ln in raw.splitlines()
        if ln.lstrip().startswith(">")
    ]
    bq_lines = [ln for ln in bq_lines if ln]
    for b in blocks:
        if b.get("type") != "paragraph":
            continue
        bt = _bq_key(b.get("text") or "")
        if not bt:
            continue
        if any(bt == q or (len(bt) >= 8 and bt in q) for q in bq_lines):
            b.setdefault("payload", {})["blockquote"] = True
            changed += 1

    # 2. Strikethrough spans stripped by Docling
    strike_tokens = [m.group(1).strip() for m in _MD_STRIKE_RE.finditer(raw) if m.group(1).strip()]
    for token in strike_tokens:
        for b in blocks:
            txt = b.get("text") or ""
            if b.get("type") == "paragraph" and token in txt and f"~~{token}~~" not in txt:
                b["text"] = txt.replace(token, f"~~{token}~~", 1)
                changed += 1
                break

    # 3. Images
    md_imgs = [(m.group(1).strip(), m.group(2).strip()) for m in _MD_IMAGE_RE.finditer(raw)]
    fig_blocks = [b for b in blocks if b.get("type") == "figure"]
    for idx, (alt, img_src) in enumerate(md_imgs, 1):
        if idx > len(fig_blocks):
            break
        fb = fig_blocks[idx - 1]
        payload = fb.setdefault("payload", {})
        if alt and not payload.get("caption"):
            payload["caption"] = alt
        if img_src.startswith("data:image/"):
            saved = _save_data_uri(img_src, output_dir, idx)
            if saved:
                payload["image_path"] = saved
                changed += 1
        elif (local := _safe_local_asset(source_path.parent, img_src)) is not None:
            payload["image_path"] = _copy_local_asset(local, output_dir, idx)
            changed += 1
        else:
            payload["external_src"] = img_src
            changed += 1

    # 4. HTML comments inside Markdown
    for idx, match in enumerate(_HTML_COMMENT_RE.finditer(raw), 1):
        comment_txt = match.group(1).strip()
        if not comment_txt:
            continue
        thread = CommentThread(f"md_c_{idx}", "", "", comment_txt)
        blk = _build_comment_block(
            thread,
            page_no=None,
            heading_path=[],
            source_backend="xml_docling",
            source_label="md_comment",
            source_id=f"md_comment_{idx}",
        )
        blocks.append(blk)
        changed += 1

    if changed:
        _renumber(blocks)
    return changed


def enrich_html_from_source(document: dict, source_path: Path, output_dir: Path) -> int:
    """Restore HTML comments, `<figcaption>`, inline data-URI images, and local/external image refs."""
    raw = source_path.read_text(encoding="utf-8", errors="replace")
    blocks = document["blocks"]
    changed = 0

    parser = _FigureParser()
    parser.feed(raw)
    fig_blocks = [b for b in blocks if b.get("type") == "figure"]
    for idx, info in enumerate(parser.figures, 1):
        if idx > len(fig_blocks):
            break
        fb = fig_blocks[idx - 1]
        payload = fb.setdefault("payload", {})
        caption = info["caption"] or info["alt"]
        if caption and not payload.get("caption"):
            payload["caption"] = caption
            changed += 1
        img_src = info["src"].strip()
        if not img_src:
            continue
        if img_src.startswith("data:image/"):
            saved = _save_data_uri(img_src, output_dir, idx)
            if saved:
                payload["image_path"] = saved
                changed += 1
        elif (local := _safe_local_asset(source_path.parent, img_src)) is not None:
            payload["image_path"] = _copy_local_asset(local, output_dir, idx)
            changed += 1
        else:
            payload["external_src"] = img_src
            changed += 1

    for idx, match in enumerate(_HTML_COMMENT_RE.finditer(raw), 1):
        comment_txt = match.group(1).strip()
        if not comment_txt:
            continue
        thread = CommentThread(f"html_c_{idx}", "", "", comment_txt)
        blk = _build_comment_block(
            thread,
            page_no=None,
            heading_path=[],
            source_backend="xml_docling",
            source_label="html_comment",
            source_id=f"html_comment_{idx}",
        )
        blocks.append(blk)
        changed += 1

    if changed:
        _renumber(blocks)
    return changed


_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(?:={3,}|-{3,})\s*$")


def _match_source_lines(
    raw_lines: list[str],
    target_text: str,
    start_idx: int,
    *,
    strip_first_marker: bool = False,
) -> tuple[str | None, int]:
    """Find the earliest contiguous slice of `raw_lines[start_idx:]` matching `target_text` modulo whitespace."""
    goal = _norm_ws(target_text)
    if not goal:
        return None, start_idx
    n = len(raw_lines)
    for i in range(start_idx, n):
        first_raw = raw_lines[i]
        if not first_raw.strip() or _SETEXT_UNDERLINE_RE.match(first_raw):
            continue
        first_cand = _LIST_MARKER_RE.sub("", first_raw, count=1) if strip_first_marker else first_raw
        first_norm = _norm_ws(first_cand)
        if not first_norm or not goal.startswith(first_norm):
            continue
        acc_lines = [first_cand.rstrip()]
        acc_norm = first_norm
        if acc_norm == goal:
            return "\n".join(acc_lines).strip(), i + 1
        for j in range(i + 1, n):
            ln = raw_lines[j]
            if not ln.strip():
                break
            acc_lines.append(ln.rstrip())
            acc_norm = _norm_ws(f"{acc_norm} {ln}")
            if acc_norm == goal:
                return "\n".join(acc_lines).strip(), j + 1
            if len(acc_norm) > len(goal) + 2 or not goal.startswith(acc_norm):
                break
    return None, start_idx


def restore_txt_linebreaks(document: dict, normalized_md_path: Path) -> int:
    """Restore original single line breaks collapsed by Docling when parsing plain `.txt` via `.md`."""
    raw = normalized_md_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = raw.splitlines()
    cursor = 0
    changed = 0
    for b in document["blocks"]:
        btype = b.get("type")
        if btype == "paragraph":
            cur = b.get("text") or ""
            matched, next_cursor = _match_source_lines(raw_lines, cur, cursor)
            if matched is None and cursor > 0:
                matched, next_cursor = _match_source_lines(raw_lines, cur, 0)
            if matched is not None:
                cursor = next_cursor
                if "\n" in matched and cur != matched:
                    b["text"] = matched
                    changed += 1
        elif btype == "list":
            items = (b.get("payload") or {}).get("items") or []
            for idx, item in enumerate(items):
                cur = item.get("text") or "" if isinstance(item, dict) else str(item)
                matched, next_cursor = _match_source_lines(raw_lines, cur, cursor, strip_first_marker=True)
                if matched is None and cursor > 0:
                    matched, next_cursor = _match_source_lines(raw_lines, cur, 0, strip_first_marker=True)
                if matched is not None:
                    cursor = next_cursor
                    if "\n" in matched and cur != matched:
                        if isinstance(item, dict):
                            item["text"] = matched
                        else:
                            items[idx] = matched
                        changed += 1
    return changed