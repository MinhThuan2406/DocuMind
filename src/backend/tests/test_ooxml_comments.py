"""Unit & integration tests for OOXML comment extraction (PPTX Modern/Classic + DOCX) and Markdown rendering."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import zipfile
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.parser.ooxml_comments import (
    attach_docx_comments,
    extract_docx_comments,
    extract_pptx_slide_comments,
    load_pptx_authors,
)
from backend.parsing.post_processing.render.run import render
from backend.parsing.run import parse

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PPTX_COMMENT_DEMO = _REPO_ROOT / "data" / "inputs" / "demo" / "pptx_commenttest.pptx"
_DOCX_COMMENT_DEMO = _REPO_ROOT / "data" / "inputs" / "demo" / "docx_commenttest.docx"
_DOCX_COMMENT_RUN_JSON = _REPO_ROOT / "data" / "outputs" / "runs" / "docx_commenttest" / "docx_commenttest.json"


def test_classic_pptx_comments_unit() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "classic.pptx"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr(
                "ppt/commentAuthors.xml",
                '<p:cmAuthorLst xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cmAuthor id="0" name="Alice" initials="AL"/>'
                "</p:cmAuthorLst>",
            )
            zf.writestr(
                "ppt/comments/comment1.xml",
                '<p:cmLst xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cm authorId="0" dt="2026-12-10T10:00:00" idx="1">'
                "<p:pos x=\"100\" y=\"200\"/>"
                "<p:text>Classic slide comment</p:text>"
                "</p:cm>"
                "</p:cmLst>",
            )
        with zipfile.ZipFile(p, "r") as zf:
            authors = load_pptx_authors(zf)
            assert authors == {"0": "Alice"}
            rels = {"rId1": ("http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments", "ppt/comments/comment1.xml")}
            threads = extract_pptx_slide_comments(zf, rels, authors)
            assert len(threads) == 1
            assert threads[0].author == "Alice"
            assert threads[0].text == "Classic slide comment"


def test_pptx_commenttest_end_to_end() -> None:
    if not _PPTX_COMMENT_DEMO.exists():
        print(f"SKIP: {_PPTX_COMMENT_DEMO} not found")
        return

    with tempfile.TemporaryDirectory() as td:
        res = parse(_PPTX_COMMENT_DEMO, outputs_root=td, do_enrich=False)
        doc = json.loads(res.unified_json_path.read_text(encoding="utf-8"))
        cm_blocks = [b for b in doc["blocks"] if b["type"] == "comment"]
        assert len(cm_blocks) == 18, f"Expected 18 top-level PPTX comments (P01-P18), got {len(cm_blocks)}"

        per_slide = {}
        for b in cm_blocks:
            pno = b["provenance"]["page_no"]
            per_slide[pno] = per_slide.get(pno, 0) + 1
        assert per_slide == {1: 5, 2: 5, 3: 4, 4: 4}, f"Unexpected per-slide comment distribution: {per_slide}"

        by_prefix = {b["text"].split()[0]: b for b in cm_blocks}
        for i in range(1, 19):
            key = f"P{i:02d}"
            assert key in by_prefix, f"Missing comment {key}"

        # Verify threaded replies
        assert len(by_prefix["P03"]["payload"]["replies"]) == 1
        assert "P03-R1" in by_prefix["P03"]["payload"]["replies"][0]["text"]
        assert by_prefix["P03"]["payload"]["replies"][0]["author"] == "森 梓"

        assert len(by_prefix["P07"]["payload"]["replies"]) == 1
        assert "P07-R1" in by_prefix["P07"]["payload"]["replies"][0]["text"]

        assert len(by_prefix["P11"]["payload"]["replies"]) == 1
        assert "P11-R1" in by_prefix["P11"]["payload"]["replies"][0]["text"]

        # Verify authors resolved from ppt/authors.xml
        authors = {b["payload"]["author"] for b in cm_blocks}
        assert {"Avery Chen", "森 梓", "Mina Reyes"}.issubset(authors), f"Unexpected authors: {authors}"

        # Verify Markdown rendering in both preview and index modes
        preview_md = res.preview_md_path.read_text(encoding="utf-8")
        index_md = res.index_md_path.read_text(encoding="utf-8")
        for token in ("P01", "P03-R1", "P07-R1", "P11-R1", "P18", "Avery Chen", "森 梓"):
            assert token in preview_md, f"Missing {token!r} in preview.md"
            assert token in index_md, f"Missing {token!r} in index.md"


def test_docx_commenttest_extraction_attachment_and_render() -> None:
    if not _DOCX_COMMENT_DEMO.exists():
        print(f"SKIP: {_DOCX_COMMENT_DEMO} not found")
        return

    threads = extract_docx_comments(_DOCX_COMMENT_DEMO)
    assert len(threads) == 15, f"Expected 15 top-level DOCX comment threads (W01-W15), got {len(threads)}"

    by_prefix = {t.text.split()[0]: t for t in threads}
    for i in range(1, 16):
        key = f"W{i:02d}"
        assert key in by_prefix, f"Missing DOCX comment {key}"

    # Verify threaded replies (W02-R1, W09-R1)
    assert len(by_prefix["W02"].replies) == 1 and "W02-R1" in by_prefix["W02"].replies[0].text
    assert len(by_prefix["W09"].replies) == 1 and "W09-R1" in by_prefix["W09"].replies[0].text

    # Verify multi-paragraph comment W06
    assert "At this insertion point" in by_prefix["W06"].text
    assert "担当者は受入責任者に確認" in by_prefix["W06"].text

    # Verify resolved status on W15 (done="1" in commentsExtended.xml)
    assert by_prefix["W15"].resolved is True
    assert by_prefix["W01"].resolved is False

    # Verify anchor text extraction
    assert "Cold chain receiving review" in by_prefix["W01"].anchor_text
    assert "Gate 7" in by_prefix["W03"].anchor_text
    assert "Figure 1" in by_prefix["W10"].anchor_text

    # Attach to existing parsed docx_commenttest.json (if present) and verify page placement + rendering
    if _DOCX_COMMENT_RUN_JSON.exists():
        doc = copy.deepcopy(json.loads(_DOCX_COMMENT_RUN_JSON.read_text(encoding="utf-8")))
        # Strip any pre-existing comments before attaching
        doc["blocks"] = [b for b in doc["blocks"] if b.get("type") != "comment"]
        cnt = attach_docx_comments(doc, _DOCX_COMMENT_DEMO)
        assert cnt == 15

        cm_blocks = [b for b in doc["blocks"] if b["type"] == "comment"]
        assert len(cm_blocks) == 15
        pages_used = {b["provenance"]["page_no"] for b in cm_blocks}
        assert pages_used == {1, 2, 3}, f"Expected comments distributed across pages 1..3, got {pages_used}"

        preview_md = render(doc, mode="preview")
        index_md = render(doc, mode="index")
        assert isinstance(preview_md, str) and isinstance(index_md, str)
        for token in ("W01", "W02-R1", "W06", "担当者は受入責任者に確認", "W09-R1", "W15", "resolved"):
            assert token in preview_md, f"Missing {token!r} in rendered DOCX preview"
            assert token in index_md, f"Missing {token!r} in rendered DOCX index"


if __name__ == "__main__":
    test_classic_pptx_comments_unit()
    print("PASS: test_classic_pptx_comments_unit")
    test_pptx_commenttest_end_to_end()
    print("PASS: test_pptx_commenttest_end_to_end")
    test_docx_commenttest_extraction_attachment_and_render()
    print("PASS: test_docx_commenttest_extraction_attachment_and_render")
    print("\nAll 3 comment tests passed.")

