"""Unit & integration tests for native OOXML DOCX hybrid parsing (`docx_native.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.parser.docx_native import _extract_docx_table_payload, _extract_paragraph_info
from backend.parsing.run import parse

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DOCX_STRESS = _REPO_ROOT / "data" / "inputs" / "demo" / "docx_stresstest.docx"
_DOCX_COMMENT = _REPO_ROOT / "data" / "inputs" / "demo" / "docx_commenttest.docx"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def test_docx_native_strikethrough_and_merged_table_unit() -> None:
    p_xml = (
        f'<w:p xmlns:w="{_W_NS}">'
        '<w:r><w:rPr><w:strike/></w:rPr><w:t>Old</w:t></w:r>'
        '<w:r><w:t> -> </w:t></w:r>'
        '<w:del><w:r><w:delText>Deleted</w:delText></w:r></w:del>'
        '<w:r><w:t> New</w:t></w:r>'
        "</w:p>"
    )
    info = _extract_paragraph_info(ET.fromstring(p_xml), html_mode=False)
    assert info["text"] == "~~Old~~ -> ~~Deleted~~ New", f"Unexpected text: {info['text']!r}"

    tbl_xml = (
        f'<w:tbl xmlns:w="{_W_NS}">'
        '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Header</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>Span</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:rPr><w:strike/></w:rPr><w:t>100</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>'
        '<w:tc><w:p><w:r><w:t>200</w:t></w:r></w:p></w:tc></w:tr>'
        "</w:tbl>"
    )
    payload, _ = _extract_docx_table_payload(ET.fromstring(tbl_xml))
    assert payload["has_merged_cells"] is True
    assert 'colspan="2"' in payload["html"]
    assert 'rowspan="2"' in payload["html"]
    assert "<del>100</del>" in payload["html"]
    assert "~~100~~" in payload["markdown"]


def test_docx_stresstest_end_to_end_full_recall() -> None:
    if not _DOCX_STRESS.exists():
        print(f"SKIP: {_DOCX_STRESS} not found")
        return

    with tempfile.TemporaryDirectory() as td:
        logs: list[tuple[str, str, str]] = []
        res = parse(
            _DOCX_STRESS,
            outputs_root=td,
            do_enrich=False,
            on_progress=lambda st, act, msg: logs.append((st, act, msg)),
        )
        assert res.unified_json_path.exists()
        assert res.preview_md_path.exists()
        assert (res.output_dir / f"{_DOCX_STRESS.stem}.pdf").exists()

        doc = json.loads(res.unified_json_path.read_text(encoding="utf-8"))
        assert doc["document"]["parser_backend"] == "xml_docx"
        assert doc["document"]["source_format"] == "docx"
        footers = [b for b in doc["blocks"] if b["type"] == "footer"]
        assert [(b["provenance"]["page_no"], b["text"].split()[-1]) for b in footers] == [
            (page, str(page)) for page in range(1, 7)
        ]
        assert any("routed to DOCX (native OOXML)" in msg for _, _, msg in logs)

        preview_md = res.preview_md_path.read_text(encoding="utf-8")
        # Every previously-missing heading, paragraph, Japanese phrase, off-page note, footnote, endnote & overlap must be present!
        must_have = [
            "Cold chain shift register",
            "Receiving 受入",
            "Sensor check 測温",
            "Decision notes 判定メモ",
            "カタカナ",
            "W01-FOOTNOTE",
            "W04-ENDNOTE",
            "W04 Service annex",
            "W04 LEFT",
            "W04 BELOW",
            "W04 EDGE / 右端クリップ",
            "Probe trend and routing",
            "測温推移と判定フロー",
            "W03-CHART",
            "Telemetry routing and replay",
            "測温データの経路と再送",
            "Recorder and field annotations",
            "記録装置と現場の注記",
            "W04-LAYERS",
            "QC PASS",
            "LOCK / ロック",
            "解除後 / CLEAR",
            "Probe A 再検査",
            "品質確認 HOLD B7",
        ]
        for needle in must_have:
            assert needle in preview_md, f"Missing expected content in docx_stresstest preview.md: {needle!r}"

        # Standalone oMath formula block must exist
        formulas = [b for b in doc["blocks"] if b["type"] == "formula"]
        assert len(formulas) >= 1, "Expected standalone oMath formula block"
        assert r"\Delta" in (formulas[0].get("payload") or {}).get("latex", "")

        # Headers & footers captured in JSON but excluded from markdown
        assert any(b["type"] == "header" and not b["include_in_markdown"] for b in doc["blocks"])
        assert any(b["type"] == "footer" and not b["include_in_markdown"] for b in doc["blocks"])
        assert "COLD CHAIN OPERATIONS" not in preview_md

        # Figures (embedded pictures + chart/diagrams) extracted to imgs/
        figures = [b for b in doc["blocks"] if b["type"] == "figure"]
        assert len(figures) >= 5, f"Expected >=5 extracted figure blocks, got {len(figures)}"


def test_docx_commenttest_end_to_end_native_with_comments() -> None:
    if not _DOCX_COMMENT.exists():
        print(f"SKIP: {_DOCX_COMMENT} not found")
        return

    with tempfile.TemporaryDirectory() as td:
        res = parse(_DOCX_COMMENT, outputs_root=td, do_enrich=False)
        doc = json.loads(res.unified_json_path.read_text(encoding="utf-8"))
        assert doc["document"]["parser_backend"] == "xml_docx"

        cm_blocks = [b for b in doc["blocks"] if b["type"] == "comment"]
        assert len(cm_blocks) == 15, f"Expected 15 comment threads, got {len(cm_blocks)}"
        formulas = [b for b in doc["blocks"] if b["type"] == "formula"]
        assert len(formulas) == 1, f"Expected 1 oMath formula, got {len(formulas)}"
        tables = [b for b in doc["blocks"] if b["type"] == "table"]
        assert len(tables) == 1, f"Expected 1 table, got {len(tables)}"
        figures = [b for b in doc["blocks"] if b["type"] == "figure"]
        assert len(figures) == 1, f"Expected 1 embedded figure, got {len(figures)}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} docx_native tests passed.")


