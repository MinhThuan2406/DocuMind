from xml.etree import ElementTree as ET

from backend.parsing.parser.docx_native import _extract_docx_table_payload, _extract_paragraph_info
from backend.parsing.parser.unify import _docling_table_to_html_md, from_paddle
from backend.parsing.post_processing.pdf_text_verify import _accept_readback
from backend.parsing.post_processing.render.table import _HTMLTableParser, render_table
from backend.parsing.pre_processing.normalize import convert_image_to_pdf


def test_docx_preserves_internal_whitespace():
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    p = ET.fromstring(f'<w:p xmlns:w="{ns}"><w:r><w:t>W01  Intake</w:t></w:r></w:p>')
    assert _extract_paragraph_info(p)["text"] == "W01  Intake"


def test_sheet_cell_line_break_survives_html_and_markdown():
    cell = dict(text="Item\nPeriod", start_row_offset_idx=0, end_row_offset_idx=1,
                start_col_offset_idx=0, end_col_offset_idx=1, column_header=True)
    rendered, markdown, _ = _docling_table_to_html_md({"data": {"table_cells": [cell]}})
    assert "<th>Item<br/>Period</th>" in rendered
    assert "Item<br/>Period" in markdown


def _paddle_block(i, label, content, bbox):
    return dict(block_id=i, block_order=i, block_label=label, block_content=content, block_bbox=bbox)


def test_pdf_choices_are_not_footer_footnotes():
    text = _paddle_block(1, "text", "Choose one answer.", [10, 730, 420, 750])
    choices = [
        _paddle_block(i + 2, "text", f"({letter}) choice", [15, 804 + i * 25, 190, 820 + i * 25])
        for i, letter in enumerate("abcd")
    ]
    out = from_paddle([dict(width=800, height=1000, parsing_res_list=[text, *choices])])
    assert [b["type"] for b in out["blocks"]] == ["paragraph"] * 5


def test_pdf_overlap_prefix_dedup_and_footer_order():
    raw = [
        _paddle_block(1, "footer", "Copyright", [10, 950, 230, 970]),
        _paddle_block(2, "text", "Correspondence", [420, 800, 530, 823]),
        _paddle_block(3, "text", "Correspondence\nContact information", [418, 807, 700, 877]),
        _paddle_block(4, "text", "Correspondence", [19, 26, 175, 48]),
    ]
    blocks = from_paddle([dict(width=800, height=1000, parsing_res_list=raw)])["blocks"]
    assert [b["text"] for b in blocks] == ["Correspondence\nContact information", "Correspondence", "Copyright"]


def test_pdf_crop_verification_requires_exact_bullet_body_and_preserves_numbers():
    assert _accept_readback("- Wireframes", "• Wireframes", "paragraph") == "• Wireframes"
    assert _accept_readback("Mockups", "• Mockups", "paragraph") == "• Mockups"
    assert _accept_readback("Mockups", "• Mock ups", "paragraph") is None
    assert _accept_readback("6. 检验", "6. 結論", "heading", confirmation="6. 結論") == "6. 結論"
    assert _accept_readback("6. 检验", "7. 結論", "heading") is None


def test_convert_image_to_pdf_ignores_invalid_low_dpi(tmp_path):
    import pymupdf
    from PIL import Image

    img_path = tmp_path / "low_dpi.tiff"
    pdf_path = tmp_path / "low_dpi.pdf"
    Image.new("RGB", (820, 1307), "white").save(img_path, format="TIFF", dpi=(1, 1))
    convert_image_to_pdf(img_path, pdf_path)
    with pymupdf.open(pdf_path) as doc:
        rect = doc[0].rect
    assert rect.width < 1000 and rect.height < 1500


def test_docx_nested_table_preserved_in_html_and_preview():
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    outer = ET.fromstring(
        f'<w:tbl xmlns:w="{ns}">'
        '<w:tr><w:tc><w:p><w:r><w:t>Outer</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Evidence</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>Row1</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:tbl>'
        '<w:tr><w:tc><w:p><w:r><w:t>Time</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>State</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>08:55</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>RETEST</w:t></w:r></w:p></w:tc></w:tr>'
        '</w:tbl></w:tc></w:tr></w:tbl>'
    )
    payload, _ = _extract_docx_table_payload(outer)
    assert payload["html"].lower().count("<table") == 2
    assert "<table>" in render_table(payload, None, "preview")
    parser = _HTMLTableParser()
    parser.feed(payload["html"])
    assert len(parser.rows) == 2
    assert len(parser.rows[1]) == 2
    assert "08:55" in parser.rows[1][1]["text"] and "RETEST" in parser.rows[1][1]["text"]


def test_recover_interrupted_jobs_marks_processing_as_error(tmp_path, monkeypatch):
    import json
    from backend import main as api_main

    reg_path = tmp_path / "_registry.json"
    reg_path.write_text(
        json.dumps({
            "stuck": {"doc_id": "stuck", "status": "processing", "stage": "core", "logs": []},
            "ok": {"doc_id": "ok", "status": "done", "stage": "done", "logs": []},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_main, "REGISTRY_PATH", reg_path)
    api_main._recover_interrupted_jobs()
    updated = json.loads(reg_path.read_text(encoding="utf-8"))
    assert updated["stuck"]["status"] == "error"
    assert updated["stuck"]["stage"] == "error"
    assert updated["ok"]["status"] == "done"


def test_csv_preserves_quoted_crlf_line_separator(tmp_path):
    from openpyxl import load_workbook
    from backend.parsing.pre_processing.normalize import convert_delimited_to_xlsx

    csv_path = tmp_path / "quoted.csv"
    xlsx_path = tmp_path / "quoted.xlsx"
    csv_path.write_bytes(b'A,B\r\n1,"First line\r\nSecond line"\r\n')
    convert_delimited_to_xlsx(csv_path, xlsx_path)
    wb = load_workbook(xlsx_path, rich_text=True)
    try:
        assert wb.active["B2"].value == "First line\r\nSecond line"
    finally:
        wb.close()


def test_txt_restore_preserves_comment_note_and_ascii_diagram(tmp_path):
    from backend.parsing.parser.markup_source import restore_txt_linebreaks

    src = tmp_path / "sample.md"
    src.write_text(
        "Title\n=====\n[COMMENT] C1\n[NOTE] N1\n\n"
        "1. ASCII Diagram\n"
        "   +---+   +---+\n"
        "   | A |-->| B |\n"
        "   +---+   +---+\n",
        encoding="utf-8",
    )
    doc = {
        "blocks": [
            {"type": "heading", "text": "Title"},
            {"type": "paragraph", "text": "[COMMENT] C1 [NOTE] N1"},
            {"type": "list", "payload": {"items": [{"text": "ASCII Diagram +---+   +---+ | A |-->| B | +---+   +---+", "level": 0}]}},
        ]
    }
    assert restore_txt_linebreaks(doc, src) == 2
    assert doc["blocks"][1]["text"] == "[COMMENT] C1\n[NOTE] N1"
    assert "+---+   +---+\n   | A |-->| B |\n   +---+   +---+" in doc["blocks"][2]["payload"]["items"][0]["text"]


def test_xlsx_hyperlink_rendered_safely_in_html(tmp_path):
    from openpyxl import Workbook
    from backend.parsing.parser.xlsx_native import native_xlsx_blocks

    wb = Workbook()
    ws = wb.active
    ws["A1"] = "diagram.png"
    ws["A1"].hyperlink = "smoke_ink_diagram.png"
    ws["A2"] = "unsafe"
    ws["A2"].hyperlink = "javascript:alert(1)"
    xlsx_path = tmp_path / "links.xlsx"
    wb.save(xlsx_path)

    blocks = native_xlsx_blocks(xlsx_path, {})[ws.title]
    table_html = next(b for b in blocks if b["type"] == "table")["payload"]["html"]
    assert '<a href="smoke_ink_diagram.png">diagram.png</a>' in table_html
    assert "javascript:" not in table_html


def test_pptx_math_preserves_unicode_subscripts_in_latex():
    from backend.parsing.parser.pptx_native import _extract_math_text

    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    node = ET.fromstring(
        f'<m:oMath xmlns:m="{m_ns}">'
        '<m:r><m:t>ΔT = </m:t></m:r>'
        '<m:f><m:num><m:r><m:t>𝑇₁ − 𝑇₂</m:t></m:r></m:num><m:den><m:r><m:t>2</m:t></m:r></m:den></m:f>'
        '</m:oMath>'
    )
    latex = _extract_math_text(node, latex=True)
    assert latex == r"\Delta T = \frac{T_{1} - T_{2}}{2}"


def test_resolve_external_image_asset_blocks_traversal_and_copies_sibling(tmp_path):
    from backend.parsing.parser.ooxml_comments import resolve_external_image_asset

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    (src_dir / "diag.png").write_bytes(b"PNGDATA")
    (tmp_path / "secret.png").write_bytes(b"SECRET")

    rel = resolve_external_image_asset(src_dir, "diag.png", out_dir, "docx_ext", 1)
    assert rel == "imgs/docx_ext_0001.png"
    assert (out_dir / rel).read_bytes() == b"PNGDATA"
    assert resolve_external_image_asset(src_dir, "../secret.png", out_dir, "docx_ext", 2) == ""
    assert resolve_external_image_asset(src_dir, "https://example.com/a.png", out_dir, "docx_ext", 3) == ""


def test_raster_cjk_readback_requires_confirmation_and_similarity():
    from backend.parsing.post_processing.pdf_text_verify import _accept_raster_cjk_readback

    orig = "ポンティン支援：2025年期数 2020年は4,200円で最"
    fixed = "オンライン支援：2015年開始、2020年は4,200件と最多。"
    assert _accept_raster_cjk_readback(orig, fixed, confirmation=fixed) == fixed
    assert _accept_raster_cjk_readback(orig, fixed, confirmation="別の文章") is None
    assert _accept_raster_cjk_readback(orig, "全く関係ないテキスト", confirmation="全く関係ないテキスト") is None


def test_pptx_native_connector_diagram_synthesizes_exact_edges():
    from backend.parsing.parser.pptx_native import _RawItem, _build_native_diagram_enrichment

    members = [
        _RawItem(kind="shape", shape_id="10", bbox_pt=(0, 0, 100, 40), orig_bbox_pt=(0, 0, 100, 40), off_canvas=False, z_order=1, rot_deg=0.0, text="Intake"),
        _RawItem(kind="shape", shape_id="11", bbox_pt=(150, 0, 250, 40), orig_bbox_pt=(150, 0, 250, 40), off_canvas=False, z_order=2, rot_deg=0.0, text="Audit"),
        _RawItem(kind="connector", shape_id="20", bbox_pt=(100, 20, 150, 20), orig_bbox_pt=(100, 20, 150, 20), off_canvas=False, z_order=3, rot_deg=0.0, st_cxn_id="10", end_cxn_id="11"),
    ]
    enr = _build_native_diagram_enrichment(members)
    assert enr is not None
    assert enr["image_type"] == "diagram_json"
    nodes = {n["id"]: n["label"] for n in enr["diagram_json"]["nodes"]}
    edges = [(nodes[e["source"]], nodes[e["target"]]) for e in enr["diagram_json"]["edges"]]
    assert edges == [("Intake", "Audit")]
    assert enr["diagram_mermaid"]

