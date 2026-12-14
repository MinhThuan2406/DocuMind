from xml.etree import ElementTree as ET

from backend.parsing.parser.docx_native import _extract_paragraph_info
from backend.parsing.parser.unify import _docling_table_to_html_md, from_paddle
from backend.parsing.post_processing.pdf_text_verify import _accept_readback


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
    assert _accept_readback("6. 检验", "6. 結論", "heading") == "6. 結論"
    assert _accept_readback("6. 检验", "7. 結論", "heading") is None
