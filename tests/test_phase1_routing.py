from __future__ import annotations

import io
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import Workbook
from openpyxl.drawing.image import Image as SheetImage
from PIL import Image
from pptx import Presentation

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src import (
    BaseDocumentAdapter,
    DocumentMetadata,
    UnifiedDocumentIR,
    validate_ir_contract,
)
from src.adapters.ooxml import NS, DocumentCorruptedError, DocumentEncryptedError
from src.adapters.routing import (
    crop_is_vertical,
    plan_routes,
    select_adapter,
    vertical_text_ratio,
)

ROOT = Path(__file__).resolve().parents[1]
PDF_SAMPLES = (
    "anlp2025_Q7_7",
    "moj_shinkyu_1382148",
    "echonet_lite_part2",
    "rohm_bd9535muv",
    "mod_dsp_d0002",
    "jaxa_jerg_2_310A",
    "nta_shinkyu",
    "toppers_cantp_spec",
    "mod_dsp_y3003",
    "ipa_vehicle_interface_spec",
)


def _docx(path: Path, body: str) -> Path:
    namespaces = " ".join(
        f'xmlns:{prefix}="{NS[prefix]}"' for prefix in ("w", "wp", "a")
    )
    with ZipFile(path, "w") as package:
        package.writestr("[Content_Types].xml", "<Types/>")
        package.writestr(
            "word/document.xml",
            f"<w:document {namespaces}><w:body>{body}</w:body></w:document>",
        )
    return path


def _png() -> io.BytesIO:
    png = io.BytesIO()
    Image.new("RGB", (220, 150), "white").save(png, format="PNG")
    png.seek(0)
    return png


def test_pdf_preflight_blank_vector_and_native_routes(tmp_path):
    pdf = PdfBuilder()
    pdf.new_page()
    pdf.new_page().draw_line((50, 50), (100, 100))
    pdf.new_page().insert_text((60, 60), "Native text for PDF routing", fontsize=6)
    path = pdf.save(tmp_path / "native.pdf")
    plan = plan_routes(path)
    assert [unit.route for unit in plan.units] == [
        "skipped",
        "vlm_sangfor",
        "vlm_sangfor",
    ]
    assert plan.units[1].profile.drawing_count == 1
    assert plan.units[2].profile.median_font_size == 6
    assert plan.units[2].profile.can_use_text_layer

    disabled = plan_routes(path, vlm_enabled=False)
    assert [unit.route for unit in disabled.units] == [
        "skipped",
        "native_fallback",
        "native_fallback",
    ]
    assert [warning["code"] for warning in disabled.warnings] == [
        "vlm_fallback_used"
    ] * 2
    disabled = disabled.with_native_pdf_warnings(
        {
            "warnings": [
                {
                    "page": 3,
                    "code": "table_parse_empty",
                    "reason": "empty grid",
                    "fallback": "native text",
                }
            ],
            "unreadable_pages": [{"page": 2, "reason": "no text layer"}],
        }
    )
    assert [warning["code"] for warning in disabled.warnings[-2:]] == [
        "table_parse_empty",
        "unreadable_page",
    ]
    assert disabled.warnings[-2]["message"] == "empty grid (fallback: native text)"
    assert [
        warning["code"]
        for warning in plan.fallback(2, "vlm_timeout", "timeout").warnings
    ] == ["vlm_timeout", "unreadable_page"]
    assert [
        warning["code"]
        for warning in plan.fallback(3, "vlm_timeout", "timeout").warnings
    ] == ["vlm_timeout", "vlm_fallback_used"]
    ir = UnifiedDocumentIR(
        doc_id=path.stem,
        doc_type="pdf",
        source_file=path.name,
        metadata=DocumentMetadata(
            ir_schema_version="1.0", language="unknown", **disabled.metadata()
        ),
    )
    assert validate_ir_contract(ir) is ir


def test_pdf_vertical_detection_uses_runs_and_writing_mode():
    def char(x, y, upright=True):
        return {"text": "文", "x0": x, "top": y, "size": 10, "upright": upright}

    assert vertical_text_ratio([char(21, 10 + i * 11) for i in range(4)]) == 1.0
    assert vertical_text_ratio([char(21, 10), char(21, 20), char(21, 30)]) == 0.0
    assert (
        vertical_text_ratio(
            [char(x, y) for y in (10, 20, 30, 40) for x in (20, 30, 40)]
        )
        == 0.0
    )
    assert vertical_text_ratio([char(20, 10, False), char(30, 10)]) == 0.5
    assert crop_is_vertical("技術", 20, 50)
    assert not crop_is_vertical("English", 20, 60)


def test_dispatch_validates_format_and_selects_the_registered_adapter(tmp_path):
    class DocxAdapter(BaseDocumentAdapter):
        supported_extensions = (".docx",)

        def parse(self, file_path):
            raise AssertionError(
                "Dispatch should use the registered adapter without parsing"
            )

    file = _docx(tmp_path / "sample.DOCX", "<w:p/>")
    adapter = DocxAdapter()
    assert select_adapter(file, [adapter]) is adapter
    with pytest.raises(ValueError, match="exactly one"):
        select_adapter(file, [adapter, adapter])

    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7\ninvalid PDF")
    with pytest.raises(DocumentCorruptedError):
        plan_routes(bad)
    encrypted = tmp_path / "encrypted.docx"
    encrypted.write_bytes(
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        + "EncryptionInfo EncryptedPackage".encode("utf-16-le")
    )
    with pytest.raises(DocumentEncryptedError):
        plan_routes(encrypted)


def test_docx_full_render_routing_and_track_changes_preservation(tmp_path):
    connector = '<a:stCxn id="1"/><a:endCxn id="2"/><a:stCxn id="3"/>'
    native = "<w:r><w:t>XML_ONLY_TOKEN</w:t></w:r>"
    content = f"<w:p>{native}<w:drawing>{connector}</w:drawing></w:p>"
    assert (
        plan_routes(_docx(tmp_path / "plain.docx", content)).units[0].route
        == "vlm_sangfor"
    )
    revised = f"<w:ins>{content}</w:ins>"
    tracked = plan_routes(_docx(tmp_path / "tracked.docx", revised)).units[0]
    assert tracked.route == "xml_docling"
    assert tracked.route_reasons == ("track_changes_preserved",)


@pytest.mark.parametrize("doc_type", ["docx", "xlsx", "pptx"])
def test_hybrid_only_merges_delegated_visual_content(tmp_path, doc_type):
    file = tmp_path / f"hybrid.{doc_type}"
    if doc_type == "docx":
        _docx(
            file,
            "<w:p><w:r><w:t>XML_ONLY_TOKEN</w:t><w:drawing>"
            '<wp:inline><wp:extent cx="1700000" cy="1200000"/><a:blip/></wp:inline>'
            "</w:drawing></w:r></w:p>",
        )
    elif doc_type == "xlsx":
        workbook = Workbook()
        workbook.active["A1"] = "XML_ONLY_TOKEN"
        workbook.active.add_image(SheetImage(_png()), "C3")
        workbook.save(file)
    else:
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_textbox(
            0, 0, deck.slide_width // 3, deck.slide_height // 5
        ).text = "XML_ONLY_TOKEN"
        slide.shapes.add_picture(
            _png(),
            0,
            deck.slide_height // 2,
            width=deck.slide_width // 2,
            height=deck.slide_height // 3,
        )
        deck.save(file)
    unit = plan_routes(file).units[0]
    assert unit.route == "hybrid_xml_vlm"
    assert len(unit.delegated_region_ids) == 1
    assert unit.select_content(
        ["XML_ONLY_TOKEN"],
        visual=["XML_ONLY_TOKEN", "IMG_ONLY_TOKEN"],
        regions={
            unit.delegated_region_ids[0]: ["IMG_ONLY_TOKEN"],
            "undelegated": ["XML_ONLY_TOKEN"],
        },
    ) == ["XML_ONLY_TOKEN", "IMG_ONLY_TOKEN"]


def test_xlsx_houganshi_retains_formulas_and_cache_warnings(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Form"
    sheet.column_dimensions["A"].width = 3
    sheet.column_dimensions["B"].width = 3
    sheet["A1"] = "=SUM(1,2)"
    for row in range(1, 26):
        sheet.merge_cells(start_row=row, end_row=row, start_column=1, end_column=2)
    workbook.create_sheet("Data")["A1"] = "=2+2"
    workbook.save(tmp_path / "form.xlsx")

    plan = plan_routes(tmp_path / "form.xlsx")
    visual, native = plan.units
    assert visual.route == "vlm_sangfor" and native.route == "xml_native"
    assert visual.select_content(["XML duplicate"], visual=["VLM table"]) == [
        "VLM table"
    ]
    assert plan.metadata()["sheets"][0]["xml_formulas"] == [
        {
            "cell": "A1",
            "formula": "=SUM(1,2)",
            "cached_value": None,
            "error": "missing_cached_value",
        }
    ]
    assert [warning["code"] for warning in plan.warnings] == ["formula_cached_missing"]


def test_pptx_full_page_picture_and_native_slide(tmp_path):
    deck = Presentation()
    scanned = deck.slides.add_slide(deck.slide_layouts[6])
    scanned.shapes.add_picture(
        _png(), 0, 0, width=deck.slide_width, height=deck.slide_height
    )
    native = deck.slides.add_slide(deck.slide_layouts[6])
    native.shapes.add_textbox(
        0, 0, deck.slide_width // 2, deck.slide_height // 2
    ).text = "Ordinary slide"
    deck.slides.add_slide(deck.slide_layouts[6])
    file = tmp_path / "pictures.pptx"
    deck.save(file)
    assert [unit.route for unit in plan_routes(file).units] == [
        "vlm_sangfor",
        "xml_native",
        "skipped",
    ]


def test_route_determinism_on_repo_samples():
    data = ROOT / "JP_data"
    office = [
        path
        for ext in ("docx", "xlsx", "pptx")
        for path in sorted((data / ext).glob(f"*/*.{ext}"))
    ]
    pdf = [data / "pdf" / file / f"{file}.pdf" for file in PDF_SAMPLES]
    if len(office) < 20 or not all(path.is_file() for path in pdf):
        pytest.skip("Local JP_data samples are unavailable")
    for path in [*office, *pdf]:
        plan = plan_routes(path)
        assert plan == plan_routes(path), path.name
        assert sum(plan.metadata()["routing_summary"].values()) == len(plan.units), (
            path.name
        )
    layout = (
        data / "xlsx/soumu_juki_v61_chouhyou_layout/soumu_juki_v61_chouhyou_layout.xlsx"
    )
    units = plan_routes(layout).units
    assert units[0].route == "xml_native" and units[0].signals["formula_count"] == 175
    assert all(unit.route == "vlm_sangfor" for unit in units[1:6])


def test_pptx_fixture_and_flowchart_routes():
    fixtures = ROOT / "parsers/fixtures/pptx"
    for path in sorted(fixtures.glob("*.pptx")):
        assert all(
            unit.route in {"xml_native", "skipped"} for unit in plan_routes(path).units
        ), path.name
    path = (
        ROOT / "JP_data/pptx/soumu_juki_v61_gyoumu_flow/soumu_juki_v61_gyoumu_flow.pptx"
    )
    if not path.is_file():
        pytest.skip("Local JP_data samples are unavailable")
    for unit in plan_routes(path).units:
        if unit.signals["shape_count"] >= 40 and unit.signals["connector_count"] >= 10:
            assert unit.route == "hybrid_xml_vlm"
