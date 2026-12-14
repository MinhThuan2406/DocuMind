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
from src.adapters import routing
from src.adapters.ooxml import NS, DocumentCorruptedError, DocumentEncryptedError
from src.adapters.routing import (
    RoutingThresholds,
    crop_is_vertical,
    plan_routes,
    select_adapter,
    vertical_block_ratio,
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
        "vlm",
        "vlm",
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


def test_pdf_vertical_text_risk_follows_custom_thresholds(tmp_path, monkeypatch):
    pdf = PdfBuilder()
    pdf.new_page().insert_text((60, 60), "Native text for PDF routing")
    path = pdf.save(tmp_path / "vertical.pdf")
    monkeypatch.setattr(routing, "vertical_text_ratio", lambda _: 0.1)

    default = plan_routes(path).units[0]
    assert not default.profile.vertical_text_risk
    assert "vertical_text_risk" not in default.route_reasons

    strict = plan_routes(
        path, thresholds=RoutingThresholds(pdf_vertical_text_ratio=0.05)
    ).units[0]
    assert strict.profile.vertical_text_risk
    assert strict.route_reasons[-1] == "vertical_text_risk"


def test_pdf_vertical_detection_uses_runs_and_writing_mode():
    def char(x, y, upright=True):
        return {"text": "文", "x0": x, "top": y, "size": 10, "upright": upright}

    assert vertical_text_ratio([char(21, 10 + i * 11) for i in range(4)]) == 1.0
    assert (
        vertical_text_ratio(
            [
                {
                    "text": glyph,
                    "x0": 21,
                    "top": 10 + i * 11,
                    "size": 10,
                    "upright": True,
                }
                for i, glyph in enumerate(("「", "日", "本", "、", "語", "」"))
            ]
        )
        == 1.0
    )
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


def test_vertical_block_ratio_weights_tall_cjk_blocks_by_characters():
    column = ("縦書きの本文です", 20, 160)
    assert vertical_block_ratio([column, ("横書きの本文です", 160, 20)]) == 0.5
    assert vertical_block_ratio([column, ("Narrow English", 20, 160)]) == 8 / 21
    assert vertical_block_ratio([("第一章", 10, 60), ("横書き", 60, 10)]) == 0.0
    assert vertical_block_ratio([]) == 0.0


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
    assert plan_routes(_docx(tmp_path / "plain.docx", content)).units[0].route == "vlm"
    revised = f"<w:ins>{content}</w:ins>"
    tracked = plan_routes(_docx(tmp_path / "tracked.docx", revised)).units[0]
    assert tracked.route == "xml_docling"
    assert tracked.route_reasons == ("track_changes_preserved",)

    tracked_with_media = (
        f"<w:ins>{content}</w:ins>"
        "<w:p><w:r><w:drawing>"
        '<wp:inline><wp:extent cx="1700000" cy="1200000"/><a:blip/></wp:inline>'
        "</w:drawing></w:r></w:p>"
    )
    hybrid_tracked = plan_routes(
        _docx(tmp_path / "tracked_media.docx", tracked_with_media)
    ).units[0]
    assert hybrid_tracked.route == "hybrid_xml_vlm"
    assert hybrid_tracked.route_reasons == (
        "delegated_office_media",
        "track_changes_preserved",
    )
    assert hybrid_tracked.delegated_region_ids == ("picture:1",)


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


def test_xlsx_formulas_take_priority_over_houganshi_routing(tmp_path):
    workbook = Workbook()
    formula_sheet = workbook.active
    formula_sheet.title = "Formula form"
    plain_sheet = workbook.create_sheet("Plain form")
    for sheet in (formula_sheet, plain_sheet):
        sheet.column_dimensions["A"].width = 3
        sheet.column_dimensions["B"].width = 3
        for row in range(1, 26):
            sheet.merge_cells(start_row=row, end_row=row, start_column=1, end_column=2)
    formula_sheet["A1"] = "=SUM(1,2)"
    plain_sheet["A1"] = "Form"
    workbook.save(tmp_path / "form.xlsx")

    plan = plan_routes(tmp_path / "form.xlsx")
    native, visual = plan.units
    assert native.route == "xml_native"
    assert native.route_reasons == ("preserve_excel_formulas",)
    assert native.select_content(["XML formula"], visual=["VLM table"]) == [
        "XML formula"
    ]
    assert visual.route == "vlm"
    assert visual.route_reasons == ("houganshi_grid",)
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


def test_formula_cached_missing_is_reported_once_per_sheet(tmp_path):
    workbook = Workbook()
    workbook.active.title = "Many"
    for row in range(1, 13):
        workbook.active[f"A{row}"] = f"=B{row}*2"
    workbook.create_sheet("One")["A1"] = "=1/0"
    workbook.create_sheet("Clean")["A1"] = "Text"
    workbook.save(tmp_path / "formulas.xlsx")

    warnings = plan_routes(tmp_path / "formulas.xlsx").warnings
    assert [(warning["code"], warning["unit"]) for warning in warnings] == [
        ("formula_cached_missing", "sheet:Many"),
        ("formula_cached_missing", "sheet:One"),
    ]
    assert warnings[0]["message"].startswith("12 Excel formulas")
    assert warnings[0]["message"].endswith("A10 (missing_cached_value) and 2 more")
    assert warnings[1]["message"].endswith(": A1 (missing_cached_value)")


def test_mlit_youshiki_a_sheet_seven_preserves_formulas():
    source = (
        ROOT / "JP_data/xlsx/mlit_kensetsu_youshiki_a/mlit_kensetsu_youshiki_a.xlsx"
    )
    if not source.is_file():
        pytest.skip("Local MLIT workbook is unavailable")

    plan = plan_routes(source)
    sheet = plan.units[6]
    assert sheet.number == 7
    assert sheet.signals["formula_count"] == 29
    assert sheet.signals["avg_col_width_chars"] <= 4.5
    assert sheet.signals["merged_range_count"] >= 25
    assert sheet.route == "xml_native"
    assert sheet.route_reasons == ("preserve_excel_formulas",)
    assert all(
        unit.route == "xml_native"
        for unit in plan.units
        if unit.signals["formula_count"]
    )


def test_xlsx_formula_with_image_chartsheet_and_custom_thresholds(tmp_path):
    workbook = Workbook()
    mixed = workbook.active
    mixed.title = "FormulaWithImage"
    mixed["A1"] = "=SUM(1,2)"
    mixed.add_image(SheetImage(_png()), "C3")
    narrow = workbook.create_sheet("NarrowGrid")
    narrow.column_dimensions["A"].width = 4.0
    narrow.column_dimensions["B"].width = 4.0
    for row in range(1, 26):
        narrow.merge_cells(start_row=row, end_row=row, start_column=1, end_column=2)
    narrow["A1"] = "Cell"
    path = tmp_path / "general.xlsx"
    workbook.save(path)

    plan = plan_routes(path)
    formula_unit, grid_unit = plan.units
    assert formula_unit.route == "hybrid_xml_vlm"
    assert formula_unit.route_reasons == (
        "preserve_excel_formulas",
        "mixed_sheet_drawings",
    )
    assert formula_unit.delegated_region_ids == ("picture:1",)
    assert formula_unit.signals["xml_formulas"][0]["formula"] == "=SUM(1,2)"
    assert grid_unit.route == "vlm"

    relaxed = plan_routes(
        path, thresholds=RoutingThresholds(xlsx_houganshi_min_merges=30)
    )
    assert relaxed.units[1].route == "xml_native"

    chartsheet_path = tmp_path / "chartsheets.xlsx"
    with ZipFile(chartsheet_path, "w") as package:
        package.writestr("[Content_Types].xml", "<Types/>")
        package.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS["x"]}" xmlns:r="{NS["r"]}">'
            "<sheets>"
            '<sheet name="CachedChart" sheetId="1" r:id="rId1"/>'
            '<sheet name="UncachedChart" sheetId="2" r:id="rId2"/>'
            "</sheets></workbook>",
        )
        package.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{NS["pr"]}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chartsheet" Target="chartsheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chartsheet" Target="chartsheets/sheet2.xml"/>'
            "</Relationships>",
        )
        for idx in (1, 2):
            package.writestr(
                f"xl/chartsheets/sheet{idx}.xml",
                f'<chartsheet xmlns="{NS["x"]}" xmlns:r="{NS["r"]}"><drawing r:id="rId1"/></chartsheet>',
            )
            package.writestr(
                f"xl/chartsheets/_rels/sheet{idx}.xml.rels",
                f'<Relationships xmlns="{NS["pr"]}">'
                f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing{idx}.xml"/>'
                "</Relationships>",
            )
            package.writestr(
                f"xl/drawings/drawing{idx}.xml",
                f'<wsDr xmlns="{NS["xdr"]}" xmlns:c="{NS["c"]}" xmlns:r="{NS["r"]}">'
                '<graphicFrame><c:chart r:id="rId1"/></graphicFrame></wsDr>',
            )
            package.writestr(
                f"xl/drawings/_rels/drawing{idx}.xml.rels",
                f'<Relationships xmlns="{NS["pr"]}">'
                f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart{idx}.xml"/>'
                "</Relationships>",
            )
        package.writestr(
            "xl/charts/chart1.xml",
            f'<chartSpace xmlns="{NS["c"]}"><chart><plotArea><barChart>'
            '<ser><val><numRef><numCache><pt idx="0"><v>42</v></pt></numCache></numRef></val></ser>'
            "</barChart></plotArea></chart></chartSpace>",
        )
        package.writestr(
            "xl/charts/chart2.xml",
            f'<chartSpace xmlns="{NS["c"]}"><chart><plotArea><barChart>'
            "<ser><val><numRef><f>Sheet1!A1</f></numRef></val></ser>"
            "</barChart></plotArea></chart></chartSpace>",
        )
    chart_plan = plan_routes(chartsheet_path)
    assert [(u.name, u.route, u.delegated_region_ids) for u in chart_plan.units] == [
        ("CachedChart", "xml_native", ()),
        ("UncachedChart", "hybrid_xml_vlm", ("chart:1",)),
    ]


def test_pptx_synthetic_smartart_and_dense_flowchart_routes(tmp_path):
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE

    deck = Presentation()
    flow = deck.slides.add_slide(deck.slide_layouts[6])
    for index in range(30):
        flow.shapes.add_shape(MSO_SHAPE.RECTANGLE, index * 10000, 0, 50000, 30000)
    for index in range(10):
        flow.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, index * 10000, 30000, index * 10000, 60000
        )
    smart = deck.slides.add_slide(deck.slide_layouts[6])
    smart.shapes.add_textbox(0, 0, 100000, 50000).text = "Diagram"
    file = tmp_path / "synthetic_complex.pptx"
    deck.save(file)

    with ZipFile(file, "r") as src:
        slide2_xml = src.read("ppt/slides/slide2.xml").decode("utf-8")
        patched = slide2_xml.replace(
            "</p:spTree>",
            "<p:graphicFrame>"
            '<p:nvGraphicFramePr><p:cNvPr id="99" name="SmartArt 1"/>'
            "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
            f'<a:graphic><a:graphicData><dgm:relIds xmlns:dgm="{NS["dgm"]}"/></a:graphicData></a:graphic>'
            "</p:graphicFrame></p:spTree>",
        )
        patched_file = tmp_path / "synthetic_complex_patched.pptx"
        with ZipFile(patched_file, "w") as dst:
            for info in src.infolist():
                dst.writestr(
                    info,
                    patched.encode("utf-8")
                    if info.filename == "ppt/slides/slide2.xml"
                    else src.read(info),
                )

    plan = plan_routes(patched_file)
    assert [u.route for u in plan.units] == ["hybrid_xml_vlm", "hybrid_xml_vlm"]
    assert plan.units[0].route_reasons == ("dense_flowchart_preview",)
    assert plan.units[0].delegated_region_ids == ("preview:1",)
    assert plan.units[1].route_reasons == ("delegated_slide_media",)
    assert plan.units[1].delegated_region_ids == ("smartart:1",)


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
        "vlm",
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
    assert all(unit.route == "vlm" for unit in units[1:6])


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


def test_xlsx_cells_without_references_follow_ooxml_positions(tmp_path):
    import re

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Item", "Value"])
    sheet.append(["Total", "=SUM(1,2)"])
    sheet.append(["Note", "=B2*2"])
    referenced = tmp_path / "referenced.xlsx"
    workbook.save(referenced)
    implicit = tmp_path / "implicit.xlsx"
    with ZipFile(referenced) as source, ZipFile(implicit, "w") as target:
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename.startswith("xl/worksheets/sheet"):
                data = re.sub(rb' r="[A-Z]*[0-9]+"', b"", data)
                assert b' r="' not in data
            target.writestr(entry, data)

    expected = plan_routes(referenced).units[0]
    actual = plan_routes(implicit).units[0]
    assert actual == expected
    assert [formula["cell"] for formula in actual.signals["xml_formulas"]] == [
        "B2",
        "B3",
    ]


def test_route_pdf_falls_back_when_pdfminer_raises_on_page(monkeypatch, tmp_path):
    from pdfminer.pdfexceptions import PDFException

    builder = PdfBuilder()
    builder.new_page(200, 200).insert_text((20, 40), "Sample")
    source = builder.save(tmp_path / "malformed.pdf")

    def broken_extract_words(*_args, **_kwargs):
        raise PDFException("missing stream attribute")

    monkeypatch.setattr("pdf._pdf_io.extract_words_raw", broken_extract_words)
    plan = plan_routes(source)
    assert len(plan.units) == 1
    unit = plan.units[0]
    assert unit.route == "vlm"
    assert "pdfminer_fallback" in unit.route_reasons
    assert unit.profile is not None and not unit.profile.can_use_text_layer
