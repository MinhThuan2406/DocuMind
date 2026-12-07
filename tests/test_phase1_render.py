from __future__ import annotations

import io
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.drawing.image import Image as SheetImage
from PIL import Image
from pptx import Presentation

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src import DocumentMetadata, UnifiedDocumentIR, validate_ir_contract
from src.adapters import env_check, render
from src.adapters.ooxml import NS, xml_part, xpath
from src.adapters.routing import RoutingPlan, RoutingUnit, plan_routes

ROOT = Path(__file__).resolve().parents[1]


def _converted_pdf(command, *, cwd, page_count):
    pdf = PdfBuilder()
    for index in range(page_count):
        pdf.new_page(width=144, height=72).insert_text((15, 30), str(index + 1))
    pdf.save(cwd / Path(command[-1]).with_suffix(".pdf").name)
    return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture
def deck_with_hidden_middle(tmp_path):
    deck = Presentation(ROOT / "parsers/fixtures/pptx/hidden_slide.pptx")
    deck.slides.add_slide(deck.slide_layouts[6])
    source = tmp_path / "hidden-middle.pptx"
    deck.save(source)
    return source


def test_pptx_render_keeps_original_slide_numbers_and_png_dimensions(
    monkeypatch, deck_with_hidden_middle
):
    fixture = deck_with_hidden_middle
    original = fixture.read_bytes()
    monkeypatch.setattr(render, "find_soffice", lambda _: "soffice")

    def convert(command, *, cwd, timeout, **kwargs):
        assert timeout == 60 and "--headless" in command
        assert any(arg.startswith("-env:UserInstallation=file:") for arg in command)
        with ZipFile(command[-1]) as package:
            presentation = xml_part(package, "ppt/presentation.xml")
            assert len(xpath(presentation, "./p:sldIdLst/p:sldId")) == 2
        return _converted_pdf(command, cwd=cwd, page_count=2)

    monkeypatch.setattr(render.subprocess, "run", convert)
    pages = render.render_office(fixture)
    assert fixture.read_bytes() == original
    assert [(page.local_page, page.slide) for page in pages] == [(1, 1), (2, 3)]
    assert [(page.source_ref().page, page.source_ref().slide) for page in pages] == [
        (1, 1),
        (3, 3),
    ]
    assert pages[1].source_ref([0, 0, 72, 44]).bbox == [0, 0, 72, 44]
    with Image.open(io.BytesIO(pages[0].png)) as image:
        assert image.mode == "RGB" and image.size == (400, 200)
        assert image.info["dpi"] == pytest.approx((200, 200), abs=0.01)
    with pytest.raises(ValueError, match="outside the rendered page"):
        pages[0].source_ref([-1, 0, 72, 44])


def test_xlsx_render_isolates_printed_sheet_preserving_drawings_and_source(
    tmp_path, monkeypatch
):
    source = tmp_path / "Workbook.xlsx"
    workbook = Workbook()
    workbook.active.title = "Reference"
    workbook.active["A1"] = 42
    form = workbook.create_sheet("対象")
    form["A1"] = "='Reference'!A1"
    form.page_setup.orientation = form.ORIENTATION_LANDSCAPE
    image = io.BytesIO()
    Image.new("RGB", (20, 20)).save(image, format="PNG")
    image.seek(0)
    form.add_image(SheetImage(image), "B2")
    workbook.save(source)
    original = source.read_bytes()
    monkeypatch.setattr(render, "find_soffice", lambda _: "soffice")

    def convert(command, *, cwd, timeout, **kwargs):
        assert timeout == 180
        with ZipFile(command[-1]) as package:
            settings = xml_part(package, "xl/workbook.xml")
            only_visible = xpath(settings, "./x:sheets/x:sheet[@state='visible']/@name")
            assert only_visible == ["対象"]
            sheet = xml_part(package, "xl/worksheets/sheet2.xml")
            assert xpath(sheet, "./x:pageSetup/@orientation") == ["landscape"]
            assert xpath(sheet, "./x:pageSetup/@fitToWidth") == ["1"]
            assert xpath(sheet, "./x:pageSetup/@fitToHeight") == ["0"]
            assert xpath(sheet, "./x:sheetPr/x:pageSetUpPr/@fitToPage") == ["1"]
            assert xpath(sheet, "./x:sheetData/x:row/x:c/x:f/text()") == [
                "'Reference'!A1"
            ]
            assert "xl/drawings/drawing1.xml" in package.namelist()
            assert any(name.startswith("xl/media/") for name in package.namelist())
        return _converted_pdf(command, cwd=cwd, page_count=2)

    monkeypatch.setattr(render.subprocess, "run", convert)
    pages = render.render_office(source, sheet="対象", page_count_hint=51)
    assert source.read_bytes() == original
    assert [(page.source_ref().sheet, page.source_ref().page) for page in pages] == [
        ("対象", 1),
        ("対象", 2),
    ]


def test_xlsx_chartsheet_render_keeps_chart_part_and_selects_the_sheet(
    tmp_path, monkeypatch
):
    source = tmp_path / "Charts.xlsx"
    workbook = Workbook()
    workbook.active.title = "Data"
    for row in range(1, 4):
        workbook.active[f"A{row}"] = row
    chart = BarChart()
    chart.add_data(Reference(workbook.active, min_col=1, min_row=1, max_row=3))
    workbook.create_chartsheet("グラフ").add_chart(chart)
    workbook.save(source)
    monkeypatch.setattr(render, "find_soffice", lambda _: "soffice")

    def convert(command, *, cwd, timeout, **kwargs):
        with ZipFile(command[-1]) as package:
            settings = xml_part(package, "xl/workbook.xml")
            assert xpath(settings, "./x:sheets/x:sheet[@state='visible']/@name") == [
                "グラフ"
            ]
            assert xpath(settings, "./x:bookViews/x:workbookView/@activeTab") == ["1"]
            assert any(name.startswith("xl/charts/") for name in package.namelist())
        return _converted_pdf(command, cwd=cwd, page_count=1)

    monkeypatch.setattr(render.subprocess, "run", convert)
    pages = render.render_office(source, sheet="グラフ")
    assert [(page.sheet, page.local_page) for page in pages] == [("グラフ", 1)]


def _docx_package(path):
    with ZipFile(path, "w") as package:
        package.writestr("[Content_Types].xml", "<Types/>")
        package.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>',
        )
    return path


def test_docx_render_retries_once_and_updates_page_metadata(tmp_path, monkeypatch):
    source = _docx_package(tmp_path / "source.docx")
    plan = RoutingPlan(
        "docx",
        "document",
        (RoutingUnit(1, "vlm", ("nested_table_broken_grid",)),),
    )
    monkeypatch.setattr(render, "find_soffice", lambda _: "soffice")
    calls = []

    def convert(command, *, cwd, timeout, **kwargs):
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        return _converted_pdf(command, cwd=cwd, page_count=2)

    monkeypatch.setattr(render.subprocess, "run", convert)
    expanded, pages = render.render_routed_office_unit(source, plan, 1)
    assert calls == [60, 60]
    assert expanded.unit_kind == "page"
    assert expanded.metadata()["routing_summary"]["vlm"] == 2
    assert [page.source_ref().model_dump(exclude_none=True) for page in pages] == [
        {"file": source.name, "page": index, "bbox": [0, 0, 144, 72]}
        for index in (1, 2)
    ]
    assert all(unit.width_pt == 144 for unit in expanded.units)


@pytest.mark.parametrize("doc_type", ["docx", "xlsx", "pptx"])
def test_missing_soffice_routes_office_fallback_with_valid_warning_metadata(
    tmp_path, monkeypatch, doc_type
):
    if doc_type == "docx":
        source = tmp_path / "fallback.docx"
        with ZipFile(source, "w") as package:
            package.writestr("[Content_Types].xml", "<Types/>")
            package.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
                ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                '<w:body><w:p><w:r><w:t>XML fallback</w:t></w:r><w:drawing>'
                '<a:stCxn id="1"/><a:endCxn id="2"/><a:stCxn id="3"/>'
                "</w:drawing></w:p></w:body></w:document>",
            )
    elif doc_type == "xlsx":
        workbook = Workbook()
        workbook.active["A1"] = "Data"
        workbook.active.column_dimensions["A"].width = 3
        workbook.active.column_dimensions["B"].width = 3
        for row in range(1, 26):
            workbook.active.merge_cells(
                start_row=row, end_row=row, start_column=1, end_column=2
            )
        source = tmp_path / "fallback.xlsx"
        workbook.save(source)
    else:
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        image = io.BytesIO()
        Image.new("RGB", (200, 150), "white").save(image, format="PNG")
        image.seek(0)
        slide.shapes.add_picture(
            image, 0, 0, width=deck.slide_width, height=deck.slide_height
        )
        source = tmp_path / "fallback.pptx"
        deck.save(source)

    plan = plan_routes(source)
    monkeypatch.setattr(render, "find_soffice", lambda _: None)

    fallback, pages = render.render_routed_office_unit(source, plan, 1)
    assert pages == () and fallback.units[0].route == "native_fallback"
    assert [warning["code"] for warning in fallback.warnings] == [
        "office_render_unavailable",
        "vlm_fallback_used",
    ]
    assert fallback.units[0].select_content(
        ["XML fallback"], visual=["Visual duplicate"]
    ) == ["XML fallback"]
    ir = UnifiedDocumentIR(
        doc_id=source.stem,
        doc_type=doc_type,
        source_file=source.name,
        metadata=DocumentMetadata(
            ir_schema_version="1.0", language="unknown", **fallback.metadata()
        ),
    )
    assert validate_ir_contract(ir) is ir


def test_env_check_reports_each_missing_dependency(monkeypatch):
    def missing(_):
        raise ImportError("missing Docling")

    monkeypatch.setattr(env_check.importlib, "import_module", missing)
    monkeypatch.setattr(env_check, "find_soffice", lambda _: None)
    monkeypatch.setattr(env_check, "_japanese_fonts", list)
    assert [
        (check.name, check.available) for check in env_check.check_environment()
    ] == [
        ("Docling", False),
        ("LibreOffice", False),
        ("Japanese fonts", False),
    ]
    assert [
        (check.name, check.available) for check in env_check.check_environment(vlm=True)
    ][-1] == ("PaddleOCR layout", False)


@pytest.mark.skipif(render.find_soffice() is None, reason="LibreOffice is unavailable")
def test_real_libreoffice_hidden_slide_roundtrip(deck_with_hidden_middle):
    assert [page.slide for page in render.render_office(deck_with_hidden_middle)] == [
        1,
        3,
    ]


@pytest.fixture
def workbook_with_print_areas(tmp_path):
    source = tmp_path / "PrintAreas.xlsx"
    workbook = Workbook()
    for title in ("First", "Target", "Last"):
        sheet = workbook.create_sheet(title)
        sheet["A1"] = f"{title.upper()}_TOKEN"
        sheet.print_area = "A1:B2"
    workbook.remove(workbook["Sheet"])
    workbook.save(source)
    return source


def test_xlsx_render_copy_keeps_only_the_selected_print_area(
    workbook_with_print_areas, tmp_path
):
    target = tmp_path / "copy.xlsx"
    with ZipFile(workbook_with_print_areas) as package:
        render._xlsx_copy(package, target, "Target")
    with ZipFile(target) as package:
        settings = xml_part(package, "xl/workbook.xml")
    assert xpath(
        settings, "./x:definedNames/x:definedName[@name='_xlnm.Print_Area']/@localSheetId"
    ) == ["1"]


@pytest.mark.skipif(render.find_soffice() is None, reason="LibreOffice is unavailable")
def test_real_libreoffice_prints_only_the_requested_sheet(workbook_with_print_areas):
    pages = render.render_office(workbook_with_print_areas, sheet="Target")
    assert [(page.sheet, page.local_page) for page in pages] == [("Target", 1)]


def test_requested_hidden_slide_is_unhidden_in_the_render_copy(
    monkeypatch, deck_with_hidden_middle
):
    monkeypatch.setattr(render, "find_soffice", lambda _: "soffice")

    def convert(command, *, cwd, **kwargs):
        with ZipFile(command[-1]) as package:
            presentation = xml_part(package, "ppt/presentation.xml")
            assert len(xpath(presentation, "./p:sldIdLst/p:sldId")) == 1
            slides = [
                xml_part(package, name)
                for name in package.namelist()
                if name.startswith("ppt/slides/slide") and name.endswith(".xml")
            ]
            assert all(slide.get("show") is None for slide in slides)
        return _converted_pdf(command, cwd=cwd, page_count=1)

    monkeypatch.setattr(render.subprocess, "run", convert)
    pages = render.render_office(deck_with_hidden_middle, slides=(2,))
    assert [(page.slide, page.source_ref().page) for page in pages] == [(2, 2)]


def _hybrid_docx(path, *, smartart):
    namespaces = " ".join(
        f'xmlns:{prefix}="{NS[prefix]}"' for prefix in ("w", "wp", "a", "dgm")
    )
    picture = (
        '<w:drawing><wp:inline><wp:extent cx="1700000" cy="1200000"/>'
        "<a:blip/></wp:inline></w:drawing>"
    )
    diagram = "<w:drawing><dgm:relIds/></w:drawing>" if smartart else ""
    with ZipFile(path, "w") as package:
        package.writestr("[Content_Types].xml", "<Types/>")
        package.writestr(
            "word/document.xml",
            f"<w:document {namespaces}><w:body><w:p><w:r><w:t>XML</w:t>"
            f"{picture}{diagram}</w:r></w:p></w:body></w:document>",
        )
    return path


def test_embedded_pictures_do_not_depend_on_libreoffice(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "find_soffice", lambda _: None)

    def no_render(*args, **kwargs):
        raise AssertionError("Embedded pictures must not trigger rendering")

    monkeypatch.setattr(render.subprocess, "run", no_render)
    pictures = plan_routes(_hybrid_docx(tmp_path / "pictures.docx", smartart=False))
    assert pictures.units[0].delegated_region_ids == ("picture:1",)
    result = render.render_routed_office_unit(tmp_path / "pictures.docx", pictures, 1)
    assert result == (pictures, ())

    mixed_path = _hybrid_docx(tmp_path / "mixed.docx", smartart=True)
    mixed = plan_routes(mixed_path)
    assert mixed.units[0].delegated_region_ids == ("picture:1", "smartart:1")
    fallback, pages = render.render_routed_office_unit(mixed_path, mixed, 1)
    unit = fallback.units[0]
    assert pages == ()
    assert unit.route == "hybrid_xml_vlm"
    assert unit.delegated_region_ids == ("picture:1",)
    assert unit.route_reasons[-1] == "office_render_unavailable"
    assert [warning["code"] for warning in fallback.warnings] == [
        "office_render_unavailable",
        "vlm_fallback_used",
    ]
    ir = UnifiedDocumentIR(
        doc_id=mixed_path.stem,
        doc_type="docx",
        source_file=mixed_path.name,
        metadata=DocumentMetadata(
            ir_schema_version="1.0", language="unknown", **fallback.metadata()
        ),
    )
    assert validate_ir_contract(ir) is ir


def test_xlsx_small_xml_shapes_do_not_require_libreoffice_while_flowchart_preview_does(
    tmp_path, monkeypatch
):
    source = tmp_path / "small_shapes.xlsx"
    with ZipFile(source, "w") as package:
        package.writestr("[Content_Types].xml", "<Types/>")
        package.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{NS["x"]}" xmlns:r="{NS["r"]}">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        package.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{NS["pr"]}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        package.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{NS["x"]}" xmlns:r="{NS["r"]}">'
            '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Data</t></is></c></row></sheetData>'
            '<drawing r:id="rId1"/></worksheet>',
        )
        package.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            f'<Relationships xmlns="{NS["pr"]}">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/>'
            "</Relationships>",
        )
        package.writestr(
            "xl/drawings/drawing1.xml",
            f'<wsDr xmlns="{NS["xdr"]}" xmlns:a="{NS["a"]}">'
            "<twoCellAnchor><sp><txBody><a:p><a:r><a:t>Callout</a:t></a:r></a:p></txBody></sp></twoCellAnchor>"
            "</wsDr>",
        )

    plan = plan_routes(source)
    unit = plan.units[0]
    assert unit.route == "hybrid_xml_vlm"
    assert unit.route_reasons == ("mixed_sheet_drawings",)
    assert unit.delegated_region_ids == ()
    assert not unit.needs_render

    monkeypatch.setattr(render, "find_soffice", lambda _: None)
    assert render.render_routed_office_unit(source, plan, 1) == (plan, ())

    flowchart = RoutingUnit(
        1,
        "hybrid_xml_vlm",
        ("dense_flowchart_preview",),
        delegated_region_ids=("preview:1",),
    )
    assert flowchart.needs_render
