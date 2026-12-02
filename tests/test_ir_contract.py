import subprocess
import sys

import pytest
import yaml
from PIL import Image

from src import (
    ALLOWED_ELEMENT_TYPES,
    Diagram,
    DiagramEdge,
    DiagramNode,
    DocumentMetadata,
    Element,
    SourceRef,
    Table,
    TableCell,
    UnifiedDocumentIR,
    validate_ir_contract,
)
from src.consistency import ConsistencyEngine
from src.consistency.normalizer import extract_facts
from src.markdown import ir_to_markdown

_ROUTES = (
    "xml_native",
    "xml_docling",
    "vlm_sangfor",
    "hybrid_xml_vlm",
    "native_fallback",
    "skipped",
)


@pytest.fixture(params=["pdf", "docx", "xlsx", "pptx"])
def representative_ir(request):
    doc_type = request.param
    file = f"synthetic.{doc_type}"
    box = [12.0, 25.0, 85.0, 65.0]
    refs = {
        "pdf": SourceRef(file=file, page=1, bbox=box),
        "docx": SourceRef(file=file, paragraph_idx=2),
        "xlsx": SourceRef(file=file, sheet="仕様"),
        "pptx": SourceRef(file=file, slide=1, page=1, bbox=box, shape_name="Table 3"),
    }
    route = {"pdf": "vlm_sangfor", "docx": "xml_docling"}.get(doc_type, "xml_native")
    kind = {"pdf": "page", "docx": "document", "xlsx": "sheet", "pptx": "slide"}[
        doc_type
    ]
    unit = {
        "route": route,
        "number": 1,
        "width_pt": 100,
        "height_pt": 100,
        "hidden": False,
    }
    units = {f"{kind}s": [unit]} if kind != "document" else {}
    metadata = DocumentMetadata(
        title="仕様: [試験]",
        pages_or_slides=1 if doc_type in ("pdf", "pptx") else None,
        ir_schema_version="1.0",
        language="ja-en",
        routing_unit_kind=kind,
        routing_summary={name: int(name == route) for name in _ROUTES},
        warnings=[],
        **units,
    )
    ref = refs[doc_type]
    title_ref = (
        ref.model_copy(update={"paragraph_idx": 0}) if doc_type == "docx" else ref
    )
    table_ref = (
        ref.model_copy(update={"cell": "AA5:AB6"}) if doc_type == "xlsx" else ref
    )
    return UnifiedDocumentIR(
        doc_id="synthetic",
        doc_type=doc_type,
        source_file=file,
        metadata=metadata,
        elements=[
            Element(
                id="elem_0001",
                type="title",
                reading_order=0,
                text="<仕様>",
                page=ref.page,
                bbox=ref.bbox,
                source_ref=title_ref,
                metadata={"source": route, "heading_level": 1},
            ),
            Element(
                id="elem_0002",
                type="table",
                reading_order=1,
                text="[Table tbl_0001: 2x2]",
                page=ref.page,
                bbox=ref.bbox,
                table_id="tbl_0001",
                source_ref=table_ref,
                metadata={"source": route},
            ),
        ],
        tables=[
            Table(
                id="tbl_0001",
                num_rows=2,
                num_cols=2,
                page=ref.page,
                bbox=ref.bbox,
                source_ref=table_ref,
                metadata={"source": route, "origin_row": 5, "origin_col": 27}
                if doc_type == "xlsx"
                else {"source": route},
                cells=[
                    TableCell(row=0, col=0, text="Parameter", is_header=True),
                    TableCell(row=0, col=1, text="Value", is_header=True),
                    TableCell(row=1, col=0, text="Supply Voltage"),
                    TableCell(row=1, col=1, text="220 V"),
                ],
                html="<table><thead><tr><th>Parameter</th><th>Value</th></tr></thead>"
                "<tbody><tr><td>Supply Voltage</td><td>220 V</td></tr></tbody></table>",
            )
        ],
    )


def test_phase_zero_contract_and_markdown(representative_ir):
    ir = representative_ir
    assert len(ALLOWED_ELEMENT_TYPES) == 17
    assert validate_ir_contract(ir) is ir
    serialized = ir.model_dump_json()
    restored = UnifiedDocumentIR.model_validate_json(serialized)
    assert validate_ir_contract(restored).model_dump_json() == serialized

    _, frontmatter, body = ir_to_markdown(restored).split("---\n", 2)
    assert yaml.safe_load(frontmatter) == {
        "doc_id": "synthetic",
        "title": "仕様: [試験]",
        "source_file": ir.source_file,
        "language": "ja-en",
        "pages": 1,
    }
    assert "# ＜仕様＞" in body
    assert "| Parameter | Value |\n| --- | --- |\n| Supply Voltage | 220 V |" in body
    assert (
        "<!-- pages: 1 -->" in body
        if ir.doc_type in ("pdf", "pptx")
        else "<!--" not in body
    )
    assert "<!--" not in ir_to_markdown(ir, include_meta=False)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("type", "paragraph", "unknown Element.type"),
        ("id", "elem_0002", "duplicate ID"),
        ("source_ref", None, "expected a source reference"),
        ("reading_order", 2, "reading_order"),
        ("bbox", [5.0, 3.0, 2.0, 10.0], "inverted bbox"),
    ],
)
def test_contract_rejects_invalid_element(representative_ir, field, value, message):
    setattr(representative_ir.elements[0], field, value)
    with pytest.raises(ValueError, match=message):
        validate_ir_contract(representative_ir)


def test_contract_rejects_missing_format_locator(representative_ir):
    ir = representative_ir
    locator = {
        "pdf": "page",
        "docx": "paragraph_idx",
        "xlsx": "sheet",
        "pptx": "slide",
    }[ir.doc_type]
    setattr(ir.elements[0].source_ref, locator, None)
    with pytest.raises(ValueError, match="requires"):
        validate_ir_contract(ir)


def test_contract_rejects_noncanonical_route_counts_and_warnings(representative_ir):
    ir = representative_ir
    summary = ir.metadata.routing_summary
    original = summary["skipped"]
    summary["skipped"] = -1
    with pytest.raises(ValueError, match="route count"):
        validate_ir_contract(ir)
    summary["skipped"] = original
    ir.metadata.warnings.append(
        {"code": "unreadable_page", "message": "missing fields"}
    )
    with pytest.raises(ValueError, match="warning fields"):
        validate_ir_contract(ir)
    ir.metadata.warnings[0].update(severity="warning", unit="page:1", element_id=None)
    assert validate_ir_contract(ir) is ir


def test_contract_rejects_empty_invalid_and_overlapping_tables(representative_ir):
    ir = representative_ir
    table = ir.tables[0]
    original_html = table.html
    table.html = "<table><tr><td colspan=0>x</td></tr></table>"
    with pytest.raises(ValueError, match="invalid HTML colspan"):
        validate_ir_contract(ir)
    table.html = original_html
    table.cells[0].row = -1
    with pytest.raises(ValueError, match="0-based cell span"):
        validate_ir_contract(ir)
    table.cells[0].row = 0
    table.cells[0].rowspan = 2
    table.cells[0].is_merged = True
    with pytest.raises(ValueError, match="overlapping origin cells"):
        validate_ir_contract(ir)
    table.cells[0].rowspan = 1
    table.cells[0].is_merged = False
    ir.elements.pop()
    with pytest.raises(ValueError, match="one element per table"):
        validate_ir_contract(ir)


def test_contract_rendered_and_native_sources(representative_ir):
    ir = representative_ir
    item = ir.elements[0]
    if ir.doc_type == "pdf":
        item.bbox = [0.0, 0.0, 101.0, 80.0]
        with pytest.raises(ValueError, match="outside the rendered page"):
            validate_ir_contract(ir)
    elif ir.doc_type == "docx":
        item.metadata.update(source="vlm_sangfor", rendered_from_office=True)
        with pytest.raises(ValueError, match="requires page and bbox"):
            validate_ir_contract(ir)
    elif ir.doc_type == "xlsx":
        item.metadata["source"] = "vlm_sangfor"
        with pytest.raises(ValueError, match="requires page and bbox"):
            validate_ir_contract(ir)
    else:
        item.bbox = [-2.123456, 0, 50, 50]
        assert validate_ir_contract(ir) is ir
        item.metadata["source"] = "vlm_sangfor"
        with pytest.raises(ValueError, match="negative bbox"):
            validate_ir_contract(ir)


@pytest.mark.parametrize("representative_ir", ["xlsx"], indirect=True)
def test_non_a1_table_requires_matching_excel_origin(representative_ir):
    table = representative_ir.tables[0]
    table.metadata.pop("origin_row")
    with pytest.raises(ValueError, match="offset table requires"):
        validate_ir_contract(representative_ir)
    table.metadata["origin_row"] = 6
    with pytest.raises(ValueError, match="does not match table origin"):
        validate_ir_contract(representative_ir)


@pytest.mark.parametrize("representative_ir", ["pdf"], indirect=True)
def test_complex_table_keeps_group_for_later_rows(representative_ir):
    table = representative_ir.tables[0]
    table.num_rows = 3
    table.cells[2].rowspan = 2
    table.cells[2].is_merged = True
    table.cells.append(TableCell(row=2, col=1, text="221 V", header_path=["Value"]))
    table.html = (
        "<table><tr><th>Parameter</th><th>Value</th></tr>"
        '<tr><td rowspan="2">Supply Voltage</td><td>220 V</td></tr><tr><td>221 V</td></tr></table>'
    )
    assert validate_ir_contract(representative_ir) is representative_ir
    markdown = ir_to_markdown(representative_ir)
    assert "- Supply Voltage | 220 V\n- Value | Supply Voltage | 221 V" in markdown


def test_markdown_contract_for_media_provenance_and_merged_cells(
    representative_ir, tmp_path
):
    ir = representative_ir
    table = ir.tables[0]
    table.cells.pop(0)
    table.cells[0].col = 0
    table.cells[0].colspan = 2
    table.cells[0].is_merged = True
    table.html = '<table><tr><th colspan="2">Value</th></tr><tr><td>Supply Voltage</td><td>↑</td></tr></table>'
    table.cells[-1].text = "↑"
    table.cells[-1].header_path = ["電気", "定格"]
    table.cells[-1].metadata["resolved_text"] = "２２０ Ｖ"
    table.metadata["asset_path"] = "assets/synthetic_p001_tbl01.png"
    ref = ir.elements[0].source_ref
    ir.elements[0].metadata.update(printed_page="14", section_ids=["JAU02022"])
    for kind, text, extra in (
        ("callout", "警告\n電 源を切る", {"callout_kind": "警告"}),
        ("list_item", "0.8mm", {}),
        ("list_item", "2.確認", {}),
        ("text", "日本\n語 technical\ntext ㎠ $x^{２}$", {}),
        (
            "figure",
            "操作図",
            {
                "asset_path": "assets/synthetic_p001_fig01.png",
                "inline_labels": ["電源"],
            },
        ),
        ("page_footer", "running footer", {"is_running_furniture": True}),
    ):
        index = len(ir.elements)
        ir.elements.append(
            Element(
                id=f"elem_{index + 1:04d}",
                type=kind,
                text=text,
                reading_order=index,
                page=ref.page,
                bbox=ref.bbox,
                source_ref=ref,
                metadata={"source": ir.elements[0].metadata["source"], **extra},
            )
        )
    ir.diagrams.append(
        Diagram(
            id="diag_0001",
            source_ref=ref,
            bbox=ref.bbox,
            page=ref.page,
            nodes=[DiagramNode(id="node_0001"), DiagramNode(id="node_0002")],
            edges=[DiagramEdge(src="node_0001", dst="node_0002")],
        )
    )
    assert validate_ir_contract(ir) is ir

    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("synthetic_p001_fig01.png", "synthetic_p001_tbl01.png"):
        Image.new("RGB", (8, 8), "white").save(assets / name, dpi=(200, 200))
    markdown = ir_to_markdown(ir, asset_root=tmp_path)
    assert "- 電気 | 定格 | Supply Voltage | 220 V" in markdown
    assert "↑" not in markdown and table.cells[-1].text == "↑"
    assert "![表](assets/synthetic_p001_tbl01.png)" in markdown
    assert "![図: 操作図 / 電源](assets/synthetic_p001_fig01.png)" in markdown
    assert "> **警告**\n>\n> 電源を切る" in markdown
    assert "- 0.8mm" in markdown and "2. 確認" in markdown
    assert "日本語 technical text cm2 $x^{２}$" in markdown
    assert "printed_pages: 14 | section_ids: JAU02022 -->" in markdown
    assert "running footer" not in markdown
    assert "running footer" in ir_to_markdown(ir, include_furniture=True)

    orphan = assets / "copy.png"
    orphan.write_bytes((assets / "synthetic_p001_fig01.png").read_bytes())
    with pytest.raises(ValueError, match="unreferenced.*copy.png"):
        ir_to_markdown(ir, asset_root=tmp_path)
    (assets / "synthetic_p001_fig01.png").unlink()
    with pytest.raises(ValueError, match="missing.*fig01.png"):
        ir_to_markdown(ir, asset_root=tmp_path)


def test_markdown_cli_no_meta(representative_ir, tmp_path):
    input_path = tmp_path / "document.json"
    output_path = tmp_path / "document.md"
    input_path.write_text(representative_ir.model_dump_json(), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "src.markdown",
            str(input_path),
            "-o",
            str(output_path),
            "--no-meta",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not result.stderr
    assert output_path.read_text(encoding="utf-8") == ir_to_markdown(
        representative_ir, include_meta=False
    )


def test_normalizer_deprecated_repeated_rows_and_offset(representative_ir):
    ir = representative_ir
    table = ir.tables[0]
    active = extract_facts(ir)
    assert len(active) == 1
    assert active[0].evidence.cell == ("AB6" if ir.doc_type == "xlsx" else None)

    inactive_rows = [
        TableCell(row=2, col=0, text="Supply Voltage"),
        TableCell(row=2, col=1, text="110 V"),
        TableCell(row=3, col=0, text="Supply Voltage"),
        TableCell(row=3, col=1, text="230 V", metadata={"deprecated": True}),
    ]
    table.num_rows = 4
    table.cells.extend(inactive_rows)
    table.metadata["repeated_header_rows"] = [2]
    ir.tables.append(
        table.model_copy(update={"id": "tbl_0002", "metadata": {"deprecated": True}})
    )
    ir.diagrams.append(
        Diagram(
            id="diag_0001",
            metadata={
                "deprecated": True,
                "series": [{"title": "Supply Voltage", "val_ref": "S!B2"}],
            },
        )
    )

    assert extract_facts(ir) == active
    other = UnifiedDocumentIR(
        doc_id="other",
        doc_type="docx",
        elements=[
            Element(
                id="elem_0001",
                type="text",
                reading_order=0,
                text="Supply Voltage: 220 V",
            ),
        ],
    )
    assert ConsistencyEngine().analyze([ir, other]) == []


@pytest.mark.parametrize("representative_ir", ["xlsx"], indirect=True)
def test_table_and_diagram_inherit_vlm_source_from_anchor(representative_ir):
    ir = representative_ir
    table = ir.tables[0]
    table.metadata.pop("source")
    rendered = {"page": 1, "bbox": [1.0, 1.0, 2.0, 2.0]}
    ir.elements[1].metadata["source"] = "vlm_sangfor"
    ir.elements[1].source_ref = ir.elements[1].source_ref.model_copy(update=rendered)
    with pytest.raises(ValueError, match="tbl_0001.source_ref: rendered XLSX"):
        validate_ir_contract(ir)
    table.metadata["source"] = "xml_native"
    with pytest.raises(ValueError, match="does not match its anchor"):
        validate_ir_contract(ir)

    ir.elements[1].metadata["source"] = "xml_native"
    ir.elements[0].metadata["diagram_id"] = "diag_0001"
    ir.elements[0].metadata["source"] = "vlm_sangfor"
    ir.elements[0].source_ref = ir.elements[0].source_ref.model_copy(update=rendered)
    ir.diagrams.append(
        Diagram(id="diag_0001", source_ref=SourceRef(file=ir.source_file, sheet="仕様"))
    )
    with pytest.raises(ValueError, match="diag_0001.source_ref: rendered XLSX"):
        validate_ir_contract(ir)


@pytest.mark.parametrize("representative_ir", ["pdf"], indirect=True)
def test_pdf_vector_graph_can_have_a_sangfor_figure_anchor(representative_ir):
    ir = representative_ir
    ref = ir.elements[0].source_ref
    ir.elements.append(
        Element(
            id="elem_0003",
            type="figure",
            reading_order=2,
            page=ref.page,
            bbox=ref.bbox,
            source_ref=ref,
            metadata={"source": "vlm_sangfor", "diagram_id": "diag_0001"},
        )
    )
    diagram = Diagram(
        id="diag_0001",
        page=ref.page,
        bbox=ref.bbox,
        source_ref=ref,
        metadata={"source": "vector_graph"},
    )
    ir.diagrams.append(diagram)

    assert validate_ir_contract(ir) is ir
    assert diagram.metadata["source"] == "vector_graph"

    diagram.source_ref = ref.model_copy(update={"page": None})
    with pytest.raises(ValueError, match="diag_0001.source_ref: PDF requires page"):
        validate_ir_contract(ir)

    diagram.source_ref = ref
    diagram.metadata["source"] = "xml_native"
    with pytest.raises(ValueError, match="does not match its anchor"):
        validate_ir_contract(ir)

    diagram.metadata["source"] = "vector_graph"
    ir.elements[-1].metadata["source"] = "text_layer"
    assert validate_ir_contract(ir) is ir


def test_markdown_skips_deprecated_content(representative_ir):
    ir = representative_ir
    table = ir.tables[0]
    table.cells[-1].metadata["deprecated"] = True
    ref = ir.elements[0].source_ref
    ir.elements.append(
        Element(
            id="elem_0003",
            type="text",
            reading_order=2,
            text="旧規定は100Vとする",
            page=ref.page,
            bbox=ref.bbox,
            source_ref=ref,
            metadata={
                "source": ir.elements[0].metadata["source"],
                "deprecated": True,
                "deprecated_reason": "tracked_deletion",
            },
        )
    )
    assert validate_ir_contract(ir) is ir
    markdown = ir_to_markdown(ir)
    assert "旧規定" not in markdown
    assert "| Supply Voltage |  |" in markdown and "220 V" not in markdown

    table.metadata["deprecated"] = True
    assert "Supply Voltage" not in ir_to_markdown(ir)


def test_markdown_keeps_list_markers_and_tolerates_unvalidated_metadata():
    ir = UnifiedDocumentIR(
        doc_id="memo",
        doc_type="docx",
        elements=[
            Element(
                id="elem_0001",
                type="list_item",
                reading_order=0,
                text="目的",
                metadata={"list_marker": "第1条"},
            ),
            Element(
                id="elem_0002",
                type="list_item",
                reading_order=1,
                text="適用",
                metadata={"list_marker": "ア"},
            ),
            Element(
                id="elem_0003",
                type="list_item",
                reading_order=2,
                text="範囲",
                metadata={"list_marker": "•"},
            ),
            Element(
                id="elem_0004",
                type="list_item",
                reading_order=3,
                text="期限",
                metadata={"list_marker": "2."},
            ),
            Element(id="elem_0005", type="callout", reading_order=4, text="電源を切る"),
            Element(
                id="elem_0006",
                type="section_header",
                reading_order=5,
                text="概要",
                metadata={"heading_level": "2"},
            ),
            Element(
                id="elem_0007",
                type="figure",
                reading_order=6,
                text="図",
                metadata={"inline_labels": None},
            ),
        ],
    )
    markdown = ir_to_markdown(ir)
    for line in (
        "- 第1条 目的",
        "- ア 適用",
        "- 範囲",
        "2. 期限",
        "> 電源を切る",
        "# 概要",
    ):
        assert line in markdown


def test_normalizer_reads_rows_under_merged_row_key(representative_ir):
    ir = representative_ir
    table = ir.tables[0]
    table.num_rows = 3
    table.cells[2].rowspan = 2
    table.cells[2].is_merged = True
    table.cells.append(TableCell(row=2, col=1, text="221 V"))
    values = sorted(fact.raw_value for fact in extract_facts(ir))
    assert values == ["220 V", "221 V"]
