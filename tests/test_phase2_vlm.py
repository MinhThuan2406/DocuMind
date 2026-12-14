from __future__ import annotations

import base64
import io
import json
from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from pdf.models import DiagramEdge, DiagramGroup, DiagramNode, ExtractedDiagram
from pdf.test_router import _make_rotated_cropped_pdf
from research.phase2_benchmark import (
    BenchmarkPage,
    BenchmarkResult,
    ImageBenchmarkHarness,
    _reference,
    load_pages,
)
from src.adapters import pdf as pdf_adapter
from src.adapters import sangfor
from src.adapters.pdf import PdfAdapter, render_page_image
from src.adapters.routing import PdfPreflightProfile
from src.adapters.sangfor import (
    SangforVlmRunner,
    VlmBlock,
    VlmConfig,
    VlmError,
    repetition_detected,
)
from src.adapters.vlm_content import (
    format_chart_table,
    has_unmapped_glyph,
    normalize_list,
    normalize_text,
    parse_latex,
    parse_table,
    resolve_ditto,
)
from src.markdown import ir_to_markdown
from src.models import UnifiedDocumentIR, validate_ir_contract

ROOT = Path(__file__).resolve().parents[1]


def _tag(label, box, tail=""):
    coords = " ".join(map(str, box))
    return f"<|box_start|>{coords}<|box_end|><|ref_start|>{label}<|ref_end|><|rotate_up|>{tail}"


def _pdf(tmp_path, *texts):
    builder = PdfBuilder()
    for text in texts:
        page = builder.new_page(200, 200)
        if text:
            page.insert_text((20, 35), text, fontsize=14, bold=True)
    return builder.save(tmp_path / "sample.pdf")


@pytest.fixture
def mock_runner():
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("mineru_vl_utils.mineru_client")

    def create(handler, **config):
        def complete(request):
            assert request.url.path == "/v1/chat/completions"
            payload = json.loads(request.content)
            assert payload["skip_special_tokens"] is False
            image_url, prompt = payload["messages"][-1]["content"]
            image_data = base64.b64decode(image_url["image_url"]["url"].split(",")[1])
            with Image.open(io.BytesIO(image_data)) as image:
                text, finish = handler(prompt["text"].strip(), image, payload)
            if isinstance(text, int):
                return httpx.Response(text)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": text}, "finish_reason": finish}]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(complete))
        return SangforVlmRunner(
            VlmConfig("http://mock.local/v1", crop_batch_size=1, **config),
            client=client,
        )

    return create


def test_html_recovery_keeps_spans_header_path_math_and_ditto():
    source = (
        '<table style="color:red"><thead><tr><th rowspan="2">ID<th colspan="2">入力'
        r"<tr><th>値<th>式</thead><tbody><tr><td>A<td>３㎠<td>\(Ｆ_{x}\)"
        '<tr><td>B<td>同上<td>同左<tr><td>C<td>〃<td><math alttext="Ｖ^2"><mi>V</mi></math>'
        "<tr><td>D<td>↑<td><style>hidden</style><script>hidden</script><td>"
    )
    table = parse_table(source)
    assert table is not None
    assert (table.num_rows, table.num_cols) == (6, 4)
    cells = {(cell.row, cell.col): cell for cell in table.cells}
    assert cells[0, 0].rowspan == 2 and cells[0, 1].colspan == 2
    assert cells[1, 1].is_header and cells[2, 1].header_path == ["入力", "値"]
    assert cells[2, 1].text == "3cm2"
    assert cells[2, 2].text == "$Ｆ_{x}$"
    assert cells[4, 2].text == "$Ｖ^2$"
    assert cells[5, 2].text == ""
    assert "style" not in table.html and "hidden" not in table.html
    assert "<thead>" in table.html and "<tbody>" in table.html
    resolve_ditto(table)
    for location in ((3, 1), (3, 2), (4, 1), (5, 1)):
        assert cells[location].metadata["resolved_text"] == "3cm2"
    assert cells[3, 1].text == "同上"
    assert parse_table("<table><tr><td> </table>") is None
    assert parse_table("unstructured") is None
    assert (
        "| --- |" in parse_table("<table><tr><th>Label<tr><td>Value</table>").markdown
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("日 本\n語 ＡＢＣ − ㎠ ㎤", "日本語 ABC - cm2 cm3"),
        (
            "recon-\nstruction and CAN-\nFD and ISO-\n26262",
            "reconstruction and CAN-FD and ISO-26262",
        ),
        (r"回路 $Ａ_{１}$ ＡＢＣ \(Ｆ_{１}\)", r"回路 $Ａ_{１}$ ABC \(Ｆ_{１}\)"),
        ("line one\n line two", "line one line two"),
    ],
)
def test_text_normalization(raw, expected):
    assert normalize_text(raw) == expected
    assert normalize_text("  ｆ(１)\r\n\t  ", code=True) == "  ｆ(１)\n\t  "
    assert normalize_list("0.8mm") == "0.8mm"
    assert normalize_list("1.内容") == "1. 内容"
    assert normalize_list("●項目") == "- 項目"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\[ \frac{a}{b} \]", r"\frac{a}{b}"),
        (r"$$\left\{x\right\}$$", r"\left\{x\right\}"),
        ("$$$$", None),
        (r"\frac{broken", None),
        ("}{", None),
    ],
)
def test_formula_validation(raw, expected):
    assert parse_latex(raw) == expected


def test_repetition_detection_ignores_empty_valid_table():
    assert repetition_detected("prefix漢字縦書文章" + "同じ文です。" * 4)
    assert repetition_detected("ID213\n" * 5)
    assert repetition_detected("short", "length")
    assert repetition_detected("<tr><td>datum</td></tr>" * 5, table=True)
    assert repetition_detected("<fcel>datum<nl>" * 5, table=True)
    assert not repetition_detected("<tr><td></td><td></td></tr>" * 200, table=True)
    assert not repetition_detected(
        "<tr><td>distinct cell</td><td>a</td></tr>", table=True
    )


def test_table_accepts_otsl_response_from_sangfor():
    pytest.importorskip("mineru_vl_utils.post_process.otsl2html")
    source = r"<otsl><fcel>項目<lcel><nl><fcel>式<fcel>\(Ｆ_{x}\)<nl></otsl><|im_end|>"
    table = parse_table(source)
    assert table is not None
    assert (table.num_rows, table.num_cols) == (2, 2)
    assert table.cells[0].colspan == 2 and table.cells[0].is_merged
    assert table.cells[-1].text == "$Ｆ_{x}$"


def test_http_layout_crop_sizes_limits_and_retry(mock_runner, monkeypatch):
    backoff = []
    monkeypatch.setattr(sangfor, "sleep", backoff.append)
    requests = []

    def respond(prompt, image, payload):
        requests.append(
            (prompt, image.size, payload["repetition_penalty"], payload["max_tokens"])
        )
        if prompt == "Layout Detection:":
            if len(requests) == 1:
                return 503, None
            return _tag("text", (-5, 200, 1005, 220)) + _tag(
                "table", (0.1, 0.4, 0.9, 0.8)
            ), "stop"
        if prompt == "Text Recognition:":
            return (
                "abcdef" * 5 if payload["repetition_penalty"] == 1.02 else "recovered"
            ), "stop"
        return "<table><tr><td>value</table>", "stop"

    with Image.new("RGBA", (400, 400), (0, 0, 0, 0)) as image:
        blocks = mock_runner(respond).parse_page_image(image, (200.0, 200.0))

    assert backoff == [2]
    assert requests[0][1:] == ((1036, 1036), 1.0, 2048)
    assert requests[2][1][1] == 64
    assert requests[2][2:] == (1.02, 256)
    assert requests[3][2] == 1.08
    assert requests[4][2:] == (1.02, 4096)
    assert blocks[0] == VlmBlock("text", (0.0, 40.0, 200.0, 44.0), "recovered", 0.80)
    assert blocks[1].bbox == (20.0, 80.0, 180.0, 160.0)


def test_vertical_columns_retry_right_to_left_and_safe_truncation(mock_runner):
    previous = {"columns": 0, "text": 0}
    profile = PdfPreflightProfile(
        "raster", 0, 1.0, False, (), False, 0, None, None, True
    )

    def respond(prompt, image, payload):
        if prompt == "Layout Detection:":
            return _tag("text", (0, 100, 1000, 900)), "stop"
        previous["text"] += 1
        if previous["text"] <= 3:
            return "これは日本語。" * 6, "stop"
        previous["columns"] += 1
        x, y = image.width // 2, image.height // 2
        return ("右列" if image.getpixel((x, y))[2] > 0 else "左列"), "stop"

    with Image.new("RGB", (60, 200), "black") as image:
        image.paste("blue", (30, 0, 60, 200))
        blocks = mock_runner(respond).parse_page_image(image, (30.0, 100.0), profile)

    assert previous["columns"] == 2
    assert blocks[0].text == "右列左列"
    assert blocks[0].warnings == ("vertical_text_risk",)

    def repeats(prompt, _image, _payload):
        if prompt == "Layout Detection:":
            return _tag("text", (0, 0, 1000, 1000)), "stop"
        return "Read first. " + "abcdef" * 5, "stop"

    with Image.new("RGB", (300, 300)) as image:
        block = mock_runner(repeats).parse_page_image(image, (100.0, 100.0))[0]
    assert block.text == "Read first. abcdef"
    assert block.warnings == ("vlm_repetition_truncated",) and block.confidence == 0.45


def test_page_batch_preserves_input_order_and_isolates_errors(mock_runner):
    def respond(prompt, image, _payload):
        red = image.getpixel((0, 0))[0]
        if prompt == "Layout Detection:":
            if red == 128:
                return "incomplete", "length"
            return _tag("text", (100, 100, 900, 900)), "stop"
        return f"value {red}", "stop"

    images = [Image.new("RGB", (100, 100), (red, 0, 0)) for red in (0, 128, 255)]
    try:
        results = mock_runner(respond, layout_batch_size=3).parse_page_images(
            [(im, (50, 50)) for im in images]
        )
    finally:
        for image in images:
            image.close()
    assert results[0][0].text == "value 0"
    assert isinstance(results[1], VlmError)
    assert results[2][0].text == "value 255"


def test_pdf_mock_end_to_end_canonical_ir_assets_crosscheck_and_diagrams(
    tmp_path, mock_runner, monkeypatch
):
    source = _pdf(tmp_path, "Native title", None)
    graph = ExtractedDiagram(
        (12, 120, 182, 160),
        "flowchart",
        (
            DiagramNode("n1", "rect", "Start", (16, 128, 53, 145)),
            DiagramNode("n2", "rect", "End", (100, 128, 150, 145)),
        ),
        (
            DiagramEdge("e1", "n1", "n2", "directed", "solid"),
            DiagramEdge("e2", "n1", None, "unknown", "solid"),
        ),
        (DiagramGroup("g1", "flow", (12, 120, 182, 160)),),
        confidence=0.85,
    )

    def diagrams(_page, boxes, **_kwargs):
        assert boxes == [(12.0, 120.0, 182.0, 160.0)]
        return [graph]

    monkeypatch.setattr(pdf_adapter, "extract_diagrams_on_page", diagrams)
    text_values = iter(("wrong heading", "Figure caption", "(cid:251)"))
    table_values = iter(
        ("<table><tr><th>K<th>V<tr><td>A<td>3</table>", "<table><tr><td></table>")
    )
    formula_values = iter((r"\[a_{x}\]", r"\frac{"))
    boxes = [
        ("title", (50, 80, 950, 245)),
        ("table", (50, 300, 950, 450)),
        ("equation", (100, 460, 400, 500)),
        ("equation", (500, 460, 800, 500)),
        ("table", (100, 510, 400, 550)),
        ("image", (60, 600, 910, 800)),
        ("image_caption", (100, 805, 800, 860)),
        ("text", (100, 870, 800, 885)),
    ]

    def respond(prompt, _image, _payload):
        return {
            "Layout Detection:": lambda: "".join(
                _tag(kind, box) for kind, box in boxes
            ),
            "Text Recognition:": text_values.__next__,
            "Table Recognition:": table_values.__next__,
            "Formula Recognition:": formula_values.__next__,
        }[prompt](), "stop"

    ir = PdfAdapter(mock_runner(respond), asset_dir=tmp_path / "assets").parse(source)
    assert (
        validate_ir_contract(
            UnifiedDocumentIR.model_validate_json(ir.model_dump_json())
        )
        == ir
    )
    assert ir.metadata.pages[1]["route"] == "skipped"
    assert ir.elements[0].text == "Native title"
    assert ir.elements[0].metadata["vlm_raw_text"] == "wrong heading"
    assert ir.elements[0].metadata["font_size"] == 14
    assert ir.elements[0].metadata["bold"]
    assert ir.elements[2].metadata["latex"] == "a_{x}"
    assert ir.elements[5].metadata["caption_id"] == ir.elements[6].id
    assert ir.tables[0].cells[-1].text == "3"
    assert ir.diagrams[0].edges[0].dst == "n2"
    assert ir.diagrams[0].metadata["dangling_edges"][0]["id"] == "e2"
    assert ir.diagrams[0].cropped_image == ir.elements[5].metadata["asset_path"]

    warning_codes = {warning["code"] for warning in ir.metadata.warnings}
    assert {
        "formula_parse_empty",
        "table_parse_empty",
        "unmapped_glyph_pua",
        "vlm_text_layer_mismatch",
        "low_confidence",
    } <= warning_codes
    assets = [
        (element.bbox, element.metadata["asset_path"])
        for element in ir.elements
        if "asset_path" in element.metadata
    ]
    assets.append((ir.tables[0].bbox, ir.tables[0].metadata["asset_path"]))
    assert len(assets) == len(list((tmp_path / "assets").glob("*.png"))) == 4
    for bbox, relative in assets:
        with Image.open(tmp_path / relative) as image:
            assert image.info["dpi"][0] >= 200
            assert image.width / ((bbox[2] - bbox[0]) / 72) >= 195
            image.verify()
    assert "Figure caption" in ir_to_markdown(ir, asset_root=tmp_path)


def test_continued_table_headers_and_paragraph_source_refs(tmp_path):
    source = _pdf(tmp_path, "p1", "p2", "p3", "p4")
    table = "<table><thead><tr><th>Key<th>Value</thead><tr><td>A<td>10</table>"
    plans = iter(
        [
            [
                VlmBlock("text", (20, 2, 180, 10), "Shared header 1"),
                VlmBlock("table", (10, 90, 180, 180), table),
            ],
            [
                VlmBlock("text", (20, 2, 180, 10), "Shared header 2"),
                VlmBlock("table_caption", (10, 12, 180, 24), "(続き)"),
                VlmBlock("table", (10, 25, 180, 85), table),
                VlmBlock("text", (10, 122, 180, 158), "first line"),
            ],
            [
                VlmBlock("text", (20, 2, 180, 10), "Shared header 3"),
                VlmBlock("text", (10, 42, 180, 58), "next line."),
                VlmBlock("list", (10, 65, 180, 85), "・操作"),
                VlmBlock("text", (10, 98, 180, 109), "警告：危険"),
            ],
            [
                VlmBlock("text", (20, 2, 180, 10), "Shared header 4"),
                VlmBlock("page_number", (70, 185, 115, 196), "4"),
            ],
        ]
    )

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return next(plans)

    ir = PdfAdapter(Runner(), extract_diagrams=False).parse(source)
    assert ir.tables[1].metadata["continuation_of"] == ir.tables[0].id
    assert ir.tables[1].metadata["repeated_header_rows"] == [0]
    assert (
        len([element for element in ir.elements if element.type == "page_header"]) == 4
    )
    paragraph = next(
        element for element in ir.elements if element.text == "first line next line."
    )
    assert paragraph.metadata["continued_on_pages"] == [3]
    assert paragraph.metadata["continuation_sources"][0]["page"] == 3
    assert ir.metadata.pages[3]["printed_page"] == 4
    assert any(
        element.type == "list_item" and element.text == "- 操作"
        for element in ir.elements
    )
    assert any(
        element.type == "callout" and element.metadata["callout_kind"] == "警告"
        for element in ir.elements
    )


@pytest.mark.parametrize(
    ("status", "cause"), [(502, "vlm_error"), (None, "vlm_timeout")]
)
def test_vlm_failure_falls_back_to_text_or_unreadable_placeholder(
    tmp_path, mock_runner, monkeypatch, status, cause
):
    native = _pdf(tmp_path, "Native reading")
    image = Image.new("RGB", (15, 15), "black")
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    builder = PdfBuilder()
    builder.new_page(200, 200).insert_image((10, 10, 190, 190), stream=raw.getvalue())
    scan = builder.save(tmp_path / "scan.pdf")
    backoff = []
    monkeypatch.setattr(sangfor, "sleep", backoff.append)

    def unavailable(_prompt, _image, _payload):
        if status is None:
            raise pytest.importorskip("httpx").ReadTimeout("test timeout")
        return status, None

    assets = tmp_path / "assets"
    adapter = PdfAdapter(mock_runner(unavailable), asset_dir=assets)
    native_ir, scan_ir = [adapter.parse(path) for path in (native, scan)]
    assert backoff == [2, 5, 2, 5]
    assert native_ir.elements[0].text == "Native reading"
    assert native_ir.elements[0].metadata["source"] == "text_layer"
    assert native_ir.metadata.pages[0]["route"] == "native_fallback"
    assert {warning["code"] for warning in native_ir.metadata.warnings} >= {
        cause,
        "vlm_fallback_used",
    }
    assert scan_ir.elements[0].text == "" and scan_ir.elements[0].confidence == 0
    assert not list(assets.glob("*.png"))
    assert scan_ir.metadata.pages[0]["route_reasons"][-1] == cause
    assert {warning["code"] for warning in scan_ir.metadata.warnings} >= {
        "unreadable_page",
        cause,
    }


def test_scanned_page_flags_vertical_text_from_block_shapes(tmp_path, mock_runner):
    raw = io.BytesIO()
    Image.new("RGB", (60, 60), "white").save(raw, format="PNG")
    builder = PdfBuilder()
    builder.new_page(200, 200).insert_image((0, 0, 200, 200), stream=raw.getvalue())
    scan = builder.save(tmp_path / "scan.pdf")
    column = _tag("text", (100, 100, 200, 900))
    turned = _tag("text", (300, 100, 400, 900)).replace("rotate_up", "rotate_right")

    def respond(layout):
        def handler(prompt, image, _payload):
            if prompt == "Layout Detection:":
                return layout, "stop"
            tall = image.height > image.width
            return ("縦書きの本文です" if tall else "横書きの本文です"), "stop"

        return handler

    flagged = PdfAdapter(mock_runner(respond(column + turned))).parse(scan)
    rotated = PdfAdapter(mock_runner(respond(turned))).parse(scan)

    assert flagged.metadata.pages[0]["vertical_text_ratio"] == 0.5
    assert {
        (warning["code"], warning["unit"], warning["element_id"])
        for warning in flagged.metadata.warnings
    } == {("vertical_text_risk", "page:1", None)}
    assert rotated.metadata.pages[0]["vertical_text_ratio"] == 0.0
    assert not rotated.metadata.warnings


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_cropbox_and_asset_geometry(tmp_path, angle):
    source = tmp_path / "rotated.pdf"
    source.write_bytes(_make_rotated_cropped_pdf(angle, (30, 70, 350, 510)))

    class Runner:
        def parse_page_image(self, image, size, *_args, **_kwargs):
            assert size == ((440.0, 320.0) if angle in (90, 270) else (320.0, 440.0))
            assert image.mode == "RGB" and image.width > size[0] * 2.7
            assert image.getpixel((0, 0)) == (255, 255, 255)
            return [VlmBlock("image", (0.0, 10.0, 50.0, 100.0))]

    ir = PdfAdapter(
        Runner(), extract_diagrams=False, asset_dir=tmp_path / "assets"
    ).parse(source)
    assert ir.elements[0].source_ref.bbox == [0.0, 10.0, 50.0, 100.0]
    assert ir.metadata.pages[0]["width_pt"] == (440.0 if angle in (90, 270) else 320.0)


def test_render_dpi_scales_for_tiny_fonts_and_caps_large_pages(tmp_path):
    builder = PdfBuilder()
    builder.new_page(700, 450).insert_text((10, 10), "small", fontsize=5)
    builder.new_page(1800, 900).insert_text((10, 10), "large", fontsize=12)
    source = builder.save(tmp_path / "sizes.pdf")
    profile = PdfPreflightProfile("native", 1, 0, False, (), False, 0, 5, 0)
    with pdfium.PdfDocument(source) as document:
        for index in range(2):
            with closing(document[index]) as page:
                image, _, dpi = render_page_image(page, profile if index == 0 else None)
                with image:
                    assert max(image.size) <= 3500
                    assert dpi == pytest.approx(300 if index == 0 else 140)


def test_real_golden_pdf_asset_smoke_with_mock_layout(tmp_path):
    source = ROOT / "JP_data/label/20025VC1/20025VC1.pdf"
    if not source.exists():
        pytest.skip("Local Japanese golden PDF is unavailable")
    sample = tmp_path / source.name
    with pdfium.PdfDocument(source) as original, pdfium.PdfDocument.new() as document:
        document.import_pages(original, [3, 45])
        document.save(sample)

    class Runner:
        def parse_page_image(self, _image, size, *_args, **_kwargs):
            width, height = size
            return [
                VlmBlock(
                    "figure", (0.1 * width, 0.1 * height, 0.8 * width, 0.5 * height)
                ),
                VlmBlock(
                    "table",
                    (0.2 * width, 0.55 * height, 0.8 * width, 0.9 * height),
                    "<table><tr><td>表</table>",
                ),
            ]

    ir = PdfAdapter(
        Runner(), extract_diagrams=False, asset_dir=tmp_path / "assets"
    ).parse(sample)
    assert len(ir.tables) == 2
    assert ir_to_markdown(ir, asset_root=tmp_path).count("![") == 4
    for path in (tmp_path / "assets").glob("*.png"):
        with Image.open(path) as image:
            assert image.info["dpi"][0] >= 200
            image.verify()


@pytest.mark.parametrize(
    ("name", "index"),
    [
        ("moj_shinkyu_1382148", 0),
        ("nta_shinkyu", 0),
        ("yamaha_2024BMG3", 2),
    ],
)
def test_real_japanese_rotated_pages(tmp_path, name, index):
    source = ROOT / "JP_data" / "pdf" / name / f"{name}.pdf"
    if not source.exists():
        pytest.skip("Local Japanese PDF is unavailable")
    sample = tmp_path / source.name
    with pdfium.PdfDocument(source) as original, pdfium.PdfDocument.new() as subset:
        subset.import_pages(original, [index])
        subset.save(sample)

    class Runner:
        def parse_page_image(self, image, size, preflight, **_kwargs):
            assert preflight.has_rotation
            assert image.width / image.height == pytest.approx(
                size[0] / size[1], rel=0.005
            )
            return [VlmBlock("figure", (0.0, 0.0, *size))]

    ir = PdfAdapter(Runner(), extract_diagrams=False).parse(sample)
    page = ir.metadata.pages[0]
    assert ir.elements[0].bbox[2] == pytest.approx(page["width_pt"], abs=1e-6)
    assert ir.elements[0].bbox[3] == pytest.approx(page["height_pt"], abs=1e-6)


@pytest.mark.parametrize(
    ("name", "index"), [("yamaha_20065STL", 3), ("jaxa_jerg_2_211B", 39)]
)
def test_glyph_warnings_on_japanese_pdf_fallback(tmp_path, name, index):
    source = ROOT / "JP_data" / "pdf" / name / f"{name}.pdf"
    if not source.exists():
        pytest.skip("Local Japanese PDF is unavailable")
    sample = tmp_path / source.name
    with pdfium.PdfDocument(source) as original, pdfium.PdfDocument.new() as subset:
        subset.import_pages(original, [index])
        subset.save(sample)

    ir = PdfAdapter(extract_diagrams=False).parse(sample)
    flagged = {
        warning["element_id"]
        for warning in ir.metadata.warnings
        if warning["code"] == "unmapped_glyph_pua"
    }
    assert {
        element.id for element in ir.elements if has_unmapped_glyph(element.text)
    } == flagged


def test_benchmark_scores_images_and_counts_failures(tmp_path):
    sample = tmp_path / "sample.png"
    with Image.new("RGB", (250, 250), "white") as image:
        image.save(sample)
    markup = "<table><tbody><tr><td>1</td></tr></tbody></table>"
    annotation = tmp_path / "labels.json"
    annotation.write_text(
        json.dumps(
            [
                {
                    "page_info": {
                        "image_path": filename,
                        "width": 250,
                        "height": 250,
                        "page_attribute": {
                            "language": "japanese",
                            "subset": "book_vertical",
                        },
                    },
                    "layout_dets": [
                        {
                            "category_type": "text_block",
                            "order": 0,
                            "text": "日本語",
                            "poly": [10, 10, 100, 10, 100, 60],
                        },
                        {
                            "category_type": "table",
                            "order": 1,
                            "html": markup,
                            "poly": [10, 80, 100, 80, 100, 200],
                        },
                    ],
                }
                for filename in ("sample.png", "missing.png")
            ]
        ),
        encoding="utf-8",
    )
    pages = list(load_pages(annotation, tmp_path, language="japanese", vertical=True))

    def predict(images):
        assert len(images) == 1
        return [list(pages[0].blocks)]

    cache = tmp_path / "predictions"
    result = ImageBenchmarkHarness(predict, predictions_dir=cache).run(pages)
    assert result["pages"] == 2 and result["failed_pages"] == 1
    assert result["matched_blocks"] == 2 and result["target_blocks"] == 4
    assert result["micro_cer"] == result["teds_all"] == 0.5
    assert result["kendall_tau_matched"] is None
    assert result["layout_f1_50"] == pytest.approx(2 / 3)
    assert result["subsets"]["vertical"]["failed_pages"] == 1

    def no_inference(_images):
        pytest.fail("Completed predictions should be replayed from disk")

    replay = ImageBenchmarkHarness(no_inference, predictions_dir=cache).run(pages)
    assert replay["fresh_pages"] == 0
    assert replay["inference_wall_seconds"] == result["inference_wall_seconds"]
    assert replay["layout_map_50_95"] == result["layout_map_50_95"]


def test_benchmark_matches_content_past_empty_containers():
    formula = (0.0, 0.0, 100.0, 40.0)
    page = BenchmarkPage(
        Path("page.png"),
        (200.0, 200.0),
        (VlmBlock("equation_isolated", formula, "x^2"),),
    )
    result = BenchmarkResult()
    result.score(
        page,
        [
            VlmBlock("equation_block", formula, ""),
            VlmBlock("equation", (2.0, 2.0, 98.0, 38.0), "$x^2$"),
        ],
    )
    metrics = result.metrics()
    assert metrics["formula_match"] == 1.0
    assert metrics["layout_precision_50"] == 0.5


def test_benchmark_leaves_unordered_blocks_out_of_reading_order(tmp_path):
    def det(label, order, text, top):
        poly = [10, top, 200, top, 200, top + 30, 10, top + 30]
        return {"category_type": label, "order": order, "text": text, "poly": poly}

    annotation = tmp_path / "labels.json"
    annotation.write_text(
        json.dumps(
            [
                {
                    "page_info": {
                        "image_path": "page.png",
                        "width": 300,
                        "height": 300,
                        "page_attribute": {"language": "english"},
                    },
                    "layout_dets": [
                        det("page_footnote", None, "Footnote", 250),
                        det("title", 1, "Title", 10),
                        det("text_block", 2, "Body", 60),
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    (page,) = load_pages(annotation, tmp_path, language="english", vertical=False)
    assert [block.label for block in page.blocks][-1] == "page_footnote"
    assert page.ordered_blocks == 2

    result = BenchmarkResult()
    result.score(page, list(page.blocks))
    metrics = result.metrics()
    assert metrics["kendall_tau_matched"] == 1.0
    assert metrics["reading_order_block_match"] == 1.0
    assert metrics["micro_cer"] == 0.0


def test_reference_benchmark_preserves_proxy_path(monkeypatch):
    mineru = pytest.importorskip("mineru_vl_utils")
    options = {}

    def fake_client(_backend, **kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setattr(mineru, "MinerUClient", fake_client)
    _reference(VlmConfig("https://proxy.example/notebook/proxy/8001"))
    assert options["server_url"] == "https://proxy.example/notebook/proxy/8001/v1"


def _cropped_pdf(path: Path) -> Path:
    content = b"BT /F1 14 Tf 100 400 Td (CroppedText) Tj ET\n"
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 400 600] "
            b"/CropBox [50 100 350 500] /Resources << /Font << /F1 4 0 R >> >> "
            b"/Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(content)} >> stream\n".encode()
        + content
        + b"endstream endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(buf)
    return path


def test_cropped_pdf_normalizes_native_crosscheck_and_diagrams(tmp_path, monkeypatch):
    source = _cropped_pdf(tmp_path / "cropped.pdf")
    native_ir = PdfAdapter(extract_diagrams=False).parse(source)
    assert native_ir.elements[0].bbox[0] == pytest.approx(50.0, abs=1.0)
    assert native_ir.elements[0].bbox[1] == pytest.approx(89.0, abs=2.0)

    seen_boxes = []
    graph = ExtractedDiagram(
        (60.0, 220.0, 200.0, 320.0),
        "flowchart",
        (
            DiagramNode("n1", "rect", "A", (70.0, 230.0, 110.0, 260.0)),
            DiagramNode("n2", "rect", "B", (140.0, 230.0, 190.0, 260.0)),
        ),
        (
            DiagramEdge(
                "e1",
                "n1",
                "n2",
                "directed",
                "solid",
                waypoints=((110.0, 245.0), (140.0, 245.0)),
            ),
        ),
        (DiagramGroup("g1", "flow", (60.0, 220.0, 200.0, 320.0)),),
        confidence=0.9,
    )

    def fake_diagrams(_page, boxes, **kwargs):
        seen_boxes.extend(boxes)
        assert kwargs["words"][0].bbox[0] == pytest.approx(100.0, abs=1.0)
        return [graph]

    monkeypatch.setattr(pdf_adapter, "extract_diagrams_on_page", fake_diagrams)

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return [
                VlmBlock("text", (45.0, 80.0, 145.0, 115.0), "WrongOCR"),
                VlmBlock("image", (10.0, 120.0, 150.0, 220.0)),
            ]

    ir = PdfAdapter(Runner()).parse(source)
    assert ir.elements[0].text == "CroppedText"
    assert ir.elements[0].metadata["font_size"] == 14
    assert any(w["code"] == "vlm_text_layer_mismatch" for w in ir.metadata.warnings)
    assert seen_boxes == [(60.0, 220.0, 200.0, 320.0)]
    assert ir.diagrams[0].bbox == [10.0, 120.0, 150.0, 220.0]
    assert ir.diagrams[0].nodes[0].bbox == [20.0, 130.0, 60.0, 160.0]
    assert ir.diagrams[0].edges[0].waypoints == [[60.0, 145.0], [90.0, 145.0]]
    assert ir.diagrams[0].metadata["groups"][0]["bbox"] == [10.0, 120.0, 150.0, 220.0]


def test_non_technical_page_skips_assets_and_nearby_labels_use_padding(tmp_path):
    source = _pdf(tmp_path, "TOC", "Body")
    assets = tmp_path / "assets"
    assets.mkdir()
    stale = assets / "sample_p009_fig01.png"
    stale.write_bytes(b"stale")
    other = assets / "other_p001_fig01.png"
    other.write_bytes(b"other")

    plans = iter(
        [
            [
                VlmBlock("title", (10.0, 10.0, 100.0, 30.0), "目次"),
                VlmBlock("image", (10.0, 50.0, 100.0, 110.0)),
                VlmBlock(
                    "table",
                    (10.0, 120.0, 150.0, 170.0),
                    "<table><tr><td>Item</table>",
                ),
            ],
            [
                VlmBlock("image", (20.0, 40.0, 120.0, 100.0)),
                VlmBlock("text", (126.0, 55.0, 160.0, 70.0), "Pin A"),
                VlmBlock("text", (140.0, 55.0, 180.0, 70.0), "Far label"),
                VlmBlock("text", (20.0, 104.0, 120.0, 116.0), "注意：高温"),
            ],
        ]
    )

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return next(plans)

    ir = PdfAdapter(Runner(), extract_diagrams=False, asset_dir=assets).parse(source)
    assert ir.metadata.pages[0]["is_non_technical_page"] is True
    assert "asset_path" not in ir.elements[1].metadata
    assert "asset_path" not in ir.tables[0].metadata
    assert not stale.exists()
    assert other.exists()
    other.unlink()

    figure = next(
        element
        for element in ir.elements
        if element.page == 2 and element.type == "figure"
    )
    assert figure.metadata["inline_labels"] == ["Pin A"]
    md = ir_to_markdown(ir, asset_root=tmp_path)
    assert "Pin A" in md and "sample_p002_fig01.png" in md


def test_container_blocks_skipped_and_layout_retries_with_higher_budget(
    tmp_path, mock_runner
):
    calls = []

    def respond(prompt, _image, payload):
        calls.append((prompt, payload["max_tokens"]))
        if prompt == "Layout Detection:":
            if payload["max_tokens"] == 2048:
                return _tag("text", (10, 10, 200, 50)), "length"
            return (
                _tag("list", (10, 10, 900, 400))
                + _tag("text", (20, 20, 800, 100))
                + _tag("equation_block", (10, 450, 900, 600))
                + _tag("equation", (20, 460, 800, 590))
            ), "stop"
        if prompt == "Formula Recognition:":
            return r"$$x+1$$", "stop"
        return "Item one", "stop"

    source = _pdf(tmp_path, "Item one")
    ir = PdfAdapter(mock_runner(respond), extract_diagrams=False).parse(source)
    assert calls[:2] == [("Layout Detection:", 2048), ("Layout Detection:", 6144)]
    assert calls.count(("Text Recognition:", 256)) == 1
    assert [element.type for element in ir.elements] == ["text", "formula"]


def test_callout_headings_and_header_toc_detection(tmp_path):
    source = _pdf(tmp_path, "TOC", "Body")
    plans = iter(
        [
            [VlmBlock("header", (10.0, 2.0, 80.0, 14.0), "もくじ")],
            [
                VlmBlock("title", (10.0, 45.0, 100.0, 60.0), "-▲警告"),
                VlmBlock("text", (10.0, 65.0, 180.0, 85.0), "安全に運転してください。"),
                VlmBlock("title", (10.0, 95.0, 100.0, 110.0), "▲注意"),
                VlmBlock("text", (10.0, 115.0, 180.0, 135.0), "高温に注意。"),
            ],
        ]
    )

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return next(plans)

    ir = PdfAdapter(Runner(), extract_diagrams=False).parse(source)
    assert ir.metadata.pages[0]["is_non_technical_page"] is True
    callouts = [e for e in ir.elements if e.type == "callout"]
    assert [(c.metadata["callout_kind"], c.text) for c in callouts] == [
        ("警告", "警告"),
        ("注意", "注意"),
    ]
    md = ir_to_markdown(ir)
    assert "> **警告**" in md and "> **注意**" in md


def test_symbol_font_text_layer_does_not_overwrite_cjk_callout_badge(tmp_path):
    builder = PdfBuilder()
    page = builder.new_page(200, 200)
    page.insert_text((20, 45), "q", fontsize=14)
    page.insert_text((20, 95), "---", fontsize=14)
    source = builder.save(tmp_path / "badge.pdf")

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return [
                VlmBlock("title", (10.0, 25.0, 100.0, 55.0), "警告"),
                VlmBlock("title", (10.0, 75.0, 100.0, 105.0), "注意"),
            ]

    ir = PdfAdapter(Runner(), extract_diagrams=False).parse(source)
    assert [(e.type, e.metadata.get("callout_kind")) for e in ir.elements] == [
        ("callout", "警告"),
        ("callout", "注意"),
    ]


def test_asset_cleanup_matches_document_stem_literally(tmp_path):
    source = _pdf(tmp_path, "TOC").rename(tmp_path / "guide[1].pdf")
    assets = tmp_path / "assets"
    assets.mkdir()
    stale = assets / "guide[1]_p001_fig01.png"
    neighbors = [
        assets / "guide1_p001_fig01.png",
        assets / "guide[1]_p001_p001_fig01.png",
    ]
    for asset in [stale, *neighbors]:
        asset.write_bytes(b"existing asset")

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return [
                VlmBlock("title", (10.0, 10.0, 100.0, 30.0), "目次"),
                VlmBlock("image", (10.0, 50.0, 100.0, 110.0)),
            ]

    PdfAdapter(Runner(), extract_diagrams=False, asset_dir=assets).parse(source)
    assert all(asset.read_bytes() == b"existing asset" for asset in neighbors)
    assert not stale.exists()


def test_inline_label_survives_cross_page_paragraph_merge(tmp_path):
    source = _pdf(tmp_path, "Body", "Body")
    plans = iter(
        [
            [
                VlmBlock(
                    "text",
                    (10.0, 110.0, 170.0, 140.0),
                    "A previous page paragraph longer than thirty characters",
                )
            ],
            [
                VlmBlock("text", (30.0, 60.0, 70.0, 75.0), "Pin A"),
                VlmBlock("image", (20.0, 40.0, 120.0, 100.0)),
            ],
        ]
    )

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return next(plans)

    ir = PdfAdapter(
        Runner(), extract_diagrams=False, asset_dir=tmp_path / "assets"
    ).parse(source)

    paragraph, figure = ir.elements
    assert paragraph.metadata["continued_on_pages"] == [2]
    assert figure.metadata["inline_labels"] == ["Pin A"]
    markdown = ir_to_markdown(ir, asset_root=tmp_path)
    assert "![図: Pin A](assets/sample_p002_fig01.png)" in markdown


def test_headerless_otsl_table_and_chart_gfm_and_math_enrich_protection(tmp_path):
    parsed = parse_table("<otsl><fcel>Col A<fcel>Col B<nl><fcel>1<fcel>2<nl></otsl>")
    assert parsed is not None
    assert parsed.markdown == "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |"
    assert "|  |" not in parsed.markdown

    assert (
        format_chart_table("| Series A | Series B\nQ1 | 10 | 20\nQ2 | 15 | 25")
        == "|  | Series A | Series B |\n| --- | --- | --- |\n| Q1 | 10 | 20 |\n| Q2 | 15 | 25 |"
    )

    source = _pdf(tmp_path, "alpha = 1 - 1 / n")

    class Runner:
        def parse_page_image(self, *_args, **_kwargs):
            return [
                VlmBlock(
                    "text",
                    (10.0, 10.0, 180.0, 35.0),
                    r"Value \(\alpha = 1 - \frac{1}{n}\) holds",
                ),
                VlmBlock(
                    "chart",
                    (10.0, 45.0, 180.0, 120.0),
                    "Figure 1 Sales\nCategory | Value\nA | 10\nB | 20",
                ),
            ]

    ir = PdfAdapter(
        Runner(), extract_diagrams=False, asset_dir=tmp_path / "assets"
    ).parse(source)
    math_para = next(e for e in ir.elements if e.type == "text")
    chart_elem = next(e for e in ir.elements if e.type == "chart")
    assert math_para.metadata["source"] == "vlm"
    assert r"\(\alpha" in math_para.text
    assert (
        "| Category | Value |\n| --- | --- |\n| A | 10 |\n| B | 20 |" in chart_elem.text
    )
    md = ir_to_markdown(ir, asset_root=tmp_path)
    assert "| Category | Value |" in md
    assert "assets/" in md
