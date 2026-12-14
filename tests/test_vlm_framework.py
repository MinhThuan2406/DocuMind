from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src.adapters.pdf import PdfAdapter
from src.adapters.pdf_postprocess import (
    assign_heading_levels,
    link_footnotes,
    order_elements,
)
from src.adapters.vlm import (
    DEFAULT_VLM_PROFILE,
    DetectorVlmRunner,
    LayoutBlock,
    PageCorrection,
    VlmBlock,
    VlmConfig,
    VlmError,
    VlmPageRunner,
    create_vlm_runner,
    crop_margin,
    is_uniform_image,
    list_profiles,
    load_profile,
    parse_page_output,
    plan_page_correction,
    register_page_parser,
)
from src.adapters.vlm.base import pixel_crop
from src.adapters.vlm_content import parse_latex, parse_table
from src.markdown import _element_block
from src.models import Element, validate_ir_contract
from src.models.ir import Table, TableCell


def _mock_client(handler):
    httpx = pytest.importorskip("httpx")

    def transport(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        content, finish = handler(payload)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": finish}]
            },
        )

    return httpx.Client(transport=httpx.MockTransport(transport))


def _sample_pdf(tmp_path: Path, text: str = "2 Experimental Setup") -> Path:
    builder = PdfBuilder()
    page = builder.new_page(600, 800)
    page.insert_text((30, 40), text, fontsize=14, bold=True)
    return builder.save(tmp_path / "doc.pdf")


def test_builtin_profiles_load_and_support_extends(tmp_path: Path):
    names = list_profiles()
    assert {
        "granite_docling_v2_2b",
        "mineru25_pro",
        "nemotron_parse",
        "paddleocr_vl_18",
        "sangfor_ocr",
    } <= set(names)

    sangfor_profile = load_profile("sangfor-ocr")
    mineru_profile = load_profile("mineru25_pro")
    assert mineru_profile.driver == "vlm_two_step"
    assert mineru_profile.model == "MinerU2.5-Pro-2604-1.2B"
    assert mineru_profile.layout.size == sangfor_profile.layout.size
    assert mineru_profile.prompts.preset == "mineru_default"

    granite = load_profile("granite_docling_v2_2b")
    assert granite.driver == "single_pass"
    assert granite.layout.parser == "doclang"
    assert granite.prompts.page == "<doclang>"

    cycle_a = tmp_path / "a.yaml"
    cycle_b = tmp_path / "b.yaml"
    cycle_a.write_text("extends: b.yaml\nname: a\n", encoding="utf-8")
    cycle_b.write_text("extends: a.yaml\nname: b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_profile(cycle_a)


def test_granite_docling_single_pass_end_to_end_pdf_adapter(tmp_path: Path):
    doclang_response = """
    <doclang>
      <heading level="1">
        <location value="25"/><location value="20"/>
        <location value="256"/><location value="40"/>
        2 Experimental Setup
      </heading>
      <text>
        <location value="25"/><location value="51"/>
        <location value="409"/><location value="92"/>
        Slices were kept in 1.25 mM <formula>NaH_{2}PO_{4}</formula> at 37 C.
      </text>
      <table>
        <location value="25"/><location value="112"/>
        <location value="409"/><location value="215"/>
        <ched/>Condition<ched/>Metrics<lcel/><nl/>
        <fcel/>Control<fcel/>4.2<fcel/>12<nl/>
      </table>
      <picture>
        <location value="25"/><location value="235"/>
        <location value="204"/><location value="358"/>
      </picture>
    </doclang>
    """
    seen_payloads = []

    def handler(payload):
        seen_payloads.append(payload)
        return doclang_response, "stop"

    runner = create_vlm_runner(
        "granite_docling_v2_2b",
        "http://mock.local/v1",
        client=_mock_client(handler),
    )
    assert isinstance(runner, VlmPageRunner)

    pdf_path = _sample_pdf(tmp_path)
    ir = PdfAdapter(runner=runner, extract_diagrams=False).parse(pdf_path)
    validate_ir_contract(ir)

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["model"] == "ibm-granite/granite-docling-v2-2b"
    assert seen_payloads[0]["messages"][-1]["content"][0]["text"] == "<doclang>"
    assert ir.metadata.parser == "granite-docling-v2-2b"
    assert ir.metadata.vlm_model == "ibm-granite/granite-docling-v2-2b"

    types = [elem.type for elem in ir.elements]
    assert types == ["section_header", "text", "table", "figure"]
    assert "$NaH_{2}PO_{4}$" in ir.elements[1].text
    assert len(ir.tables) == 1
    assert (ir.tables[0].num_rows, ir.tables[0].num_cols) == (2, 3)
    assert any(cell.is_header and cell.colspan == 2 for cell in ir.tables[0].cells)


def test_nemotron_single_pass_and_latex_table_parsing():
    nemotron_output = (
        "<x_0.05><y_0.05>Overview<x_0.40><y_0.10><class_Section-header>"
        "<x_0.05><y_0.15>\\begin{tabular}{|l|r|}\\hline "
        "Param & Value \\\\ \\hline Voltage & 12V \\\\ \\hline "
        "\\end{tabular}<x_0.80><y_0.45><class_Table>"
    )
    runner = create_vlm_runner(
        "nemotron_parse",
        "http://mock.local/v1",
        client=_mock_client(lambda _payload: (nemotron_output, "stop")),
    )
    image = Image.new("RGB", (600, 800), "white")
    blocks = runner.parse_page_image(image, (600.0, 800.0))
    assert [b.label for b in blocks] == ["section_header", "table"]
    assert blocks[0].bbox == (30.0, 40.0, 240.0, 80.0)

    table = parse_table(blocks[1].text)
    assert table is not None
    assert (table.num_rows, table.num_cols) == (2, 2)
    assert table.cells[0].is_header and table.cells[-1].text == "12V"


def test_custom_yaml_config_adds_new_model_without_code(tmp_path: Path):
    cfg = tmp_path / "qwen_vl_custom.yaml"
    cfg.write_text(
        """
name: qwen25-vl-7b
driver: single_pass
model: Qwen/Qwen2.5-VL-7B-Instruct
layout:
  parser: json
  max_tokens: 4096
prompts:
  system: Return JSON blocks only.
  page: Extract layout blocks as JSON.
output:
  label_map:
    heading: section_header
""".strip(),
        encoding="utf-8",
    )
    response = json.dumps(
        [
            {"label": "heading", "bbox": [100, 50, 900, 120], "text": "1. Intro"},
            {"label": "text", "bbox": [100, 150, 900, 300], "text": "Body text."},
        ]
    )
    seen = []

    def handler(payload):
        seen.append(payload)
        return f"```json\n{response}\n```", "stop"

    runner = create_vlm_runner(
        cfg, "http://mock.local/v1", client=_mock_client(handler)
    )
    ir = PdfAdapter(runner=runner, extract_diagrams=False).parse(
        _sample_pdf(tmp_path, "1. Intro")
    )
    validate_ir_contract(ir)
    assert seen[0]["model"] == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert "repetition_penalty" not in seen[0]
    assert ir.metadata.parser == "qwen25-vl-7b"
    assert [e.type for e in ir.elements] == ["section_header", "text"]


def test_detector_then_vlm_runner_paddleocr_profile():
    prompts_seen = []

    def handler(payload):
        prompt = payload["messages"][-1]["content"][1]["text"]
        prompts_seen.append(prompt)
        if prompt == "Table Recognition:":
            return "<ched/>Key<ched/>Val<nl/><fcel/>A<fcel/>1<nl/>", "stop"
        if prompt == "Formula Recognition:":
            return r"\frac{1}{2}", "stop"
        return "Hello Paddle", "stop"

    def mock_detector(_image: Image.Image) -> list[LayoutBlock]:
        return [
            LayoutBlock("paragraph_title", (0.1, 0.1, 0.9, 0.2)),
            LayoutBlock("table", (0.1, 0.25, 0.9, 0.55)),
            LayoutBlock("display_formula", (0.1, 0.6, 0.5, 0.7)),
        ]

    runner = create_vlm_runner(
        "paddleocr_vl_18",
        VlmConfig(
            "http://mock.local/v1",
            model="PaddlePaddle/PaddleOCR-VL-1.8",
            crop_batch_size=1,
        ),
        detector=mock_detector,
        client=_mock_client(handler),
    )
    blocks = runner.parse_page_image(
        Image.new("RGB", (400, 600), "white"), (400.0, 600.0)
    )
    assert prompts_seen == [
        "OCR:",
        "Table Recognition:",
        "Formula Recognition:",
        "OCR:",
    ]
    assert [b.label for b in blocks] == ["section_header", "table", "formula"]
    table = parse_table(blocks[1].text)
    assert table is not None and (table.num_rows, table.num_cols) == (2, 2)


def test_paddle_drops_inline_glyphs_and_rereads_failed_tables_as_text():
    calls = []
    body = "保険契約の内容と保険金の支払条件について説明します。"

    def handler(payload):
        prompt = payload["messages"][-1]["content"][1]["text"]
        url = payload["messages"][-1]["content"][0]["image_url"]["url"]
        calls.append(prompt)
        if prompt == "Table Recognition:":
            return "<fcel/>A<nl/>", "stop"
        crop = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
        if crop.width < 280:
            return "inner", "stop"
        return (body if crop.height > 60 else "A"), "stop"

    layout = [
        LayoutBlock("text", (0.1, 0.05, 0.9, 0.15)),
        LayoutBlock("image", (0.1, 0.06, 0.13, 0.09)),
        LayoutBlock("table", (0.1, 0.2, 0.9, 0.3)),
        LayoutBlock("text", (0.2, 0.22, 0.5, 0.28)),
        LayoutBlock("image", (0.1, 0.35, 0.5, 0.6)),
        LayoutBlock("table", (0.1, 0.65, 0.9, 0.72)),
    ]
    runner = create_vlm_runner(
        "paddleocr_vl_18",
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: layout,
        client=_mock_client(handler),
    )
    blocks = runner.parse_page_image(
        Image.new("RGB", (400, 600), "white"), (400.0, 600.0)
    )

    assert sorted(calls) == ["OCR:"] * 4 + ["Table Recognition:"] * 2
    assert [(b.label, b.text) for b in blocks] == [
        ("text", body),
        ("text", body),
        ("image", ""),
        ("table", "<fcel/>A<nl/>"),
    ]


def test_register_custom_page_parser(tmp_path: Path):
    def custom_parser(text, page_size, _label_map):
        return [VlmBlock("text", (0.0, 0.0, page_size[0], page_size[1]), text)]

    register_page_parser("demo_custom_parser", custom_parser)
    cfg = tmp_path / "custom.yaml"
    cfg.write_text(
        """
name: demo-vlm
driver: single_pass
model: demo/vlm
layout:
  parser: demo_custom_parser
prompts:
  page: parse
""".strip(),
        encoding="utf-8",
    )
    runner = create_vlm_runner(
        cfg,
        "http://mock.local/v1",
        client=_mock_client(lambda _payload: ("custom parsed text", "stop")),
    )
    blocks = runner.parse_page_image(
        Image.new("RGB", (200, 200), "white"), (200.0, 200.0)
    )
    assert len(blocks) == 1 and blocks[0].text == "custom parsed text"


def test_vlm_config_without_model_uses_profile_model():
    seen = []

    def handler(payload):
        seen.append(payload["model"])
        return "<x_0.1><y_0.1>Body<x_0.9><y_0.2><class_Text>", "stop"

    runner = create_vlm_runner(
        "nemotron_parse",
        VlmConfig("http://mock.local/v1", crop_batch_size=2),
        client=_mock_client(handler),
    )
    runner.parse_page_image(Image.new("RGB", (100, 100), "white"), (100.0, 100.0))
    assert runner.model_name == seen[0] == "nvidia/Nemotron-3.5-Parse"
    assert all(
        block.source == "vlm"
        for block in runner.parse_page_image(
            Image.new("RGB", (100, 100), "white"), (100.0, 100.0)
        )
    )


def test_heron_detector_returns_blocks_in_reading_order(monkeypatch):
    items = [
        SimpleNamespace(label="Text", bbox=(320.0, 100.0, 580.0, 300.0), score=0.9),
        SimpleNamespace(
            label="Section-header", bbox=(20.0, 20.0, 580.0, 60.0), score=0.9
        ),
        SimpleNamespace(label="Text", bbox=(20.0, 100.0, 280.0, 300.0), score=0.9),
        SimpleNamespace(label="Text", bbox=(20.0, 400.0, 280.0, 420.0), score=0.1),
    ]
    backend = SimpleNamespace(detect=lambda _image: items)
    monkeypatch.setattr("pdf.backends.registry.get", lambda kind, name: backend)
    profile = load_profile("paddleocr_vl_18").model_copy(deep=True)
    profile.layout.detector = "heron"
    runner = DetectorVlmRunner(profile, VlmConfig("http://mock.local/v1"))
    blocks = runner._detect([Image.new("RGB", (600, 800), "white")])[0][0]
    assert [block.label for block in blocks] == ["Section-header", "Text", "Text"]
    assert [round(block.bbox[0], 3) for block in blocks] == [0.033, 0.033, 0.533]


def test_paddle_detector_keeps_list_slots_and_drops_inline_formulas(monkeypatch):
    def box(label, coordinate, order=None, score=0.9):
        return {
            "label": label,
            "score": score,
            "coordinate": coordinate,
            "order": order,
        }

    boxes = [
        box("header", [50, 10, 550, 30]),
        box("text", [50, 300, 550, 400], 2),
        box("table", [50, 150, 550, 280]),
        box("inline_formula", [100, 320, 150, 340], 3),
        box("paragraph_title", [50, 60, 550, 120], 1),
        box("text", [50, 700, 550, 750], 4, score=0.1),
    ]
    calls = []

    class LayoutDetection:
        def __init__(self, model_name):
            calls.append(model_name)

        def predict(self, image, threshold, **options):
            assert image.shape == (800, 600, 3)
            assert (
                options["layout_nms"]
                and options["layout_merge_bboxes_mode"][3] == "union"
            )
            return [SimpleNamespace(json={"res": {"boxes": boxes}})]

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(LayoutDetection=LayoutDetection)
    )
    runner = create_vlm_runner("paddleocr_vl_18", "http://mock.local/v1")
    blocks = runner._detect([Image.new("RGB", (600, 800), "white")])[0][0]
    assert calls == [runner.profile.layout.detector]
    assert [block.label for block in blocks] == [
        "header",
        "paragraph_title",
        "table",
        "text",
    ]


def test_paddle_detector_recovers_tables_merged_into_figures(monkeypatch):
    def box(label, coordinate, score, order):
        return {
            "label": label,
            "score": score,
            "coordinate": coordinate,
            "order": order,
        }

    page = [
        box("chart", [50, 100, 550, 500], 0.4, 1),
        box("table", [55, 105, 550, 250], 0.7, 2),
        box("text", [60, 300, 200, 320], 0.9, 3),
        box("image", [50, 550, 550, 780], 0.9, 4),
    ]
    crop = [
        box("table", [10, 10, 300, 200], 0.8, 2),
        box("chart", [310, 10, 490, 200], 0.9, 1),
    ]
    whole = [box("table", [0, 0, 500, 230], 0.9, 1)]
    crops = []

    class LayoutDetection:
        def __init__(self, model_name):
            pass

        def predict(self, images, threshold, **options):
            results = []
            for image in images if isinstance(images, list) else [images]:
                size = image.shape[:2]
                if size != (800, 600):
                    crops.append(size)
                found = (
                    page if size == (800, 600) else boxes if size == (230, 500) else []
                )
                results.append(
                    SimpleNamespace(json={"res": {"boxes": [dict(b) for b in found]}})
                )
            return results

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(LayoutDetection=LayoutDetection)
    )
    runner = create_vlm_runner("paddleocr_vl_18", "http://mock.local/v1")
    boxes = crop
    blocks = runner._detect([Image.new("RGB", (600, 800), "white")])[0][0]
    assert crops == [(250, 500), (230, 500)]
    assert [block.label for block in blocks] == ["chart", "table", "chart", "table"]
    assert blocks[0].bbox[1] == pytest.approx(250 / 800)
    assert blocks[3].bbox[:2] == pytest.approx((60 / 600, 560 / 800))

    boxes = whole
    blocks = runner._detect([Image.new("RGB", (600, 800), "white")])[0][0]
    assert [block.label for block in blocks] == ["chart", "table", "image"]


def test_detector_runner_rejects_unknown_detector():
    profile = load_profile("paddleocr_vl_18").model_copy(deep=True)
    profile.layout.detector = "unknown"
    runner = DetectorVlmRunner(profile, VlmConfig("http://mock.local/v1"))
    with pytest.raises(VlmError, match="requires passing a LayoutDetector"):
        runner._detect([Image.new("RGB", (10, 10), "white")])[0][0]


def test_single_pass_keeps_repeated_table_tokens_and_truncates_loops():
    table = (
        r"<x_0.1><y_0.1>\begin{tabular}{llll} a & b & c & d \ "
        + "<ecel><ecel><ecel><ecel><ecel>"
        + r"\end{tabular}<x_0.9><y_0.5><class_Table>"
    )
    seen = []

    def clean(payload):
        seen.append(payload)
        return table, "stop"

    image = Image.new("RGB", (100, 100), "white")
    runner = create_vlm_runner(
        "nemotron_parse", "http://mock.local/v1", client=_mock_client(clean)
    )
    blocks = runner.parse_page_image(image, (100.0, 100.0))
    assert len(seen) == 1 and "vlm_repetition_truncated" not in blocks[0].warnings

    loop = (
        "<x_0.1><y_0.1>Intro<x_0.9><y_0.2><class_Text>"
        + "<x_0.1><y_0.3>"
        + "same words again " * 40
        + "<x_0.9><y_0.9><class_Text>"
    )
    runner = create_vlm_runner(
        "nemotron_parse",
        "http://mock.local/v1",
        client=_mock_client(lambda _payload: (loop, "stop")),
    )
    blocks = runner.parse_page_image(image, (100.0, 100.0))
    assert [block.text for block in blocks] == ["Intro"]
    assert blocks[0].confidence == 0.45
    assert "vlm_repetition_truncated" in blocks[0].warnings


def test_length_stop_without_loop_retries_with_larger_budget():
    budgets = []

    def handler(payload):
        budgets.append(payload["max_tokens"])
        if len(budgets) == 1:
            return "Notice to Alice Brown, Carol Diaz, Evan Fox and", "length"
        return "Notice to Alice Brown, Carol Diaz, Evan Fox and Gina Hall.", "stop"

    runner = create_vlm_runner(
        "paddleocr_vl_18",
        "http://mock.local/v1",
        detector=lambda _image: [LayoutBlock("text", (0.1, 0.1, 0.2, 0.5))],
        client=_mock_client(handler),
    )
    blocks = runner.parse_page_image(
        Image.new("RGB", (400, 600), "white"), (400.0, 600.0)
    )
    assert budgets == [256, 4096]
    assert blocks[0].text.endswith("Gina Hall.") and blocks[0].confidence == 0.95
    assert not blocks[0].warnings


def test_doclang_lists_split_on_ldiv_and_nested_captions_become_blocks():
    doclang = (
        '<doclang><list><ldiv><marker>•</marker></ldiv><location value="0"/><location value="0"/>'
        '<location value="256"/><location value="64"/>first item<ldiv/><location value="0"/>'
        '<location value="64"/><location value="256"/><location value="128"/>second '
        "<formula>x^{2}</formula> item</list>"
        '<table><location value="0"/><location value="256"/><location value="512"/>'
        '<location value="512"/><caption><location value="0"/><location value="256"/>'
        '<location value="512"/><location value="280"/>Table 1</caption>'
        "<ched/>A<ched/>B<nl/><fcel/>1<fcel/>2<nl/></table></doclang>"
    )
    blocks = parse_page_output("doclang", doclang, (512.0, 512.0), {})

    assert [block.label for block in blocks] == [
        "list_item",
        "list_item",
        "caption",
        "table",
    ]
    assert [block.text for block in blocks[:3]] == [
        "• first item",
        "second $x^{2}$ item",
        "Table 1",
    ]
    assert blocks[1].bbox == (0.0, 64.0, 256.0, 128.0)
    assert "Table 1" not in blocks[3].text


def test_default_vlm_profile_is_paddleocr_vl_18(tmp_path: Path):
    assert DEFAULT_VLM_PROFILE == "paddleocr_vl_18"
    profile = load_profile()
    assert profile.name == "paddleocr-vl-1.8"
    assert profile.model == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert profile.layout.detector == "PP-DocLayoutV4"

    runner_from_kw = create_vlm_runner(config="http://mock.local/v1")
    runner_from_cfg = create_vlm_runner(VlmConfig("http://mock.local/v1"))
    for runner in (runner_from_kw, runner_from_cfg):
        assert isinstance(runner, DetectorVlmRunner)
        assert runner.parser_name == "paddleocr-vl-1.8"
        assert runner.model_name == "PaddlePaddle/PaddleOCR-VL-1.8"

    with pytest.raises(TypeError, match="VlmConfig or base URL"):
        create_vlm_runner("paddleocr_vl_18")

    class MinimalRunner:
        def parse_page_image(self, image, size, preflight=None, *, text_layer=None):
            return [VlmBlock("text", (20.0, 20.0, 200.0, 50.0), "2 Experimental Setup")]

    ir = PdfAdapter(MinimalRunner(), extract_diagrams=False).parse(
        _sample_pdf(tmp_path)
    )
    assert ir.metadata.parser == "paddleocr-vl-1.8"
    assert ir.elements[0].metadata["source"] == "vlm"


def test_pdf_adapter_end_to_end_on_default_paddle_profile(tmp_path: Path):
    responses = {
        "Table Recognition:": "<ched/>Key<ched/>Val<nl/><fcel/>A<fcel/>1<nl/>",
        "Formula Recognition:": r"\frac{1}{2}",
    }
    texts = {87: "Wrong heading text", 120: "Body paragraph read by Paddle."}

    def handler(payload):
        assert payload["model"] == "PaddlePaddle/PaddleOCR-VL-1.8"
        image, prompt = payload["messages"][-1]["content"]
        crop = Image.open(
            io.BytesIO(base64.b64decode(image["image_url"]["url"].split(",")[1]))
        )
        text = responses.get(prompt["text"]) or texts.get(crop.height, "Key Val A 1")
        return text, "stop"

    layout = [
        LayoutBlock("paragraph_title", (0.04, 0.025, 0.5, 0.06)),
        LayoutBlock("text", (0.1, 0.2, 0.9, 0.25)),
        LayoutBlock("table", (0.1, 0.3, 0.9, 0.5)),
        LayoutBlock("display_formula", (0.3, 0.55, 0.7, 0.6)),
    ]
    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: layout,
        client=_mock_client(handler),
    )
    ir = PdfAdapter(runner, extract_diagrams=False).parse(_sample_pdf(tmp_path))

    validate_ir_contract(ir)
    assert ir.metadata.parser == "paddleocr-vl-1.8"
    assert ir.metadata.pages[0]["route"] == "vlm"
    assert [e.type for e in ir.elements] == [
        "section_header",
        "text",
        "table",
        "formula",
    ]
    title, body, table, formula = ir.elements
    assert title.text == "2 Experimental Setup"
    assert title.metadata["vlm_raw_text"] == "Wrong heading text"
    assert title.metadata["source"] == "text_layer"
    assert body.metadata["source"] == "vlm"
    assert [(c.row, c.col, c.text) for c in ir.tables[0].cells] == [
        (0, 0, "Key"),
        (0, 1, "Val"),
        (1, 0, "A"),
        (1, 1, "1"),
    ]
    assert table.table_id == ir.tables[0].id
    assert formula.metadata["latex"] == r"\frac{1}{2}"


def test_pixel_crop_masks_outside_polygon_white():
    image = Image.new("RGB", (200, 200), (10, 20, 30))
    poly = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75))
    cropped = pixel_crop(image, (0.25, 0.25, 0.75, 0.75), polygon=poly)
    assert cropped.size == (100, 100)
    assert cropped.getpixel((10, 10)) == (10, 20, 30)
    assert cropped.getpixel((90, 90)) == (255, 255, 255)


def test_paddle_detector_preserves_quad_and_batches_multipage_pdf(
    tmp_path: Path, monkeypatch
):
    batch_sizes: list[int] = []

    class LayoutDetection:
        def __init__(self, model_name):
            assert model_name == "PP-DocLayoutV4"

        def predict(self, images, threshold, **options):
            items = images if isinstance(images, list) else [images]
            batch_sizes.append(len(items))
            if isinstance(images, list):
                assert options["batch_size"] == len(items)
            out = []
            for img in items:
                h, w = img.shape[:2]
                box = {
                    "label": "text",
                    "score": 0.95,
                    "coordinate": [
                        int(0.1 * w),
                        int(0.1 * h),
                        int(0.9 * w),
                        int(0.4 * h),
                    ],
                    "quad": [
                        [0.1 * w, 0.1 * h],
                        [0.9 * w, 0.12 * h],
                        [0.88 * w, 0.4 * h],
                        [0.1 * w, 0.38 * h],
                    ],
                    "order": 1,
                }
                out.append(SimpleNamespace(json={"res": {"boxes": [box]}}))
            return out

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(LayoutDetection=LayoutDetection)
    )
    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1", layout_batch_size=3, crop_batch_size=4),
        client=_mock_client(lambda _payload: ("Detected line", "stop")),
    )
    single_blocks = runner._detect([Image.new("RGB", (200, 400), "white")])[0][0]
    assert len(single_blocks) == 1
    assert single_blocks[0].polygon is not None and len(single_blocks[0].polygon) == 4
    assert batch_sizes == [1]

    batch_sizes.clear()
    builder = PdfBuilder()
    for page_no in range(1, 5):
        page = builder.new_page(200, 300)
        page.insert_text((25, 40), f"Page {page_no} body", fontsize=12)
    pdf_path = builder.save(tmp_path / "multi.pdf")

    ir = PdfAdapter(runner, extract_diagrams=False).parse(pdf_path)
    validate_ir_contract(ir)
    assert batch_sizes == [3, 1]
    assert len(ir.elements) == 4
    assert [element.page for element in ir.elements] == [1, 2, 3, 4]


def test_page_rectification_plan_and_crop():
    assert plan_page_correction(600, 800, [0.4, 0.99, 0.1, 0.001, -0.002]) is None
    assert plan_page_correction(600, 800, [90.0, 0.5, 0.0, 0.0, 0.0]) is None

    quarter = plan_page_correction(600, 800, [90.0, 0.98, 0.0, 0.0, 0.0])
    assert quarter == PageCorrection(rot90_k=3)
    image = Image.new("RGB", (200, 100), "white")
    rotated = pixel_crop(image, (0.0, 0.0, 1.0, 0.5), correction=quarter)
    assert rotated.size[0] < rotated.size[1]

    tilted = plan_page_correction(600, 800, [5.0, 0.99, 0.0, 0.0, 0.0])
    assert tilted is not None and tilted.homography is not None
    warped = pixel_crop(
        Image.new("RGB", (600, 800), (20, 40, 60)),
        (0.2, 0.2, 0.8, 0.4),
        polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 0.4), (0.2, 0.4)),
        correction=tilted,
    )
    assert warped.width > 0 and warped.height > 0


@pytest.mark.parametrize(
    "body",
    [
        r"\begin{bmatrix}" + "{{{0}}}&" * 4 + r"1\end{bmatrix}",
        r"\begin{array}{ccccc}" + r"\vdots&" * 4 + r"x\end{array}",
        "a" + r"\quad" * 12 + "b",
        "a" + r"\qquad" * 5 + "b",
        r"\left(" * 5 + "x" + r"\right)" * 5,
    ],
)
def test_formula_keeps_repeated_latex_structure(body):
    calls = []

    def handler(payload):
        calls.append(payload)
        return r"\[" + body + r"\]", "stop"

    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1"),
        detector=lambda _: [LayoutBlock("display_formula", (0.1, 0.1, 0.9, 0.9))],
        client=_mock_client(handler),
    )
    with runner, Image.new("RGB", (200, 100), "white") as image:
        blocks = runner.parse_page_image(image, (200, 100))
    assert len(calls) == 1
    assert parse_latex(blocks[0].text) == body
    assert not blocks[0].warnings


def test_formula_row_break_before_parenthesis():
    raw = r"\begin{array}{l}a\\(x-b)=y\end{array}"
    expected = r"\begin{array}{l}a\\ (x-b)=y\end{array}"
    assert parse_latex(raw) == parse_latex(expected) == expected
    assert parse_latex(r"\(x+y\)") == "x+y"


def test_formula_repetition_retry_and_formula_number_tagging(tmp_path: Path):
    formula_calls = 0

    def handler(payload):
        nonlocal formula_calls
        prompt = payload["messages"][-1]["content"][1]["text"]
        if prompt == "Formula Recognition:":
            formula_calls += 1
            if formula_calls == 1:
                return r"\frac{1}{2}" * 6, "stop"
            return r"E = mc^2", "stop"
        return "(1.2)", "stop"

    layout = [
        LayoutBlock("display_formula", (0.1, 0.3, 0.75, 0.36)),
        LayoutBlock("formula_number", (0.8, 0.31, 0.92, 0.35)),
    ]
    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: layout,
        client=_mock_client(handler),
    )
    ir = PdfAdapter(runner, extract_diagrams=False).parse(_sample_pdf(tmp_path))
    validate_ir_contract(ir)
    assert formula_calls == 2
    assert len(ir.elements) == 1
    formula = ir.elements[0]
    assert formula.type == "formula"
    assert formula.metadata["latex"] == r"E = mc^2 \tag{1.2}"
    assert formula.metadata["formula_number"] == "(1.2)"


def test_seal_prompt_chart_toggle_table_nested_figure_and_same_column_merge(
    tmp_path: Path,
):
    prompts_seen: list[str] = []

    def handler(payload):
        prompt = payload["messages"][-1]["content"][1]["text"]
        prompts_seen.append(prompt)
        if prompt == "Seal Recognition:":
            return "承認 2026-11-01", "stop"
        if prompt == "Table Recognition:":
            return "<ched/>Item<ched/>Note<nl/><fcel/>A<fcel/>ok<nl/>", "stop"
        if len(prompts_seen) == 1:
            return "First half of a split sentence", "stop"
        if len(prompts_seen) == 2:
            return "continues smoothly in the same column.", "stop"
        return "Separate paragraph after larger gap.", "stop"

    profile = load_profile("paddleocr_vl_18").model_copy(deep=True)
    profile.media.recognize_charts = False
    layout = [
        LayoutBlock("text", (0.1, 0.1, 0.8, 0.14)),
        LayoutBlock("text", (0.1, 0.145, 0.8, 0.18)),
        LayoutBlock("text", (0.1, 0.25, 0.8, 0.29)),
        LayoutBlock("table", (0.1, 0.35, 0.9, 0.55)),
        LayoutBlock("image", (0.2, 0.4, 0.4, 0.5)),
        LayoutBlock("chart", (0.1, 0.6, 0.5, 0.75)),
        LayoutBlock("seal", (0.7, 0.6, 0.85, 0.72)),
    ]
    runner = create_vlm_runner(
        profile,
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: layout,
        client=_mock_client(handler),
    )
    ir = PdfAdapter(runner, extract_diagrams=False).parse(_sample_pdf(tmp_path))
    validate_ir_contract(ir)

    assert "Seal Recognition:" in prompts_seen
    assert "Chart Recognition:" not in prompts_seen
    texts = [e for e in ir.elements if e.type == "text"]
    assert len(texts) == 2
    assert (
        texts[0].text
        == "First half of a split sentence continues smoothly in the same column."
    )
    assert texts[1].text == "Separate paragraph after larger gap."
    assert len(ir.tables[0].metadata["embedded_figures"]) == 1
    figures = [e for e in ir.elements if e.type == "figure"]
    assert len(figures) == 1
    assert figures[0].metadata["layout_label"] == "seal"
    assert figures[0].text == "承認 2026-11-01"
    charts = [e for e in ir.elements if e.type == "chart"]
    assert len(charts) == 1 and charts[0].text == ""


def test_paddle_default_uses_jpeg_encoding_and_config_override():
    urls: list[str] = []

    def handler(payload):
        urls.append(payload["messages"][-1]["content"][0]["image_url"]["url"])
        return "Hello", "stop"

    default_cfg = VlmConfig("http://mock.local/v1")
    assert default_cfg.crop_batch_size == 16

    runner_jpeg = create_vlm_runner(
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: [LayoutBlock("text", (0.1, 0.1, 0.9, 0.2))],
        client=_mock_client(handler),
    )
    runner_jpeg.parse_page_image(Image.new("RGB", (200, 200), "white"), (200.0, 200.0))
    assert urls[-1].startswith("data:image/jpeg;base64,")

    runner_png = create_vlm_runner(
        VlmConfig("http://mock.local/v1", crop_batch_size=1, image_format="png"),
        detector=lambda _image: [LayoutBlock("text", (0.1, 0.1, 0.9, 0.2))],
        client=_mock_client(handler),
    )
    runner_png.parse_page_image(Image.new("RGB", (200, 200), "white"), (200.0, 200.0))
    assert urls[-1].startswith("data:image/png;base64,")


def test_streaming_pipeline_detects_next_batch_before_first_batch_vlm_finishes(
    tmp_path: Path, monkeypatch
):
    import threading

    second_batch_detected = threading.Event()
    batch_sizes: list[int] = []

    class LayoutDetection:
        def __init__(self, model_name):
            assert model_name == "PP-DocLayoutV4"

        def predict(self, images, threshold, **options):
            items = images if isinstance(images, list) else [images]
            batch_sizes.append(len(items))
            if len(batch_sizes) >= 2:
                second_batch_detected.set()
            return [
                SimpleNamespace(
                    json={
                        "res": {
                            "boxes": [
                                {
                                    "label": "text",
                                    "score": 0.95,
                                    "coordinate": [10, 10, 180, 50],
                                    "order": 1,
                                }
                            ]
                        }
                    }
                )
                for _ in items
            ]

    def handler(_payload):
        assert second_batch_detected.wait(timeout=2.0), (
            "Second layout batch was blocked on first batch VLM completion"
        )
        return "Streamed line", "stop"

    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(LayoutDetection=LayoutDetection)
    )
    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1", layout_batch_size=2, crop_batch_size=4),
        client=_mock_client(handler),
    )
    builder = PdfBuilder()
    for idx in range(1, 5):
        page = builder.new_page(200, 200)
        page.insert_text((20, 30), f"Page {idx}", fontsize=12)
    ir = PdfAdapter(runner, extract_diagrams=False).parse(
        builder.save(tmp_path / "stream.pdf")
    )
    validate_ir_contract(ir)
    assert batch_sizes == [2, 2]
    assert [e.page for e in ir.elements] == [1, 2, 3, 4]


def test_crop_margin_and_uniform_crop_skip():
    page = Image.new("RGB", (400, 200), "white")
    for x in range(160, 240):
        for y in range(60, 120):
            page.putpixel((x, y), (0, 0, 0))
    assert not is_uniform_image(page)
    assert is_uniform_image(Image.new("RGB", (40, 40), "white"))

    trimmed = crop_margin(page)
    assert trimmed.width < page.width and trimmed.height < page.height
    assert trimmed.width == 84 and trimmed.height == 64

    seen_prompts: list[str] = []

    def handler(payload):
        seen_prompts.append(payload["messages"][-1]["content"][1]["text"])
        return r"x^2", "stop"

    layout = [
        LayoutBlock("text", (0.0, 0.0, 0.25, 0.25)),
        LayoutBlock("display_formula", (0.2, 0.1, 0.8, 0.8)),
    ]
    profile = load_profile("paddleocr_vl_18").model_copy(deep=True)
    profile.media.skip_uniform_crops = True
    runner = create_vlm_runner(
        profile,
        VlmConfig("http://mock.local/v1", crop_batch_size=1),
        detector=lambda _image: layout,
        client=_mock_client(handler),
    )
    blocks = runner.parse_page_image(page, (400.0, 200.0))
    assert seen_prompts == ["Formula Recognition:"]
    assert blocks[0].text == "" and blocks[1].text == r"x^2"


def test_latex_repair_and_otsl_optimal_width():
    repaired = parse_latex(
        r"\[\[\begin{align*} \operatorname*{m a x} \mathscr{F} = \100 \label{eq:1}\nonumber \\ \hline y &= 2 \end{align*}\]\]"
    )
    assert repaired is not None
    assert r"\begin{aligned}" in repaired and r"\end{aligned}" in repaired
    assert r"\max" in repaired and r"\mathcal{F}" in repaired
    assert "100" in repaired and r"\100" not in repaired
    assert r"\label" not in repaired and r"\nonumber" not in repaired
    assert r"\hline" not in repaired
    assert parse_latex(
        r"\operatorname{argmax}_x f + \operatorname*{arg min} g + \argmax h"
    ) == (
        r"\operatorname*{arg\,max}_x f + \operatorname*{arg\,min} g"
        r" + \operatorname*{arg\,max} h"
    )
    assert parse_latex(r"\operatorname*{arg\,max} f") == r"\operatorname*{arg\,max} f"

    noisy_otsl = (
        "<ched/>A<ched/>B<nl/>"
        "<fcel/>1<fcel/>2<ecel/><ecel/><ecel/><ecel/><nl/>"
        "<fcel/>3<fcel/>4<nl/>"
        "<fcel/>5<fcel/>6<nl/>"
    )
    table = parse_table(noisy_otsl)
    assert table is not None
    assert table.num_cols == 2 and table.num_rows == 4


def test_filter_figure_noise_and_dollar_formula_number(tmp_path: Path):
    builder = PdfBuilder()
    for i in range(5):
        page = builder.new_page(200, 400)
        page.insert_text((20, 30), f"Page {i + 1}", fontsize=12)
    pdf_path = builder.save(tmp_path / "noise.pdf")

    page_index = 0

    def detect(_image):
        nonlocal page_index
        page_index += 1
        blocks = [LayoutBlock("image", (0.85, 0.02, 0.90, 0.05))]
        if page_index == 1:
            blocks.extend(
                [
                    LayoutBlock("image", (0.1, 0.1, 0.11, 0.11)),
                    LayoutBlock("image", (0.1, 0.2, 0.9, 0.205)),
                    LayoutBlock("image", (0.1, 0.3, 0.7, 0.5)),
                    LayoutBlock("display_formula", (0.1, 0.6, 0.7, 0.66)),
                    LayoutBlock("formula_number", (0.75, 0.61, 0.9, 0.65)),
                ]
            )
        return blocks

    def handler(payload):
        prompt = payload["messages"][-1]["content"][1]["text"]
        if prompt == "Formula Recognition:":
            return r"a + b = c", "stop"
        return "$(2.1)$", "stop"

    runner = create_vlm_runner(
        VlmConfig("http://mock.local/v1", layout_batch_size=1, crop_batch_size=1),
        detector=detect,
        client=_mock_client(handler),
    )
    ir = PdfAdapter(runner, extract_diagrams=False).parse(pdf_path)
    validate_ir_contract(ir)

    figures = [e for e in ir.elements if e.type == "figure"]
    assert len(figures) == 1
    assert figures[0].page == 1 and figures[0].bbox[3] - figures[0].bbox[1] >= 70
    formulas = [e for e in ir.elements if e.type == "formula"]
    assert len(formulas) == 1
    assert formulas[0].metadata["latex"] == r"a + b = c \tag{2.1}"


def test_heading_levels_nest_numbering_schemes_across_the_document():
    def heading(text, top, height, kind="section_header"):
        return Element(
            id="",
            type=kind,
            reading_order=0,
            text=text,
            page=1,
            bbox=[50.0, top, 500.0, top + height],
        )

    headings = [
        heading("普通保険約款", 10, 30, "title"),
        heading("ご契約のしおり", 50, 20),
        heading("第1条（用語の定義）", 80, 14),
        heading("第1章　総則", 110, 20),
        heading("第1条（用語の定義）", 140, 14),
        heading("（1）保険金額", 170, 12),
        heading("第2章　補償", 200, 20),
        heading("① 対象", 260, 12),
    ]
    assign_heading_levels(headings)
    levels = [element.metadata["heading_level"] for element in headings]
    assert levels == [0, 1, 2, 1, 2, 3, 1, 4]
    outline = order_elements(headings)
    parents = {item["title"]: item["parent_id"] for item in outline}
    ids = {item["title"]: item["id"] for item in outline}
    assert parents["（1）保険金額"] == ids["第1条（用語の定義）"]
    assert parents["第2章　補償"] == ids["普通保険約款"]


def test_footnotes_link_markers_to_notes_on_the_same_or_next_page():
    def element(kind, text, page, table_id=None):
        return Element(
            id="", type=kind, reading_order=0, text=text, page=page, table_id=table_id
        )

    tables = {
        "t1": Table(
            id="t1",
            num_rows=1,
            num_cols=1,
            cells=[TableCell(row=0, col=0, text="上限※1")],
        )
    }
    elements = [
        element("text", "責任を負います（注１）。期間(注2)とします。", 1),
        element("text", "(注1) 第一回保険料を含みます。\n(注2) 応当日とします。", 1),
        element(
            "text",
            r"Results¹ by Smith$^{\dagger}$ and Lee\(^{a}\) cover 5 m² of \(x^{*}\) land*.",
            2,
        ),
        element(
            "footnote",
            "¹ First note.\n† Equal contribution.\n\\(^{a}\\) Physics.\n* Corresponding.",
            2,
        ),
        element("table", "", 3, "t1"),
        element("text", "金額※1は別です。", 3),
        element("text", "※1 翌ページの注記。", 4),
        element("text", "未定義(注3)のまま。", 4),
    ]
    link_footnotes(elements, tables)
    blocks = [_element_block(item, tables, {}, set()) for item in elements]
    assert blocks[0] == "責任を負います[^1]。期間[^2]とします。"
    assert (
        blocks[1]
        == "[^1]: (注1) 第一回保険料を含みます。\n\n[^2]: (注2) 応当日とします。"
    )
    assert (
        blocks[2]
        == r"Results[^3] by Smith[^4] and Lee[^5] cover 5 m2 of \(x^{*}\) land[^6]."
    )
    assert blocks[3] == (
        "[^3]: 1 First note.\n\n[^4]: † Equal contribution.\n\n"
        "[^5]: \\(^{a}\\) Physics.\n\n[^6]: * Corresponding."
    )
    assert "| 上限[^7] |" in blocks[4]
    assert blocks[5] == "金額[^7]は別です。"
    assert blocks[6] == "[^7]: ※1 翌ページの注記。"
    assert blocks[7] == "未定義(注3)のまま。"
    assert [item.type for item in elements] == [
        "text",
        "footnote",
        "text",
        "footnote",
        "table",
        "text",
        "footnote",
        "text",
    ]
