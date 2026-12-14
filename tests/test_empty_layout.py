from __future__ import annotations

import io

import pytest
from PIL import Image

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src.adapters.pdf import PdfAdapter
from src.adapters.vlm import LayoutBlock, VlmConfig, create_vlm_runner
from src.markdown import ir_to_markdown
from src.models import validate_ir_contract
from src.pipeline import DocumentPipeline


def add_scan(builder, color):
    raw = io.BytesIO()
    with Image.new("RGB", (80, 100), color) as image:
        image.save(raw, "PNG")
    builder.new_page(160, 200).insert_image((0, 0, 160, 200), stream=raw.getvalue())


def runner(detector):
    httpx = pytest.importorskip("httpx")

    def reject(request):
        pytest.fail("Empty layout must not trigger crop OCR")

    return create_vlm_runner(
        VlmConfig("http://test.local/v1"),
        detector=detector,
        client=httpx.Client(transport=httpx.MockTransport(reject)),
    )


def test_mixed_empty_layout_preserves_native_text_blank_and_scan(tmp_path):
    builder = PdfBuilder()
    builder.new_page(160, 200).insert_text((10, 30), "Recover native text", fontsize=11)
    add_scan(builder, "white")
    add_scan(builder, "red")
    builder.new_page(160, 200)
    source = builder.save(tmp_path / "mixed.pdf")
    with runner(lambda image: []) as vlm:
        ir = PdfAdapter(vlm, asset_dir=tmp_path / "assets").parse(source)
    validate_ir_contract(ir)
    pages = ir.metadata.pages
    assert [p["blank"] for p in pages] == [False, True, False, True]
    assert pages[1]["route_reasons"] == pages[3]["route_reasons"] == ["blank_page"]
    assert ir.metadata.routing_summary["skipped"] == 2
    assert ir.metadata.routing_summary["native_fallback"] == 2
    assert [w["unit"] for w in ir.metadata.warnings if w["code"] == "layout_empty"] == [
        "page:1",
        "page:3",
    ]
    assert not any(
        w["code"] in {"vlm_timeout", "unreadable_page", "vlm_error"}
        for w in ir.metadata.warnings
    )
    native, figure = ir.elements
    assert native.text == "Recover native text"
    assert native.metadata["source"] == "text_layer"
    assert figure.type == "figure" and figure.page == 3
    assert figure.bbox == [0, 0, 160, 200]
    assert figure.metadata["source"] == "ocr_fallback"
    assert figure.metadata["layout_label"] == "page_image"
    md = ir_to_markdown(ir, asset_root=tmp_path)
    assert "assets/mixed_p003_fig01.png" in md
    (asset,) = list((tmp_path / "assets").glob("*.png"))
    with Image.open(asset) as im:
        assert im.width / im.height == pytest.approx(0.8, abs=0.005)
        assert im.getpixel((im.width // 2, im.height // 2)) == (255, 0, 0)


def test_empty_layout_no_assets_and_reparse_cleanup(tmp_path):
    builder = PdfBuilder()
    add_scan(builder, "black")
    source = builder.save(tmp_path / "scan.pdf")
    assets = tmp_path / "assets"
    with runner(lambda image: []) as vlm:
        ir = PdfAdapter(vlm, extract_diagrams=False).parse(source)
        assert "layout_empty" in ir.metadata.pages[0]["route_reasons"]
        assert "unreadable_page" in {w["code"] for w in ir.metadata.warnings}
        assert "vlm_fallback_used" not in {w["code"] for w in ir.metadata.warnings}
        assert not assets.exists()
        assert "assets/" not in ir_to_markdown(ir)
        adapter = PdfAdapter(vlm, asset_dir=assets, extract_diagrams=False)
        assert adapter.parse(source).elements[0].type == "figure"
        assert len(list(assets.glob("*.png"))) == 1
        blank = PdfBuilder()
        add_scan(blank, "white")
        blank.save(source)
        ir = adapter.parse(source)
        assert ir.metadata.pages[0]["blank"] and not ir.elements
        assert not ir.metadata.warnings
        assert not list(assets.glob("*.png"))


def test_shared_layout_does_not_replace_valid_figures(tmp_path):
    sources = []
    for i, color in enumerate(("red", "blue", "red", "blue")):
        builder = PdfBuilder()
        add_scan(builder, color)
        sources.append(builder.save(tmp_path / f"file{i}.pdf"))

    def detect(image):
        if image.getpixel((10, 10))[0] > 200:
            return []
        return [LayoutBlock("image", (0.25, 0.25, 0.75, 0.75))]

    with runner(detect) as vlm:
        pipeline = DocumentPipeline(
            vlm, workers=2, render_workers=2, extract_diagrams=False
        )
        results = list(
            pipeline.parse_many(sources, assets=lambda p: tmp_path / p.stem / "assets")
        )
    assert len(results) == 4
    for result in results:
        assert result.error is None
        ir = validate_ir_contract(result.ir)
        (fig,) = ir.elements
        is_fallback = sources.index(result.source) % 2 == 0
        assert fig.bbox == ([0, 0, 160, 200] if is_fallback else [40, 50, 120, 150])
        assert bool(ir.metadata.warnings) == is_fallback
        assert fig.metadata["asset_path"] in ir_to_markdown(
            ir, asset_root=tmp_path / result.source.stem
        )
    assert pipeline.metrics["layout_pages"] == 4


def test_empty_layout_keeps_bounded_render_and_visible_ink(tmp_path):
    builder = PdfBuilder()
    raw = io.BytesIO()
    with Image.new("RGB", (150, 50), "white") as image:
        image.paste("black", (1, 1, 3, 3))
        image.save(raw, "PNG")
    builder.new_page(1800, 600).insert_image((0, 0, 1800, 600), stream=raw.getvalue())
    path = builder.save(tmp_path / "wide.pdf")
    with runner(lambda image: []) as vlm:
        ir = PdfAdapter(vlm, asset_dir=tmp_path / "assets").parse(path)
    (figure,) = ir.elements
    with Image.open(tmp_path / figure.metadata["asset_path"]) as asset:
        assert asset.width == 3500
        assert asset.getpixel((45, 45)) == (0, 0, 0)
        assert asset.info["dpi"][0] == pytest.approx(140, abs=0.03)
