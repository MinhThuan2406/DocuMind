from __future__ import annotations

from pathlib import Path

import pytest

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src import cli
from src.adapters.vlm import DEFAULT_VLM_PROFILE, VlmBlock
from src.models import UnifiedDocumentIR, validate_ir_contract


def _pdf(path: Path, text: str = "1 Overview") -> Path:
    builder = PdfBuilder()
    page = builder.new_page(200, 200)
    page.insert_text((20, 35), text, fontsize=14, bold=True)
    return builder.save(path)


def test_cli_single_pdf_native_fallback_writes_ir_and_markdown(
    tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    source = _pdf(tmp_path / "sample.pdf", "Native paragraph")
    out_dir = tmp_path / "out"

    cli.main([str(source), "-o", str(out_dir), "--no-diagrams"])

    ir_file = out_dir / "sample.ir.json"
    md_file = out_dir / "sample.md"
    assert ir_file.is_file() and md_file.is_file()
    ir = validate_ir_contract(
        UnifiedDocumentIR.model_validate_json(ir_file.read_bytes())
    )
    assert ir.metadata.parser == "pdf-text-layer"
    assert "Native paragraph" in md_file.read_text(encoding="utf-8")
    assert "OK sample.pdf" in capsys.readouterr().out


def test_cli_directory_batch_reuses_vlm_runner_and_isolates_outputs(
    tmp_path: Path, monkeypatch
):
    inputs = tmp_path / "pdfs"
    inputs.mkdir()
    _pdf(inputs / "a.pdf", "Doc A")
    _pdf(inputs / "b.pdf", "Doc B")
    out_dir = tmp_path / "out"

    created: list[tuple] = []

    class FakeRunner:
        parser_name = "paddleocr-vl-1.8"
        model_name = "PaddlePaddle/PaddleOCR-VL-1.8"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def parse_page_image(self, image, size, preflight=None, *, text_layer=None):
            return [
                VlmBlock("text", (15.0, 20.0, 180.0, 50.0), "Body text"),
                VlmBlock("image", (20.0, 70.0, 150.0, 140.0), ""),
            ]

    def fake_factory(profile, config):
        created.append((profile, config))
        return FakeRunner()

    monkeypatch.setattr(cli, "create_vlm_runner", fake_factory)

    cli.main(
        [
            str(inputs),
            "-o",
            str(out_dir),
            "--endpoint",
            "http://mock.local/v1",
            "--layout-batch",
            "6",
            "--crop-batch",
            "24",
            "--image-format",
            "jpeg",
            "--no-diagrams",
        ]
    )

    assert len(created) == 1
    profile, cfg = created[0]
    assert profile == DEFAULT_VLM_PROFILE
    assert cfg.base_url == "http://mock.local/v1"
    assert cfg.layout_batch_size == 6
    assert cfg.crop_batch_size == 24
    assert cfg.image_format == "jpeg"

    for stem in ("a", "b"):
        doc_dir = out_dir / stem
        ir = validate_ir_contract(
            UnifiedDocumentIR.model_validate_json(
                (doc_dir / f"{stem}.ir.json").read_bytes()
            )
        )
        assert ir.metadata.parser == "paddleocr-vl-1.8"
        assert (doc_dir / f"{stem}.md").is_file()
        assert list((doc_dir / "assets").glob("*.png"))


def test_cli_flags_no_markdown_and_no_assets(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    source = _pdf(tmp_path / "only_ir.pdf")
    out_dir = tmp_path / "out"

    cli.main(
        [
            str(source),
            "-o",
            str(out_dir),
            "--no-diagrams",
            "--no-assets",
            "--no-markdown",
        ]
    )

    assert (out_dir / "only_ir.ir.json").is_file()
    assert not (out_dir / "only_ir.md").exists()
    assert not (out_dir / "assets").exists()


def test_cli_rejects_missing_or_non_pdf_input(tmp_path: Path):
    note = tmp_path / "notes.txt"
    note.write_text("hi", encoding="utf-8")
    for bad in (tmp_path / "missing.pdf", note):
        with pytest.raises(SystemExit) as exc:
            cli.main([str(bad), "-o", str(tmp_path / "out")])
        assert exc.value.code == 1
