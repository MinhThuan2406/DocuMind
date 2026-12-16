import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import pymupdf

from backend.parsing.post_processing.annotate.notes.docx import link_docx_comments
from backend.parsing.post_processing.annotate.notes.schema import CommentItem
from backend.parsing.post_processing.annotate.strikethrough.pdf import run as strike
from backend.parsing.post_processing.structure.heading import assign_heading_levels
from backend.parsing.run import parse


def heading(text, label="paragraph_title", level=1, backend="pdf_paddle"):
    return {
        "type": "heading",
        "text": text,
        "provenance": {"source_backend": backend, "source_label": label},
        "payload": {"level": level},
    }


class HeadingTests(TestCase):
    def test_sparse_ranks_preserve_siblings_and_rebuild_paths(self):
        blocks = [
            heading("1.2 Prior section"),
            heading("New document", "doc_title"),
            heading("I. Introduction"),
            heading("II. Findings"),
            {"type": "paragraph", "text": "Body"},
            heading("第1章 総則"),
            heading("第1条 目的"),
            heading("第2条 条件"),
        ]
        assign_heading_levels(blocks)
        self.assertEqual(
            [b["payload"]["level"] for b in blocks if b["type"] == "heading"], [1, 1, 2, 2, 1, 2, 2]
        )
        self.assertEqual(blocks[4]["heading_path"], ["New document", "II. Findings"])
        self.assertEqual(blocks[-1]["heading_path"], ["第1章 総則", "第2条 条件"])

    def test_sheet_roots_and_native_levels_survive(self):
        blocks = [
            heading("Finance", "sheet", backend="xml_docling"),
            heading("1.2 Sales"),
            heading("1.3 Costs"),
        ]
        assign_heading_levels(blocks)
        self.assertEqual(blocks[-1]["heading_path"], ["Finance", "1.3 Costs"])
        self.assertEqual(blocks[-1]["payload"]["level"], 2)
        native = heading("Native", level=4, backend="xml_docling")
        assign_heading_levels([native, heading("New document", "doc_title")])
        self.assertEqual(native["payload"]["level"], 4)

    def test_deep_headings_stay_within_six_levels(self):
        blocks = [heading(".".join(["1"] * depth) + " Section") for depth in range(1, 9)]
        assign_heading_levels(blocks)
        self.assertEqual([b["payload"]["level"] for b in blocks], [1, 2, 3, 4, 5, 6, 6, 6])
        self.assertEqual(len(blocks[-1]["heading_path"]), 6)


class PdfAnnotationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pdf = Path(tmp.name) / "sample.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=200, height=200)
            page.insert_text((20, 35), "obsolete")
            page.add_strikeout_annot(page.search_for("obsolete")[0])
            pdf.save(self.pdf)
        self.doc = {
            "pages": [{"page_no": 1, "width": 200, "height": 200}],
            "blocks": [
                {
                    "type": "paragraph",
                    "text": "obsolete",
                    "provenance": {"page_no": 1, "bbox": [10, 10, 120, 45]},
                },
                {"type": "formula", "text": "x", "provenance": {"page_no": 1, "bbox": [10, 70, 120, 120]}},
            ],
        }

    @patch("backend.parsing.post_processing.annotate.notes.docx.extract_docx_comments")
    def test_image_only_comment_requires_unique_author_and_position(self, extract):
        item = CommentItem("1", "Reviewer", "", "", image_paths=["image.png"])
        extract.return_value = [item]
        entry = {"page_no": 1, "x_pt": 25, "y_pt": 80, "text": "/", "author": "Reviewer", "anchor": "/"}
        sidecar = self.pdf.with_suffix(".word_comments.json")

        def resolve(entries):
            sidecar.write_text(json.dumps(entries))
            return link_docx_comments(self.doc, "sample.docx", pdf_path=self.pdf)[0]

        self.assertEqual(resolve([entry])[1:], (1, 1, [25, 80, 45, 92]))
        for entries in ([entry, entry], [dict(entry, author="Other")], [dict(entry, anchor="Different")]):
            self.assertIsNone(resolve(entries)[1])
        extract.return_value = [item, CommentItem("2", "Reviewer", "", "", image_paths=["other.png"])]
        self.assertIsNone(resolve([entry])[1])

    @patch("backend.parsing.post_processing.annotate.notes.docx.extract_docx_comments")
    def test_vertical_anchor_uses_pdf_text_instead_of_shifted_com_pin(self, extract):
        extract.return_value = [CommentItem("1", "Reviewer", "", "Review", anchor_text="ABCD")]
        entry = {"page_no": 1, "x_pt": 25, "y_pt": 50, "text": "Review", "author": "Reviewer"}
        self.pdf.with_suffix(".word_comments.json").write_text(json.dumps([entry]))
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=200, height=200)
            page.insert_text((25, 90), "A\nB\nC\nD")
            expected = list(page.get_text("blocks")[0][:4])
            pdf.save(self.pdf)
        links = link_docx_comments(self.doc, "sample.docx", pdf_path=self.pdf)
        self.assertEqual(links[0][1:3], (1, 1))
        for actual, value in zip(links[0][3], expected, strict=True):
            self.assertAlmostEqual(actual, value, places=2)

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "  "})
    def test_local_vector_detection_without_openrouter(self):
        with (
            patch.object(strike, "_create_llm_client") as client,
            patch.object(strike, "crop_block_image") as crop,
        ):
            stats = strike.annotate_pdf_strikethrough(self.doc, self.pdf)
            self.assertEqual(stats["direct_wrapped"], 1)
            self.assertEqual(self.doc["blocks"][0]["text"], "~~obsolete~~")
            self.assertEqual(stats["vision_annotated"], 0)
            client.assert_not_called()
            crop.assert_not_called()

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"})
    def test_vision_requires_opt_in_even_with_key(self):
        with patch.object(strike, "_create_llm_client") as client:
            strike.annotate_pdf_strikethrough(self.doc, self.pdf, allow_vision=False)
            client.assert_not_called()

    def test_pipeline_keeps_local_strikes_when_vlm_is_unavailable_or_disabled(self):
        page = {
            "page_index": 0,
            "width": 200,
            "height": 200,
            "parsing_res_list": [
                {"block_label": "text", "block_content": "obsolete", "block_bbox": [10, 10, 120, 45]},
                {"block_label": "formula", "block_content": "x", "block_bbox": [10, 70, 120, 120]},
            ],
        }
        for enabled, key in ((True, ""), (False, "test-key")):
            env = {"PADDLE_URL": "test", "OPENROUTER_API_KEY": key, "ENABLE_STRIKETHROUGH": "1"}
            with (
                self.subTest(enabled=enabled),
                patch.dict(os.environ, env),
                patch("backend.parsing.parser.pdf_paddle._send_pdf_chunk", return_value=[page]),
                patch("backend.parsing.run.enrich") as enrich,
                patch.object(strike, "crop_block_image") as crop,
                patch.object(strike, "_create_llm_client") as client,
            ):
                result = parse(self.pdf, outputs_root=self.pdf.parent / "outputs", do_enrich=enabled)
                doc = json.loads(result.unified_json_path.read_text(encoding="utf-8"))
                self.assertIn("~~obsolete~~", [b["text"] for b in doc["blocks"]])
                enrich.assert_not_called()
                client.assert_not_called()
                crop.assert_not_called()

    def test_enabled_vision_still_uses_client(self):
        with (
            patch.object(strike, "_create_llm_client") as client,
            patch.object(strike, "has_strike_cv", return_value=True),
            patch.object(
                strike, "annotate_block_with_vlm_async", new_callable=AsyncMock, return_value=True
            ) as vision,
        ):
            client.return_value.aio.aclose = AsyncMock()
            stats = strike.annotate_pdf_strikethrough(self.doc, self.pdf, api_key="test-key")
            self.assertEqual(stats["vision_annotated"], 1)
            vision.assert_awaited_once()
            client.return_value.aio.aclose.assert_awaited_once()
