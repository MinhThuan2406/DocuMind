import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pymupdf

from backend.parsing.parser.unify.utils import SCHEMA_VERSION
from backend.parsing.post_processing.quality.run import run_quality
from backend.parsing.post_processing.quality.validate import validate_document


def block(order=1, kind="paragraph", **payload):
    return {
        "id": f"b_{order:04d}",
        "order": order,
        "type": kind,
        "text": "Title",
        "heading_path": [],
        "payload": payload,
        "provenance": {"page_no": 1, "bbox": [0, 0, 100, 200]},
    }


class QualityTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = {
            "schema_version": SCHEMA_VERSION,
            "document": {
                "doc_id": "example",
                "source_file": "example.pdf",
                "source_format": "pdf",
                "parser_backend": "pdf_paddle",
                "num_pages": 1,
            },
            "pages": [{"page_no": 1, "width": 100, "height": 200}],
            "blocks": [block()],
        }

    def report(self, *blocks):
        doc = {**self.doc, "blocks": list(blocks)} if blocks else self.doc
        return validate_document(doc, self.root)

    def test_valid_report_does_not_change_input(self):
        saved = deepcopy(self.doc)
        result = self.report()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(saved, self.doc)

    def test_duplicate_id_is_distinct_from_reading_order(self):
        first, second = block(1), block(2)
        first["id"], second["id"] = second["id"], first["id"]
        self.assertEqual(self.report(first, second)["status"], "ok")
        result = self.report(first, first)
        self.assertEqual(result["by_code"], {"duplicate_block_id": 1, "invalid_reading_order": 1})
        self.assertEqual(result["warnings"][0]["field"], "blocks[1].id")

    def test_boxes_and_extra_pages(self):
        for box, code in (
            ([0, 0, 101, 200], "bbox_out_of_bounds"),
            ([0, 0, 0, 2], "invalid_bbox"),
            ([0, 0, float("nan"), 2], "invalid_bbox"),
            (None, "missing_bbox"),
        ):
            with self.subTest(box=box):
                item = block()
                item["provenance"]["bbox"] = box
                self.assertEqual(self.report(item)["by_code"], {code: 1})
        item = block()
        item["provenance"].update(page_end=2, extra_bboxes=[{"page_no": 2, "bbox": [0, 0, 8, 7]}])
        self.assertEqual(self.report(item)["by_code"], {"invalid_page_end": 1, "invalid_page_ref": 1})
        self.doc["document"]["num_pages"] = 2
        self.doc["pages"].append({"page_no": 2, "width": 7, "height": 20})
        result = self.report(item)
        self.assertEqual(result["by_code"], {"bbox_out_of_bounds": 1})
        self.assertEqual(result["warnings"][0]["page_no"], 2)

    def test_slide_notes_and_sheet_headers_have_no_box(self):
        slide = block(kind="comment")
        slide["provenance"].update(source_label="pptx_slide_comment", bbox=None)
        note = block(2, "note")
        note["provenance"]["bbox"] = None
        sheet = block(3, "heading", level=1)
        sheet["provenance"].update(source_label="sheet", bbox=None)
        sheet["heading_path"] = ["Title"]
        self.assertEqual(self.report(slide, note, sheet)["status"], "ok")

    def test_comment_cannot_reference_another_sheet(self):
        target = block(kind="heading", level=1, comment_ids=["b_0002"])
        target["text"] = "Costs"
        target["heading_path"] = ["Costs"]
        comment = block(2, "comment", target_block_id=target["id"], sheet_name="Sales", cell_ref="B2")
        comment["heading_path"] = ["Costs"]
        self.assertEqual(self.report(target, comment)["by_code"], {"comment_sheet_mismatch": 1})
        comment["payload"]["sheet_name"] = "Costs"
        self.assertEqual(self.report(target, comment)["status"], "ok")

    def test_comment_links_and_table_anchor(self):
        target = block(comment_ids=["b_0002"])
        comment = block(2, "comment", target_block_id=target["id"], cell_ref="B2")
        self.assertEqual(self.report(target, comment)["status"], "ok")
        comment["provenance"]["bbox_source"] = "table"
        result = self.report(target, comment)
        self.assertEqual(result["status"], "warning")
        self.assertEqual(result["by_code"], {"table_level_anchor": 1})
        self.assertEqual(result["warnings"][0]["block_id"], comment["id"])
        comment["payload"]["target_block_id"] = "missing"
        result = self.report(target, comment)
        self.assertEqual(result["error_count"], 2)
        self.assertEqual(result["warning_count"], 1)
        self.assertIn("invalid_comment_ref", result["by_code"])
        self.assertIn("invalid_block_ref", result["by_code"])

    def test_heading_and_nested_marker(self):
        heading = block(kind="heading", level=3)
        heading["heading_path"] = ["Title"]
        child = block(2, "list", items=[{"text": "⟦DEL⟧draft⟦/DEL⟧"}])
        result = self.report(heading, child)
        self.assertEqual(
            result["by_code"], {"heading_level_jump": 1, "heading_path_mismatch": 1, "internal_marker": 1}
        )
        self.assertEqual(result["warnings"][-1]["field"], "blocks[1].payload.items[0].text")
        self.assertIn("invalid_heading", self.report(block(kind="heading", level=7))["by_code"])

    def test_images_are_local_to_document(self):
        for name in ("missing.png", "../outside.png", None):
            result = self.report(block(kind="figure", image_path=name))
            self.assertEqual(result["by_code"], {"missing_image": 1})
        (self.root / "figure.png").touch()
        self.assertEqual(self.report(block(kind="figure", image_path="figure.png"))["status"], "ok")

    def test_table_spans_and_nested_table(self):
        valid = '<table><tr><th rowspan="2">A</th><th colspan="2">B</th></tr><tr><td>C</td><td>D</td></tr></table>'
        nested = "<table><tr><td>" + valid + "</td></tr></table>"
        self.assertEqual(self.report(block(kind="table", html=nested))["status"], "ok")
        for attr in ('rowspan="3"', 'colspan="0"', 'rowspan="-2"', 'colspan="abc"'):
            with self.subTest(attr=attr):
                result = self.report(block(kind="table", html=valid.replace('rowspan="2"', attr)))
                self.assertIn("invalid_table_span", result["by_code"])
        overlap = '<table><tr><td>A</td><td rowspan="2">B</td></tr><tr><td colspan="2">C</td></tr></table>'
        self.assertIn("overlapping_cells", self.report(block(kind="table", html=overlap))["by_code"])
        self.assertEqual(self.report(block(kind="table", markdown="| A |"))["status"], "ok")

    def test_malformed_fields_produce_findings(self):
        self.doc.update(blocks=[None, {"id": [], "payload": [], "type": {}}], pages=[{}])
        result = self.report()
        self.assertEqual(result["status"], "error")
        self.assertIn("missing_block_id", result["by_code"])
        self.assertIn("invalid_page", result["by_code"])

    def test_reflowable_document_does_not_require_geometry(self):
        self.doc["document"].update(source_format="md", parser_backend="xml_docling", num_pages=None)
        self.doc["pages"] = []
        self.doc["blocks"][0]["provenance"] = {}
        self.assertEqual(self.report()["status"], "ok")

    def test_persisted_report_checks_pdf_count_and_replaces_stale_results(self):
        path = self.root / "example.json"
        path.write_text(json.dumps(self.doc))
        pdf_path = self.root / "example.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page()
            pdf.save(pdf_path)
        summary = run_quality(path, pdf_path)
        self.assertIn("page_count_mismatch", summary["by_code"])
        self.assertNotIn("warnings", summary)
        self.assertEqual(run_quality(path, pdf_path), summary)
        actual = json.loads(path.read_text())
        self.assertEqual(len(actual["quality"]["warnings"]), summary["error_count"])
        self.assertEqual(actual["blocks"], self.doc["blocks"])
        self.assertEqual(run_quality(path)["status"], "ok")
