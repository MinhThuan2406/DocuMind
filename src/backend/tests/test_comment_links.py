from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import openpyxl
import pymupdf
from openpyxl.comments import Comment

from backend.parsing.post_processing.annotate.notes import docx, pptx, xlsx
from backend.parsing.post_processing.annotate.notes.schema import CommentItem


def block(kind, page, text="", box=None, sheet=None):
    return {
        "type": kind,
        "text": text,
        "heading_path": [sheet] if sheet else [],
        "provenance": {"page_no": page, "bbox": box},
        "payload": {},
    }


class CommentLinkTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_word_comment_on_continued_table_keeps_physical_page(self):
        path = self.root / "sample.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((60, 60), "Batch 101")
            pdf.save(path)
        table = block("table", 1, box=[40, 200, 300, 700])
        table["provenance"].update(page_end=2, extra_bboxes=[{"page_no": 2, "bbox": [40, 30, 300, 80]}])
        doc = {"blocks": [table, block("caption", 2, box=[40, 90, 300, 110])]}
        item = CommentItem("1", "Reviewer", "", "Verify", anchor_text="Batch 101")
        with patch.object(docx, "extract_docx_comments", return_value=[item]):
            [(_, index, page, box)] = docx.link_docx_comments(doc, "sample.docx", pdf_path=path)
        self.assertEqual((index, page), (0, 2))
        self.assertLess(box[3], 80)

    def test_slide_selection_beats_shape_and_host_on_both_backends(self):
        item = CommentItem(
            "1", "Reviewer", "", "Verify", page_no=1, anchor_text="Final rate",
            host_text="First paragraph Final rate", norm_box=(0, 0, 1, 1),
        )
        doc = {
            "pages": [{"page_no": 1, "width": 100, "height": 100}],
            "blocks": [
                block("paragraph", 1, "First paragraph", [0, 0, 100, 80]),
                block("paragraph", 1, "Final rate", [0, 80, 100, 100]),
                block("paragraph", 2, "Final rate"),
            ],
        }
        with patch.object(pptx, "extract_pptx_notes_and_comments", return_value=([item], [])):
            for backend in ("xml_docling", "pdf_paddle"):
                with self.subTest(backend=backend):
                    doc["document"] = {"parser_backend": backend}
                    linked, _ = pptx.link_pptx_notes_and_comments(doc, "sample.pptx")
                    self.assertEqual(linked[0][1:], (1, 1, [0, 80, 100, 100]))
            doc["blocks"][0]["text"] += " Final rate"
            linked, _ = pptx.link_pptx_notes_and_comments(doc, "sample.pptx")
            self.assertEqual(linked[0][1], 0)

    def test_empty_cell_next_to_figure_uses_merged_label_in_its_sheet(self):
        path = self.root / "sample.xlsx"
        wb = openpyxl.Workbook()
        sheet = wb.active
        sheet.title = "Q-1"
        sheet.merge_cells("A9:C9")
        sheet["A9"] = "Revenue"
        sheet["D11"].comment = Comment("Review trend", "Reviewer")
        wb.save(path)
        wb.close()
        doc = {"blocks": [
            block("table", 1, sheet="Q1"),
            block("caption", 2, "Revenue", sheet="Q-1"),
            block("figure", 2, sheet="Q-1"),
        ]}
        doc["blocks"][2]["payload"]["caption"] = "Revenue"
        [(_, index, page, _)] = xlsx.link_xlsx_comments(doc, path)
        self.assertEqual((index, page), (2, 2))

    def test_missing_sheet_never_uses_a_foreign_table(self):
        item = CommentItem("1", "Reviewer", "", "Verify", sheet_name="Sales")
        doc = {"blocks": [block("table", 1, sheet="Costs")]}
        with patch.object(xlsx, "extract_xlsx_comments", return_value=[item]):
            [(_, index, page, _)] = xlsx.link_xlsx_comments(doc, "sample.xlsx")
            self.assertIsNone(index)
            self.assertIsNone(page)
            heading = block("heading", 2, "Sales", sheet="Sales")
            heading["provenance"]["source_label"] = "sheet"
            doc["blocks"].append(heading)
            [(_, index, page, _)] = xlsx.link_xlsx_comments(doc, "sample.xlsx")
            self.assertEqual((index, page), (1, 2))
