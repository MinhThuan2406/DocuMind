from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pymupdf

from backend.parsing.post_processing.annotate.strikethrough.source import _apply, project_strikes
from backend.parsing.post_processing.annotate.strikethrough.xml import DEL_END, DEL_START


def struck(text):
    return DEL_START + text + DEL_END


def table(markup):
    return {"id": "t", "type": "table", "payload": {"html": "<table>" + markup + "</table>"}}


class SourceStrikeTests(TestCase):
    def test_match_row_not_repeated_value(self):
        block = table("<tr><td>First</td><td>25</td></tr><tr><td>Second</td><td>25</td></tr>")
        rows = [["Second", struck("25")]]
        self.assertEqual(_apply([block], [], rows), {"t"})
        self.assertEqual(_apply([block], [], rows), set())
        markup = block["payload"]["html"]
        self.assertEqual(markup.count("<del>"), 1)
        self.assertIn("Second</td><td><del>25</del>", markup)

    def test_no_ambiguous_or_conflicting_row(self):
        row = "<tr><td>A</td><td>B</td><td>25</td></tr>"
        self.assertFalse(_apply([table(row * 2)], [], [["A", "B", struck("25")]]))
        self.assertFalse(_apply([table(row)], [], [["A", "B", struck("26")]]))

    def test_unrelated_label_and_negative_values_are_not_overwritten(self):
        block = table("<tr><td>Active</td><td>3</td><td>25</td></tr>")
        self.assertFalse(_apply([block], [], [[struck("Expired"), "3", "25"]]))
        self.assertFalse(_apply([block], [], [["Active", "3", struck("-25")]]))

    def test_partial_cell_and_float_format(self):
        block = table("<tr><td>2.45</td><td>Pending-Approved</td></tr>")
        _apply([block], [], [["2.4500000000000002", struck("Pending ") + "Approved"]])
        self.assertIn("<del>Pending</del>-Approved", block["payload"]["html"])

    def test_ocr_spacing_and_existing_marks(self):
        block = {"id": "p", "type": "paragraph", "text": "• Old power feed and ~~done~~"}
        phrases = ["Old power-feed", "done"]
        _apply([block], phrases, [])
        self.assertEqual(block["text"], "• ~~Old power feed~~ and ~~done~~")
        self.assertFalse(_apply([block], phrases, []))

    def test_pdf_without_comment_text_uses_only_strikeout(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((60, 60), "Old value and Current value")
                page.add_strikeout_annot(page.search_for("Old value"))
                page.add_highlight_annot(page.search_for("Current value"))
                doc.save(path)
            block = {
                "id": "p", "type": "paragraph", "text": "Old value and Current value",
                "provenance": {"page_no": 1},
            }
            self.assertEqual(project_strikes(path, [block]), 1)
            self.assertEqual(block["text"], "~~Old value~~ and Current value")
