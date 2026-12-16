from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from lxml import html

from backend.parsing.post_processing.structure.table import merge_multipage_tables


def word_cell(*lines):
    direction = '<w:tcPr><w:textDirection w:val="tbRlV"/></w:tcPr>' if len(lines) > 1 else ""
    text = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in lines)
    return f"<w:tc>{direction}{text}</w:tc>"


def word_table():
    header = "".join(word_cell(value) for value in ("Route", "A", "B", "C", "D", "Status"))
    numbers = "".join(word_cell(value) for value in ("92", "78", "64", "48"))
    row = word_cell("Express", "Line", "One") + numbers + word_cell("On", "Time", "Today")
    grid = "<w:gridCol/>" * 6
    return f"<w:tbl><w:tblGrid>{grid}</w:tblGrid><w:tr>{header}</w:tr><w:tr>{row}</w:tr></w:tbl>"


def fragment(page, cells):
    markup = "".join(f"<td>{cell}</td>" for cell in cells)
    return {
        "type": "table",
        "provenance": {"page_no": page, "bbox": [10, 65, 90, 95] if page == 1 else [10, 5, 90, 50]},
        "payload": {"html": f"<table><tr>{markup}</tr></table>"},
    }


class WordTableTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "source.docx"
        self.pages = [{"page_no": page, "height": 100} for page in (1, 2)]
        self.blocks = [
            fragment(1, ["Route", "A", "B", "C", "D", "Status"]),
            fragment(2, ["One", "Line", "Express", "92", "78", "64", "48", "Today", "Time", "On"]),
        ]

    def write_source(self, tables):
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xml = f'<w:document xmlns:w="{ns}"><w:body>{tables}</w:body></w:document>'
        with ZipFile(self.path, "w") as archive:
            archive.writestr("word/document.xml", xml)

    def test_recovers_columns_and_keeps_both_page_regions(self):
        self.write_source(word_table())
        [table] = merge_multipage_tables(self.blocks, self.pages, docx_path=self.path)
        rows = html.fromstring(table["payload"]["html"]).xpath(".//tr")
        self.assertEqual([len(row) for row in rows], [6, 6])
        self.assertEqual(
            [cell.text for cell in rows[1]], ["Express Line One", "92", "78", "64", "48", "On Time Today"]
        )
        self.assertEqual(table["provenance"]["page_end"], 2)
        self.assertEqual(table["provenance"]["extra_bboxes"], [{"page_no": 2, "bbox": [10, 5, 90, 50]}])

    def test_corrects_one_ocr_letter_in_reversed_label_but_never_a_digit(self):
        self.write_source(word_table())
        part = self.blocks[1]["payload"]
        part["html"] = part["html"].replace("Line", "L1ne")
        self.assertEqual(len(merge_multipage_tables(self.blocks, self.pages, docx_path=self.path)), 2)
        part["html"] = part["html"].replace("L1ne", "Lxne")
        [table] = merge_multipage_tables(self.blocks, self.pages, docx_path=self.path)
        self.assertIn("Express Line One", table["payload"]["html"])

    def test_no_guess_when_grid_or_values_are_uncertain(self):
        source = word_table()
        for xml in (
            source * 2,
            source.replace(">92<", ">29<"),
            source.replace("tbRlV", "lrTb"),
            source.replace("<w:tcPr>", '<w:tcPr><w:gridSpan w:val="2"/>'),
            "<broken>",
        ):
            with self.subTest(xml=xml):
                self.write_source(xml)
                self.assertEqual(len(merge_multipage_tables(self.blocks, self.pages, docx_path=self.path)), 2)

    def test_no_source_or_unrelated_page_geometry_preserves_fragments(self):
        self.assertEqual(len(merge_multipage_tables(self.blocks, self.pages)), 2)
        self.write_source(word_table())
        self.blocks[1]["provenance"]["bbox"] = [10, 70, 90, 90]
        self.assertEqual(len(merge_multipage_tables(self.blocks, self.pages, docx_path=self.path)), 2)

    def test_matching_columns_still_use_standard_merge(self):
        self.blocks[1] = fragment(2, ["Route 1", "1", "2", "3", "4", "On time"])
        [table] = merge_multipage_tables(self.blocks, self.pages)
        self.assertEqual(table["payload"]["html"].count("<tr>"), 2)
