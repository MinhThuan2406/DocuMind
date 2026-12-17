import json
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import openpyxl
import pymupdf

from backend.parsing.pre_processing.inspect.pdf_split import (
    append_sheet_pages_with_smart_split,
)
from backend.parsing.pre_processing.inspect.xlsx_cells import (
    CellAnchors,
    _mark_cells,
    _match_cells,
)
from backend.parsing.pre_processing.normalize import convert_with_libreoffice
from backend.parsing.run import _align_xlsx_preview_pages, _xlsx_comment_anchors


class ExcelCellTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key = ("Budget", "C8")

    def test_calc_pdf_limits_parallelism_only_in_child_process(self):
        def export(cmd, *, env, **kwargs):
            self.assertEqual(env["MAX_CONCURRENCY"], "1")
            self.assertEqual(env["PATH"], os.environ["PATH"])
            self.assertEqual(os.environ["MAX_CONCURRENCY"], "4")
            output = Path(cmd[cmd.index("--outdir") + 1])
            (output / "sample.pdf").write_bytes(b"pdf")
            return CompletedProcess(cmd, 0)

        with patch.dict(os.environ, MAX_CONCURRENCY="4"), patch("subprocess.run", side_effect=export):
            convert_with_libreoffice(
                self.root / "sample.XLSX", self.root / "sample.pdf", "pdf", soffice_path="soffice"
            )

    def test_other_conversions_inherit_normal_environment(self):
        for source, target in [("sample.docx", "pdf"), ("sample.xlsx", "html")]:
            with self.subTest(source=source), patch("subprocess.run", side_effect=TimeoutError) as run:
                with self.assertRaises(TimeoutError):
                    convert_with_libreoffice(
                        self.root / source, self.root / f"sample.{target}", target, soffice_path="soffice"
                    )
                self.assertIsNone(run.call_args.kwargs.get("env"))

    def test_only_copy_marks_empty_and_merged_cells(self):
        src, dst = self.root / "input.xlsx", self.root / "probe.xlsx"
        wb = openpyxl.Workbook()
        sheet = wb.active
        sheet.title = "Budget"
        sheet.merge_cells("A1:B2")
        sheet["A1"] = "Heading"
        wb.save(src)
        before = src.read_bytes()
        markers = _mark_cells(src, dst, {self.key, ("Budget", "B2")})
        self.assertEqual(src.read_bytes(), before)
        probe = openpyxl.load_workbook(dst)
        self.addCleanup(probe.close)
        for ref, key in (("C8", self.key), ("A1", ("Budget", "B2"))):
            color = probe.active[ref].fill.fgColor.rgb[2:]
            self.assertEqual(markers[color], key)
        self.assertIsNone(probe.active["C8"].value)
        self.assertEqual(probe.active["A1"].value, "Heading")

    def test_requires_unique_marker_on_unchanged_sheet(self):
        with pymupdf.open() as pdf, pymupdf.open() as probe:
            original = pdf.new_page()
            marked = probe.new_page()
            rect = pymupdf.Rect(20, 50, 70, 65)
            marked.draw_rect(rect, color=None, fill=(1, 0, 0))
            markers = {"FF0000": self.key}
            self.assertEqual(_match_cells(original, marked, "Budget", markers), {self.key: rect})
            self.assertFalse(_match_cells(original, marked, "Other", markers))
            marked.insert_text((10, 20), "Changed")
            self.assertFalse(_match_cells(original, marked, "Budget", markers))
            original.insert_text((10, 20), "Changed")
            marked.draw_rect((125, 50, 175, 65), color=None, fill=(1, 0, 0))
            self.assertFalse(_match_cells(original, marked, "Budget", markers))
            original.draw_rect(rect, color=None, fill=(1, 0, 0))
            self.assertFalse(_match_cells(original, original, "Budget", markers))

    def test_second_page_cell_and_unresolved_comment(self):
        path = self.root / "data.json"
        preview = path.with_suffix(".pdf")
        table = {"id": "t", "type": "table", "heading_path": ["Budget"], "provenance": {}}
        comments = [
            {
                "type": "comment",
                "heading_path": ["Budget"],
                "payload": {"sheet_name": "Budget", "cell_ref": ref, "target_block_id": "t"},
                "provenance": {"bbox": [1, 1, 3, 9]},
            }
            for ref in ("C8", "A4")
        ]
        path.write_text(
            json.dumps({"document": {"parser_backend": "xml_docling"}, "blocks": [table, *comments]})
        )
        anchors = _xlsx_comment_anchors(path)
        self.assertEqual(anchors.refs, {self.key, ("Budget", "A4")})
        cells = {self.key: pymupdf.Rect(90, 180, 120, 195), ("Budget", "A4"): pymupdf.Rect(5, 90, 30, 110)}
        with pymupdf.open() as pdf, pymupdf.open() as out:
            page = pdf.new_page(width=200, height=250)
            page.insert_text((10, 30), "First")
            page.insert_text((10, 130), "Second")
            with patch(
                "backend.parsing.pre_processing.inspect.pdf_split.find_whitespace_cuts",
                return_value=(100, [(0, 100), (100, 190)]),
            ):
                append_sheet_pages_with_smart_split(pdf, 0, out, cells=cells, anchors=anchors)
            self.assertGreaterEqual(out[1].rect.width, 120)
            self.assertGreaterEqual(out[1].rect.height, 95)
            out.save(preview)
        _align_xlsx_preview_pages(path, preview, [("Budget", 1, 2)], anchors)
        blocks = json.loads(path.read_text())["blocks"]
        self.assertEqual([b["payload"]["cell_ref"] for b in blocks[1:]], ["A4", "C8"])
        self.assertEqual([b["order"] for b in blocks], [1, 2, 3])
        table, fallback, exact = [b["provenance"] for b in blocks]
        self.assertEqual((exact["page_no"], exact["bbox_source"]), (2, "cell"))
        self.assertEqual(exact["bbox"], [90, 80, 120, 95])
        self.assertEqual(exact["sheet_bbox"], [1, 1, 3, 9])
        self.assertEqual(fallback["bbox_source"], "table")
        self.assertEqual(fallback["bbox"], table["bbox"])

    @patch("backend.parsing.pre_processing.inspect.xlsx_cells._mark_cells", side_effect=OSError)
    def test_optional_export_failure_keeps_preview_available(self, mark):
        with pymupdf.open() as pdf:
            pdf.new_page()
            args = (self.root / "source.xlsx", pdf, ["Budget"])
            self.assertFalse(CellAnchors(set()).measure(*args, soffice_path=None, timeout=10))
            mark.assert_not_called()
            with self.assertLogs(level="WARNING"):
                self.assertFalse(CellAnchors({self.key}).measure(*args, soffice_path=None, timeout=10))
            mark.assert_called_once()
