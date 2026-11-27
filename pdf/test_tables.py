import inspect
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

import pdf.ir as ir_mod  # noqa: E402
from pdf._test_pdf import TestPdfBuilder  # noqa: E402
from pdf.backends import DiagramExtractor, RunStats, TableExtractor, get, register, registered, reset_cache  # noqa: E402
from pdf.backends.table_auto import AutoTableExtractor, _row_y_spans_pt, refine_table_headers  # noqa: E402
from pdf.backends.tatr_onnx import objects_to_table, table_to_html  # noqa: E402
from pdf.eval.tables import teds_score  # noqa: E402
from pdf.models import ExtractedTable, FigureBox, TableCell  # noqa: E402
from pdf.ocr.types import OcrLine  # noqa: E402
from pdf.tables import extract_tables_on_page  # noqa: E402


def test_objects_to_table_grid_headers_and_merged_cells():
    # 3x3 table in a 300x180 crop: row 0 is header with col 1-2 merged; col 0 rows 1-2 merged.
    objects = [
        ("table", (0.0, 0.0, 300.0, 180.0), 0.99),
        ("table column", (0.0, 0.0, 98.0, 180.0), 0.96),
        ("table column", (102.0, 0.0, 198.0, 180.0), 0.95),
        ("table column", (202.0, 0.0, 300.0, 180.0), 0.94),
        # Duplicate overlapping row should be deduplicated cleanly.
        ("table row", (0.0, 0.0, 300.0, 58.0), 0.97),
        ("table row", (0.0, 4.0, 300.0, 56.0), 0.70),
        ("table row", (0.0, 62.0, 300.0, 118.0), 0.95),
        ("table row", (0.0, 122.0, 300.0, 180.0), 0.93),
        ("table column header", (0.0, 0.0, 300.0, 58.0), 0.96),
        ("table spanning cell", (102.0, 0.0, 300.0, 58.0), 0.92),
        ("table spanning cell", (0.0, 62.0, 98.0, 180.0), 0.90),
    ]
    tokens = [
        ("Metric", (10.0, 15.0, 55.0, 30.0)),
        ("Values", (150.0, 15.0, 210.0, 30.0)),
        ("GroupA", (20.0, 90.0, 70.0, 110.0)),
        ("10", (130.0, 75.0, 150.0, 95.0)),
        ("20", (230.0, 75.0, 250.0, 95.0)),
        ("30", (130.0, 135.0, 150.0, 155.0)),
        ("40", (230.0, 135.0, 250.0, 155.0)),
    ]
    tbl = objects_to_table(objects, (300, 180), (0.0, 0.0, 300.0, 180.0), tokens)
    assert tbl.num_rows == 3 and tbl.num_cols == 3
    assert len(tbl.cells) == 7

    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 0)].text == "Metric" and by_rc[(0, 0)].is_header
    assert by_rc[(0, 1)].colspan == 2 and by_rc[(0, 1)].rowspan == 1 and by_rc[(0, 1)].text == "Values"
    assert by_rc[(1, 0)].rowspan == 2 and by_rc[(1, 0)].colspan == 1 and by_rc[(1, 0)].text == "GroupA"
    assert by_rc[(2, 2)].text == "40" and not by_rc[(2, 2)].is_header

    out_html = table_to_html(tbl)
    assert '<th colspan="2">Values</th>' in out_html
    assert '<td rowspan="2">GroupA</td>' in out_html


def test_teds_metric_exact_and_span_difference():
    gt = '<table><tr><td>A</td><td colspan="2">B</td></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>'
    same = "<table><tr><th>A</th><th colspan='2'>B</th></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>"
    unmerged = "<table><tr><td>A</td><td>B</td><td></td></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>"
    assert teds_score(same, gt, structure_only=True) == 1.0
    assert teds_score(same, gt, structure_only=False) == 1.0
    assert 0.5 < teds_score(unmerged, gt, structure_only=True) < 1.0


def test_pdfplumber_table_extractor_and_extract_ir_tables_true():
    assert "tatr-onnx" in registered("table") and "pdfplumber" in registered("table")

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "tbl.pdf"
        b = TestPdfBuilder()
        page = b.new_page(width=400, height=300)
        # Draw a crisp 3x3 grid (8 lines >= MIN_CANDIDATE_DRAWINGS).
        for x in (40, 120, 200, 280):
            page.draw_line((x, 50), (x, 170), width=0.5)
        for y in (50, 90, 130, 170):
            page.draw_line((40, y), (280, y), width=0.5)
        page.insert_text((50, 74), "Key", fontsize=10)
        page.insert_text((130, 74), "Val", fontsize=10)
        page.insert_text((210, 74), "Unit", fontsize=10)
        page.insert_text((50, 114), "Alpha", fontsize=10)
        page.insert_text((130, 114), "42", fontsize=10)
        page.insert_text((210, 114), "ms", fontsize=10)
        page.insert_text((50, 154), "Beta", fontsize=10)
        page.insert_text((130, 154), "99", fontsize=10)
        page.insert_text((210, 154), "kb", fontsize=10)
        b.save(pdf_path)

        import pdf.figures as figures_mod

        orig_detect = figures_mod.detect_figures
        figures_mod.detect_figures = lambda _p, pages, **_kw: {
            p: [FigureBox((38.0, 48.0, 282.0, 172.0), "table", "layout_table", 0.95)] for p in pages
        }
        try:
            ir = ir_mod.extract_ir(pdf_path, figures=True, ocr=False, tables=True, table_backend="pdfplumber")
        finally:
            figures_mod.detect_figures = orig_detect

    assert json.loads(json.dumps(ir)) == ir
    assert len(ir["tables"]) == 1
    tbl = ir["tables"][0]
    assert tbl["id"] == "tbl_0001"
    assert tbl["num_rows"] == 3 and tbl["num_cols"] == 3
    assert [c["text"] for c in tbl["cells"]] == ["Key", "Val", "Unit", "Alpha", "42", "ms", "Beta", "99", "kb"]

    tbl_elems = [e for e in ir["elements"] if e["type"] == "table"]
    assert len(tbl_elems) == 1
    assert tbl_elems[0]["metadata"]["table_id"] == "tbl_0001"
    assert tbl_elems[0]["text"] == "[Table tbl_0001: 3x3]"

    # Custom TableExtractor via registry works cleanly through extract_ir.
    class _FakeTableExtractor:
        name = "fake_tbl"
        last_stats = None

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            del image, tokens
            return objects_to_table(
                [
                    ("table row", (0.0, 0.0, 100.0, 50.0), 0.9),
                    ("table column", (0.0, 0.0, 100.0, 50.0), 0.9),
                ],
                (100, 50),
                table_bbox_pt,
                [("OnlyCell", (10.0, 10.0, 50.0, 30.0))],
            )

    register("table", "fake_tbl", lambda **_kw: _FakeTableExtractor())
    assert "fake_tbl" in registered("table")


def test_pdfplumber_merged_cells_rowspan_and_colspan():
    import pdfplumber
    from pdf.backends import get
    from pdf.tables import extract_tables_on_page

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "merged.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        # 3x3 grid: row 0 merges cols 1..2; col 0 merges rows 1..2.
        p.draw_line((40, 50), (280, 50), width=0.5)
        p.draw_line((40, 90), (280, 90), width=0.5)
        p.draw_line((120, 130), (280, 130), width=0.5)
        p.draw_line((40, 170), (280, 170), width=0.5)
        p.draw_line((40, 50), (40, 170), width=0.5)
        p.draw_line((120, 50), (120, 170), width=0.5)
        p.draw_line((200, 90), (200, 170), width=0.5)
        p.draw_line((280, 50), (280, 170), width=0.5)
        p.insert_text((50, 74), "Hdr", fontsize=10)
        p.insert_text((160, 74), "WideSpan", fontsize=10)
        p.insert_text((50, 114), "TallSpan", fontsize=10)
        p.insert_text((135, 114), "A1", fontsize=10)
        p.insert_text((215, 114), "B1", fontsize=10)
        p.insert_text((135, 154), "A2", fontsize=10)
        p.insert_text((215, 154), "B2", fontsize=10)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            tables = extract_tables_on_page(
                doc.pages[0],
                [(38.0, 48.0, 282.0, 172.0)],
                extractor=get("table", "pdfplumber"),
            )
    tbl = tables[0]
    assert tbl.num_rows == 3 and tbl.num_cols == 3
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 1)].text == "WideSpan" and by_rc[(0, 1)].colspan == 2 and by_rc[(0, 1)].rowspan == 1
    assert by_rc[(1, 0)].text == "TallSpan" and by_rc[(1, 0)].rowspan == 2 and by_rc[(1, 0)].colspan == 1
    assert all(c.col + c.colspan <= tbl.num_cols and c.row + c.rowspan <= tbl.num_rows for c in tbl.cells)


def test_auto_backend_registration_protocol_and_defaults():
    assert "auto" in registered("table")
    ext = get("table", "auto")
    assert ext.name == "auto"
    assert ext.last_stats is None
    assert isinstance(ext, TableExtractor)
    assert inspect.signature(ir_mod.extract_ir).parameters["table_backend"].default == "auto"
    assert inspect.signature(ir_mod.extract_ir).parameters["tables"].default is False
    assert inspect.signature(extract_tables_on_page).parameters["extractor"].default == "auto"
    assert inspect.signature(extract_tables_on_page).parameters["words"].default is None


def test_auto_bordered_multirow_projected_headers_and_staggered_rowspan():
    import pdfplumber

    # Synthetic check for _row_y_spans_pt linear interpolation on a missing interior boundary.
    synth = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 2, 1, "A", (0.0, 0.0, 50.0, 60.0), True),
            TableCell(0, 1, 2, 1, "B", (50.0, 0.0, 100.0, 60.0), True),
            TableCell(2, 0, 1, 1, "C", (0.0, 60.0, 50.0, 90.0), False),
            TableCell(2, 1, 1, 1, "D", (50.0, 60.0, 100.0, 90.0), False),
        ),
        source="pdfplumber",
        confidence=1.0,
    )
    assert _row_y_spans_pt(synth) == [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0)]

    # Verify body rowspan crossing a projected row header stays non-header.
    cross_tbl = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 2, "Hdr", (0.0, 0.0, 100.0, 30.0), True),
            TableCell(1, 0, 2, 1, "SpanBody", (0.0, 30.0, 50.0, 90.0), False),
            TableCell(1, 1, 1, 1, "Body1", (50.0, 30.0, 100.0, 60.0), False),
            TableCell(2, 1, 1, 1, "GroupB", (50.0, 60.0, 100.0, 90.0), False),
        ),
        source="pdfplumber",
        confidence=1.0,
    )
    refined_cross = refine_table_headers(
        cross_tbl,
        [
            ("table column header", (0.0, 0.0, 100.0, 30.0), 0.9),
            ("table projected row header", (0.0, 60.0, 100.0, 90.0), 0.9),
        ],
        (100, 90),
        (0.0, 0.0, 100.0, 90.0),
    )
    cross_by_rc = {(c.row, c.col): c for c in refined_cross.cells}
    assert cross_by_rc[(0, 0)].is_header is True
    assert cross_by_rc[(1, 0)].is_header is False
    assert cross_by_rc[(2, 1)].is_header is True

    # Real pdfplumber table with multi-row header (rowspan=2 + colspan=2), projected row header, and staggered body rowspans.
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "staggered.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=420, height=300)
        # Rows at y = 40, 70, 100, 130, 160, 190, 220 (6 rows); cols at x = 40, 120, 200, 280, 360 (4 cols).
        for y in (40, 100, 130, 220):
            p.draw_line((40, y), (360, y), width=0.5)
        p.draw_line((120, 70), (280, 70), width=0.5)
        p.draw_line((120, 160), (200, 160), width=0.5)
        p.draw_line((280, 160), (360, 160), width=0.5)
        p.draw_line((40, 190), (120, 190), width=0.5)
        p.draw_line((200, 190), (280, 190), width=0.5)

        p.draw_line((40, 40), (40, 220), width=0.5)
        p.draw_line((360, 40), (360, 220), width=0.5)
        for x in (120, 280):
            p.draw_line((x, 40), (x, 100), width=0.5)
            p.draw_line((x, 130), (x, 220), width=0.5)
        p.draw_line((200, 70), (200, 100), width=0.5)
        p.draw_line((200, 130), (200, 220), width=0.5)

        p.insert_text((50, 74), "Param", fontsize=9)
        p.insert_text((170, 58), "Limits", fontsize=9)
        p.insert_text((295, 74), "Unit", fontsize=9)
        p.insert_text((140, 88), "Min", fontsize=9)
        p.insert_text((220, 88), "Max", fontsize=9)
        p.insert_text((160, 118), "Section A", fontsize=9)
        p.insert_text((55, 164), "S0", fontsize=9)
        p.insert_text((140, 148), "1", fontsize=9)
        p.insert_text((215, 164), "S2", fontsize=9)
        p.insert_text((300, 148), "ms", fontsize=9)
        p.insert_text((55, 208), "Tail0", fontsize=9)
        p.insert_text((140, 194), "2", fontsize=9)
        p.insert_text((220, 208), "3", fontsize=9)
        p.insert_text((300, 194), "kb", fontsize=9)
        b.save(pdf_path)

        class _FakeTatr:
            def detect_objects(self, crop: Image.Image):
                cw, ch = float(crop.width), float(crop.height)
                # Crop bbox is (40-4, 40-4, 360+4, 220+4) -> height 188 pt (y from 36 to 224).
                def py(y_pt: float) -> float:
                    return (y_pt - 36.0) / 188.0 * ch

                return [
                    ("table", (0.0, py(40.0), cw, py(220.0)), 0.99),
                    ("table row", (0.0, py(40.0), cw, py(70.0)), 0.96),
                    ("table row", (0.0, py(70.0), cw, py(100.0)), 0.95),
                    ("table row", (0.0, py(100.0), cw, py(130.0)), 0.94),
                    ("table row", (0.0, py(130.0), cw, py(160.0)), 0.93),
                    ("table row", (0.0, py(160.0), cw, py(190.0)), 0.92),
                    ("table row", (0.0, py(190.0), cw, py(220.0)), 0.91),
                    ("table column header", (0.0, py(40.0), cw, py(100.0)), 0.97),
                    ("table projected row header", (0.0, py(100.0), cw, py(130.0)), 0.95),
                ]

        ext = AutoTableExtractor(tatr_extractor=_FakeTatr())
        with pdfplumber.open(str(pdf_path)) as doc:
            tables = extract_tables_on_page(
                doc.pages[0],
                [(38.0, 38.0, 362.0, 222.0)],
                extractor=ext,
            )

    tbl = tables[0]
    assert tbl.source == "auto_refined" and tbl.confidence == 1.0
    assert tbl.num_rows == 6 and tbl.num_cols == 4
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 0)].rowspan == 2 and by_rc[(0, 0)].is_header is True
    assert by_rc[(0, 1)].colspan == 2 and by_rc[(0, 1)].is_header is True
    assert by_rc[(1, 1)].is_header is True and by_rc[(1, 2)].is_header is True
    assert by_rc[(2, 0)].colspan == 4 and by_rc[(2, 0)].is_header is True
    assert by_rc[(3, 0)].rowspan == 2 and by_rc[(3, 0)].is_header is False
    assert by_rc[(4, 1)].rowspan == 2 and by_rc[(4, 1)].is_header is False
    assert by_rc[(3, 2)].rowspan == 2 and by_rc[(3, 2)].is_header is False
    assert by_rc[(4, 3)].rowspan == 2 and by_rc[(4, 3)].is_header is False


def test_auto_bordered_key_value_no_header_and_column_only_fallback():
    import pdfplumber

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "kv.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        for x in (40, 160, 280):
            p.draw_line((x, 50), (x, 140), width=0.5)
        for y in (50, 80, 110, 140):
            p.draw_line((40, y), (280, y), width=0.5)
        p.insert_text((50, 68), "Name", fontsize=10)
        p.insert_text((170, 68), "DocuMind", fontsize=10)
        p.insert_text((50, 98), "Version", fontsize=10)
        p.insert_text((170, 98), "2.0", fontsize=10)
        p.insert_text((50, 128), "Mode", fontsize=10)
        p.insert_text((170, 128), "Auto", fontsize=10)
        b.save(pdf_path)

        class _TatrObjects:
            def __init__(self, objs):
                self._objs = objs

            def detect_objects(self, _crop: Image.Image):
                return self._objs

        with pdfplumber.open(str(pdf_path)) as doc:
            page = doc.pages[0]
            kv_ext = AutoTableExtractor(
                tatr_extractor=_TatrObjects([
                    ("table", (0.0, 0.0, 200.0, 100.0), 0.99),
                    ("table row", (0.0, 0.0, 200.0, 33.0), 0.95),
                    ("table row", (0.0, 33.0, 200.0, 66.0), 0.94),
                    ("table row", (0.0, 66.0, 200.0, 100.0), 0.93),
                ])
            )
            kv_tbl = extract_tables_on_page(page, [(38.0, 48.0, 282.0, 142.0)], extractor=kv_ext)[0]
            assert kv_tbl.source == "auto_refined" and kv_tbl.confidence == 1.0
            assert all(not c.is_header for c in kv_tbl.cells)

            for col_only_objs in (
                [],
                [("table", (0.0, 0.0, 200.0, 100.0), 0.95), ("table column", (0.0, 0.0, 100.0, 100.0), 0.90)],
            ):
                fb_ext = AutoTableExtractor(tatr_extractor=_TatrObjects(col_only_objs))
                fb_tbl = extract_tables_on_page(page, [(38.0, 48.0, 282.0, 142.0)], extractor=fb_ext)[0]
                assert fb_tbl.source == "auto_refined" and fb_tbl.confidence == 1.0
                assert all(c.is_header == (c.row == 0) for c in fb_tbl.cells)


def test_auto_borderless_0x0_and_1x1_and_zebra_nx1_fallback_to_tatr():
    import pdfplumber

    def _make_tatr(cols: int):
        class _FakeTatr:
            def __init__(self):
                self.detect_calls = 0

            def _objs_for(self, w: int, h: int):
                cw, ch = float(w), float(h)
                objs = [
                    ("table", (0.0, 0.0, cw, ch), 0.91),
                    ("table row", (0.0, 0.0, cw, ch * 0.5), 0.90),
                    ("table row", (0.0, ch * 0.5, cw, ch), 0.89),
                    ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.92),
                ]
                if cols >= 2:
                    objs.append(("table column", (0.0, 0.0, cw * 0.5, ch), 0.93))
                    objs.append(("table column", (cw * 0.5, 0.0, cw, ch), 0.93))
                else:
                    objs.append(("table column", (0.0, 0.0, cw, ch), 0.93))
                return objs

            def detect_objects(self, crop: Image.Image):
                self.detect_calls += 1
                return self._objs_for(crop.width, crop.height)

            def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
                return objects_to_table(self._objs_for(image.width, image.height), image.size, table_bbox_pt, tokens)

        return _FakeTatr()

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "fallback_cases.pdf"
        b = TestPdfBuilder()

        # Page 1: borderless 0x0.
        p1 = b.new_page(width=400, height=300)
        p1.insert_text((60, 74), "ColA", fontsize=10)
        p1.insert_text((200, 74), "ColB", fontsize=10)
        p1.insert_text((60, 124), "Val1", fontsize=10)
        p1.insert_text((200, 124), "Val2", fontsize=10)

        # Page 2: single outer box 1x1.
        p2 = b.new_page(width=400, height=300)
        p2.draw_rect((40, 50, 280, 150), width=0.5)
        p2.insert_text((60, 74), "ColA", fontsize=10)
        p2.insert_text((200, 74), "ColB", fontsize=10)
        p2.insert_text((60, 124), "Val1", fontsize=10)
        p2.insert_text((200, 124), "Val2", fontsize=10)

        # Page 3: boxed booktabs / zebra Nx1 (outer box + horizontal lines, no vertical split).
        p3 = b.new_page(width=400, height=300)
        p3.draw_rect((40, 50, 280, 150), width=0.5)
        p3.draw_line((40, 100), (280, 100), width=0.5)
        p3.insert_text((60, 74), "ColA", fontsize=10)
        p3.insert_text((200, 74), "ColB", fontsize=10)
        p3.insert_text((60, 124), "Val1", fontsize=10)
        p3.insert_text((200, 124), "Val2", fontsize=10)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            box = [(38.0, 48.0, 282.0, 152.0)]

            t_0x0 = extract_tables_on_page(doc.pages[0], box, words=None, extractor=AutoTableExtractor(tatr_extractor=_make_tatr(2)))[0]
            assert t_0x0.source == "auto_tatr" and t_0x0.confidence == 0.91
            assert t_0x0.num_rows == 2 and t_0x0.num_cols == 2
            assert [c.text for c in t_0x0.cells] == ["ColA", "ColB", "Val1", "Val2"]

            t_1x1 = extract_tables_on_page(doc.pages[1], box, extractor=AutoTableExtractor(tatr_extractor=_make_tatr(2)))[0]
            assert t_1x1.source == "auto_tatr" and t_1x1.confidence == 0.91
            assert t_1x1.num_rows == 2 and t_1x1.num_cols == 2
            assert [c.text for c in t_1x1.cells] == ["ColA", "ColB", "Val1", "Val2"]

            tatr_multi = _make_tatr(2)
            t_nx1_split = extract_tables_on_page(doc.pages[2], box, extractor=AutoTableExtractor(tatr_extractor=tatr_multi))[0]
            assert tatr_multi.detect_calls == 1
            assert t_nx1_split.source == "auto_tatr" and t_nx1_split.confidence == 0.91
            assert t_nx1_split.num_rows == 2 and t_nx1_split.num_cols == 2

            tatr_single = _make_tatr(1)
            t_nx1_keep = extract_tables_on_page(doc.pages[2], box, extractor=AutoTableExtractor(tatr_extractor=tatr_single))[0]
            assert tatr_single.detect_calls == 1
            assert t_nx1_keep.source == "auto_refined" and t_nx1_keep.confidence == 1.0
            assert t_nx1_keep.num_rows == 2 and t_nx1_keep.num_cols == 1
            assert t_nx1_keep.cells[0].is_header is True and t_nx1_keep.cells[1].is_header is False


def test_auto_mixed_page_bordered_and_borderless():
    import pdfplumber

    class _FakeTatr:
        def _objs(self, crop: Image.Image):
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.88),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.9),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.9),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.9),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.9),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.9),
            ]

        def detect_objects(self, crop: Image.Image):
            return self._objs(crop)

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            return objects_to_table(self._objs(image), image.size, table_bbox_pt, tokens)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "mixed.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=400)
        # Top bordered 2x2 table.
        for x in (40, 160, 280):
            p.draw_line((x, 40), (x, 120), width=0.5)
        for y in (40, 80, 120):
            p.draw_line((40, y), (280, y), width=0.5)
        p.insert_text((50, 64), "H1", fontsize=10)
        p.insert_text((170, 64), "H2", fontsize=10)
        p.insert_text((50, 104), "V1", fontsize=10)
        p.insert_text((170, 104), "V2", fontsize=10)

        # Bottom borderless 2x2 table.
        p.insert_text((50, 224), "B1", fontsize=10)
        p.insert_text((200, 224), "B2", fontsize=10)
        p.insert_text((50, 264), "D1", fontsize=10)
        p.insert_text((200, 264), "D2", fontsize=10)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            tables = extract_tables_on_page(
                doc.pages[0],
                [(38.0, 38.0, 282.0, 122.0), (38.0, 200.0, 282.0, 280.0)],
                extractor=AutoTableExtractor(tatr_extractor=_FakeTatr()),
            )
    assert len(tables) == 2
    assert tables[0].source == "auto_refined" and tables[0].confidence == 1.0
    assert [c.text for c in tables[0].cells] == ["H1", "H2", "V1", "V2"]
    assert tables[1].source == "auto_tatr" and tables[1].confidence < 1.0
    assert [c.text for c in tables[1].cells] == ["B1", "B2", "D1", "D2"]


def test_auto_raster_and_suspect_ocr_skip_pdfplumber():
    import pdfplumber

    class _FailPlumber:
        def extract_from_page(self, *_args, **_kwargs):
            raise AssertionError("pdfplumber must not be called on raster/suspect pages")

    class _FakeOcr:
        def recognize(self, image: Image.Image):
            cw, ch = float(image.width), float(image.height)
            return [
                OcrLine("OcrH1", (0.05 * cw, 0.1 * ch, 0.4 * cw, 0.4 * ch), 0.99),
                OcrLine("OcrH2", (0.55 * cw, 0.1 * ch, 0.9 * cw, 0.4 * ch), 0.99),
                OcrLine("OcrV1", (0.05 * cw, 0.6 * ch, 0.4 * cw, 0.9 * ch), 0.99),
                OcrLine("OcrV2", (0.55 * cw, 0.6 * ch, 0.9 * cw, 0.9 * ch), 0.99),
            ]

    class _FakeTatr:
        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            cw, ch = float(image.width), float(image.height)
            objs = [
                ("table", (0.0, 0.0, cw, ch), 0.92),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.9),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.9),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.9),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.9),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.9),
            ]
            return objects_to_table(objs, image.size, table_bbox_pt, tokens)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "decoy.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        for x in (40, 160, 280):
            p.draw_line((x, 50), (x, 150), width=0.5)
        for y in (50, 100, 150):
            p.draw_line((40, y), (280, y), width=0.5)
        p.insert_text((50, 74), "BAD_TEXT_LAYER", fontsize=10)
        b.save(pdf_path)

        ext = AutoTableExtractor(
            pdfplumber_extractor=_FailPlumber(),
            tatr_extractor=_FakeTatr(),
            ocr_recognizer=_FakeOcr(),
        )
        with pdfplumber.open(str(pdf_path)) as doc:
            tables = extract_tables_on_page(
                doc.pages[0],
                [(38.0, 48.0, 282.0, 152.0)],
                is_raster=True,
                extractor=ext,
            )
    tbl = tables[0]
    assert tbl.source == "auto_tatr"
    assert [c.text for c in tbl.cells] == ["OcrH1", "OcrH2", "OcrV1", "OcrV2"]
    assert all("BAD_TEXT_LAYER" not in c.text for c in tbl.cells)


def test_explicit_pdfplumber_and_tatr_backends_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "explicit.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        # 3x3 grid (8 lines >= MIN_CANDIDATE_DRAWINGS).
        for x in (40, 120, 200, 280):
            p.draw_line((x, 50), (x, 170), width=0.5)
        for y in (50, 90, 130, 170):
            p.draw_line((40, y), (280, y), width=0.5)
        p.insert_text((50, 74), "K1", fontsize=10)
        p.insert_text((130, 74), "K2", fontsize=10)
        p.insert_text((210, 74), "K3", fontsize=10)
        p.insert_text((50, 114), "D1", fontsize=10)
        p.insert_text((130, 114), "D2", fontsize=10)
        p.insert_text((210, 114), "D3", fontsize=10)
        p.insert_text((50, 154), "E1", fontsize=10)
        p.insert_text((130, 154), "E2", fontsize=10)
        p.insert_text((210, 154), "E3", fontsize=10)
        b.save(pdf_path)

        import pdf.figures as figures_mod

        orig_detect = figures_mod.detect_figures
        figures_mod.detect_figures = lambda _p, pages, **_kw: {
            pno: [FigureBox((38.0, 48.0, 282.0, 172.0), "table", "layout_table", 0.95)] for pno in pages
        }
        try:
            ir_pl = ir_mod.extract_ir(pdf_path, figures=True, ocr=False, tables=True, table_backend="pdfplumber")
            assert ir_pl["tables"][0]["metadata"]["source"] == "pdfplumber"

            reset_cache()
            tatr_ext = get("table", "tatr-onnx")
            tatr_ext.ensure_loaded = lambda: False
            tatr_ext.detect_objects = lambda crop: [
                ("table", (0.0, 0.0, float(crop.width), float(crop.height)), 0.93),
                ("table row", (0.0, 0.0, float(crop.width), crop.height * 0.5), 0.9),
                ("table row", (0.0, crop.height * 0.5, float(crop.width), float(crop.height)), 0.9),
                ("table column", (0.0, 0.0, crop.width * 0.5, float(crop.height)), 0.9),
                ("table column", (crop.width * 0.5, 0.0, float(crop.width), float(crop.height)), 0.9),
                ("table column header", (0.0, 0.0, float(crop.width), crop.height * 0.5), 0.9),
            ]
            ir_tatr = ir_mod.extract_ir(pdf_path, figures=True, ocr=False, tables=True, table_backend="tatr-onnx")
            assert ir_tatr["tables"][0]["metadata"]["source"] == "tatr_onnx"
        finally:
            figures_mod.detect_figures = orig_detect
            reset_cache()


def test_table_ir_top_level_fields_and_empty_table_warning():
    from pdf.tables import table_to_ir_dict

    tbl = ExtractedTable(
        bbox=(10.0, 20.0, 110.0, 80.0),
        num_rows=1,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "A", (10.0, 20.0, 60.0, 80.0), True),
            TableCell(0, 1, 1, 1, "B", (60.0, 20.0, 110.0, 80.0), True),
        ),
        source="auto_refined",
        confidence=0.92,
    )
    ir_tbl = table_to_ir_dict("tbl_0001", "elem_0001", 1, "doc.pdf", tbl)
    assert ir_tbl["source"] == "auto_refined"
    assert ir_tbl["confidence"] == 0.92
    assert ir_tbl["metadata"]["source"] == "auto_refined"
    assert ir_tbl["metadata"]["confidence"] == 0.92
    assert all(c["confidence"] == 1.0 for c in ir_tbl["cells"])
    tbl_custom_conf = ExtractedTable(
        bbox=(10.0, 20.0, 110.0, 80.0),
        num_rows=1,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "A", (10.0, 20.0, 60.0, 80.0), True, confidence=0.875),
            TableCell(0, 1, 1, 1, "B", (60.0, 20.0, 110.0, 80.0), True, confidence=0.9125),
        ),
        source="tatr_onnx",
        confidence=0.9,
    )
    ir_custom = table_to_ir_dict("tbl_0002", "elem_0002", 1, "doc.pdf", tbl_custom_conf)
    assert [c["confidence"] for c in ir_custom["cells"]] == [0.875, 0.9125]
    assert isinstance(get("table", "tatr-onnx"), TableExtractor)
    assert DiagramExtractor is not None

    class _EmptyExtractor:
        name = "empty_tbl"
        last_stats = None

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            del image, tokens
            return ExtractedTable(table_bbox_pt, 0, 0, (), "empty_tbl", 0.0)

        def extract_from_page(self, page, table_boxes_pt, **_kw):
            del page
            warn = {"page": 1, "code": "backend_note", "severity": "info", "reason": "custom_stats_warning", "fallback": None}
            self.last_stats = RunStats(pages=1, in_process=True, warnings=(warn,))
            return [ExtractedTable(b, 0, 0, (), "empty_tbl", 0.0) for b in table_boxes_pt]

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "empty_tbl.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        for i in range(8):
            p.draw_rect((40 + i * 25, 50, 60 + i * 25, 70))
        p.insert_text((40, 200), "Body text", fontsize=10)
        b.save(pdf_path)

        import pdf.figures as figures_mod

        orig_detect = figures_mod.detect_figures
        figures_mod.detect_figures = lambda _p, pages, **_kw: {
            pno: [FigureBox((38.0, 48.0, 250.0, 120.0), "table", "layout_table", 0.88)] for pno in pages
        }
        try:
            ir = ir_mod.extract_ir(
                pdf_path,
                figures=True,
                ocr=False,
                tables=True,
                diagrams=False,
                diagram_backend="vector_first",
                table_backend=_EmptyExtractor(),
            )
        finally:
            figures_mod.detect_figures = orig_detect

    assert ir["tables"] == []
    assert ir["diagrams"] == []
    assert any(w.get("code") == "table_parse_empty" and w.get("page") == 1 for w in ir["metadata"]["warnings"])
    assert any(w.get("code") == "backend_note" for w in ir["metadata"]["warnings"])


def test_table_to_html_preserves_full_rowspan_tr_and_br_whitespace():
    from pdf.eval.tables import parse_table_html, teds_score
    from pdf.models import ExtractedTable, TableCell

    tbl_1col = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 100.0),
        num_rows=2,
        num_cols=1,
        cells=(TableCell(0, 0, 2, 1, "A", (0.0, 0.0, 100.0, 100.0)),),
        source="tatr_onnx",
        confidence=0.9,
    )
    html_1col = table_to_html(tbl_1col)
    assert html_1col == '<table><tr><td rowspan="2">A</td></tr><tr></tr></table>'
    assert teds_score(html_1col, '<table><tr><td rowspan="2">A</td></tr><tr></tr></table>', structure_only=True) == 1.0

    tbl_2col = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 100.0),
        num_rows=2,
        num_cols=2,
        cells=(
            TableCell(0, 0, 2, 1, "A", (0.0, 0.0, 50.0, 100.0)),
            TableCell(0, 1, 2, 1, "B", (50.0, 0.0, 100.0, 100.0)),
        ),
        source="tatr_onnx",
        confidence=0.9,
    )
    html_2col = table_to_html(tbl_2col)
    assert html_2col.count("<tr>") == 2
    assert (
        teds_score(
            html_2col,
            '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td></tr><tr></tr></table>',
            structure_only=True,
        )
        == 1.0
    )

    root = parse_table_html("<table><tr><td>hello<br>world<br/>again</td></tr></table>")
    assert root.children[0].children[0].text == "hello world again"
    assert (
        teds_score(
            "<table><tr><td>hello<br>world</td></tr></table>",
            "<table><tr><td>hello world</td></tr></table>",
            structure_only=False,
        )
        == 1.0
    )


def test_table_to_html_thead_tbody_and_teds_parity():
    from pdf.eval.tables import parse_table_html, teds_score

    tbl = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "Key", (0.0, 0.0, 50.0, 30.0), is_header=True, confidence=0.95),
            TableCell(0, 1, 1, 1, "Val", (50.0, 0.0, 100.0, 30.0), is_header=True, confidence=0.95),
            TableCell(1, 0, 1, 1, "A", (0.0, 30.0, 50.0, 60.0), is_header=False, confidence=0.9),
            TableCell(1, 1, 1, 1, "1", (50.0, 30.0, 100.0, 60.0), is_header=False, confidence=0.9),
            TableCell(2, 0, 1, 1, "B", (0.0, 60.0, 50.0, 90.0), is_header=False, confidence=0.9),
            TableCell(2, 1, 1, 1, "2", (50.0, 60.0, 100.0, 90.0), is_header=False, confidence=0.9),
        ),
        source="tatr_onnx",
        confidence=0.94,
    )
    out_html = table_to_html(tbl)
    assert out_html == (
        "<table><thead><tr><th>Key</th><th>Val</th></tr></thead>"
        "<tbody><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></tbody></table>"
    )
    root = parse_table_html(out_html)
    assert len(root.children) == 3
    assert [c.text for c in root.children[0].children] == ["Key", "Val"]
    assert teds_score(out_html, "<table><tr><td>Key</td><td>Val</td></tr><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>") == 1.0


def test_grid_occupancy_invariant_and_cell_confidence():
    import pdfplumber

    objects = [
        ("table", (0.0, 0.0, 200.0, 120.0), 0.96),
        ("table row", (0.0, 0.0, 200.0, 40.0), 0.92),
        ("table row", (0.0, 40.0, 200.0, 80.0), 0.88),
        ("table row", (0.0, 80.0, 200.0, 120.0), 0.84),
        ("table column", (0.0, 0.0, 100.0, 120.0), 0.90),
        ("table column", (100.0, 0.0, 200.0, 120.0), 0.86),
        ("table column header", (0.0, 0.0, 200.0, 40.0), 0.91),
        ("table spanning cell", (0.0, 0.0, 200.0, 80.0), 0.94),
        # Overlapping lower-confidence spanning cell must be skipped without double-occupying slots.
        ("table spanning cell", (100.0, 40.0, 200.0, 120.0), 0.72),
    ]
    tbl = objects_to_table(objects, (200, 120), (0.0, 0.0, 200.0, 120.0), ())
    assert tbl.num_rows == 3 and tbl.num_cols == 2
    occupied: set[tuple[int, int]] = set()
    for cell in tbl.cells:
        assert 0.0 < cell.confidence <= 1.0
        assert cell.row + cell.rowspan <= tbl.num_rows
        assert cell.col + cell.colspan <= tbl.num_cols
        for r in range(cell.row, cell.row + cell.rowspan):
            for c in range(cell.col, cell.col + cell.colspan):
                assert (r, c) not in occupied
                occupied.add((r, c))
    assert len(occupied) == tbl.num_rows * tbl.num_cols

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "pl_conf.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=300, height=200)
        for x in (40, 120, 200):
            p.draw_line((x, 40), (x, 120), width=0.5)
        for y in (40, 80, 120):
            p.draw_line((40, y), (200, y), width=0.5)
        p.insert_text((50, 64), "H1", fontsize=10)
        p.insert_text((130, 64), "H2", fontsize=10)
        p.insert_text((50, 104), "V1", fontsize=10)
        p.insert_text((130, 104), "V2", fontsize=10)
        b.save(pdf_path)
        with pdfplumber.open(str(pdf_path)) as doc:
            pl_tbl = extract_tables_on_page(doc.pages[0], [(38.0, 38.0, 202.0, 122.0)], extractor="pdfplumber")[0]
    assert all(c.confidence == 1.0 for c in pl_tbl.cells)


def test_token_aware_snapping_and_multicell_split():
    # Token "LineTwo" straddles the nominal y=50 midpoint (row0 ends at 46, row1 starts at 54) -> boundary nudges above/below it.
    objects = [
        ("table", (0.0, 0.0, 200.0, 100.0), 0.95),
        ("table row", (0.0, 0.0, 200.0, 46.0), 0.94),
        ("table row", (0.0, 54.0, 200.0, 100.0), 0.92),
        ("table column", (0.0, 0.0, 100.0, 100.0), 0.93),
        ("table column", (100.0, 0.0, 200.0, 100.0), 0.93),
        ("table column header", (0.0, 0.0, 200.0, 46.0), 0.93),
    ]
    tokens = [
        ("HdrA", (10.0, 10.0, 50.0, 24.0)),
        ("HdrB", (120.0, 10.0, 160.0, 24.0)),
        ("LineTwo", (10.0, 45.0, 70.0, 62.0)),
        ("Right1 Right2", (20.0, 72.0, 175.0, 88.0)),
    ]
    tbl = objects_to_table(objects, (200, 100), (0.0, 0.0, 200.0, 100.0), tokens)
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(1, 0)].text == "LineTwo Right1"
    assert by_rc[(1, 1)].text == "Right2"


def test_auto_token_coverage_gate_and_1x1_callout():
    import pdfplumber

    class _BadCoveragePlumber:
        def extract_from_page(self, _page, table_boxes_pt, **_kw):
            b = table_boxes_pt[0]
            return [
                ExtractedTable(
                    bbox=b,
                    num_rows=2,
                    num_cols=2,
                    cells=(
                        TableCell(0, 0, 1, 1, "OnlyOne", (b[0], b[1], b[0] + 40.0, b[1] + 20.0), True),
                        TableCell(0, 1, 1, 1, "", (b[0] + 40.0, b[1], b[2], b[1] + 20.0), True),
                        TableCell(1, 0, 1, 1, "", (b[0], b[1] + 20.0, b[0] + 40.0, b[3]), False),
                        TableCell(1, 1, 1, 1, "", (b[0] + 40.0, b[1] + 20.0, b[2], b[3]), False),
                    ),
                    source="pdfplumber",
                    confidence=1.0,
                )
            ]

    class _FakeTatr:
        def __init__(self, split_grid: bool):
            self.split_grid = split_grid

        def detect_objects(self, crop: Image.Image):
            cw, ch = float(crop.width), float(crop.height)
            if not self.split_grid:
                return [("table", (0.0, 0.0, cw, ch), 0.85)]
            return [
                ("table", (0.0, 0.0, cw, ch), 0.92),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.90),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.90),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.90),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.90),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.90),
            ]

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            return objects_to_table(self.detect_objects(image), image.size, table_bbox_pt, tokens)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "gate.pdf"
        b = TestPdfBuilder()
        p1 = b.new_page(width=400, height=300)
        p1.insert_text((50, 64), "OnlyOne", fontsize=10)
        p1.insert_text((170, 64), "Miss1", fontsize=10)
        p1.insert_text((50, 114), "Miss2", fontsize=10)
        p1.insert_text((170, 114), "Miss3", fontsize=10)

        p2 = b.new_page(width=400, height=300)
        p2.draw_rect((40, 50, 260, 110), width=0.5)
        p2.insert_text((55, 82), "Important note callout", fontsize=10)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            gate_tbl = extract_tables_on_page(
                doc.pages[0],
                [(40.0, 45.0, 250.0, 130.0)],
                extractor=AutoTableExtractor(
                    pdfplumber_extractor=_BadCoveragePlumber(),
                    tatr_extractor=_FakeTatr(split_grid=True),
                ),
            )[0]
            assert gate_tbl.source == "auto_tatr"
            assert [c.text for c in gate_tbl.cells] == ["OnlyOne", "Miss1", "Miss2", "Miss3"]

            callout_tbl = extract_tables_on_page(
                doc.pages[1],
                [(38.0, 48.0, 262.0, 112.0)],
                extractor=AutoTableExtractor(tatr_extractor=_FakeTatr(split_grid=False)),
            )[0]
            assert callout_tbl.num_rows == 1 and callout_tbl.num_cols == 1
            assert callout_tbl.cells[0].is_header is False
            assert "Important note callout" in callout_tbl.cells[0].text
            assert 0.0 < callout_tbl.confidence < 1.0


def test_link_table_continuations_positive_and_negative():
    from pdf.tables import link_table_continuations

    def _mk_tbl(tid, eid, page, bbox, ncols, hdr_texts, is_hdr=True):
        cells = [
            {"row": 0, "col": c, "rowspan": 1, "colspan": 1, "text": hdr_texts[c], "is_header": is_hdr}
            for c in range(ncols)
        ]
        return {
            "id": tid,
            "page": page,
            "bbox": list(bbox),
            "num_rows": 2,
            "num_cols": ncols,
            "continuation_of": None,
            "cells": cells,
            "metadata": {"element_id": eid},
        }

    # Positive 1: repeated header row at bottom->top margin; pure (input unchanged).
    t1 = _mk_tbl("tbl_0001", "e1", 1, (40, 500, 500, 740), 2, ["Param", "Value"], True)
    t2 = _mk_tbl("tbl_0002", "e2", 2, (40, 40, 500, 260), 2, ["Param", "Value"], True)
    # Positive 2: headerless continuation on page 3.
    t2b = _mk_tbl("tbl_0002", "e2", 2, (40, 520, 500, 740), 2, ["Param", "Value"], True)
    t3 = _mk_tbl("tbl_0003", "e3", 3, (40, 40, 500, 220), 2, ["foo", "bar"], False)
    elems_pos = [
        {"id": "e1", "page": 1, "type": "table", "bbox": [40, 500, 500, 740]},
        {"id": "f1", "page": 1, "type": "footer", "bbox": [40, 760, 500, 780]},
        {"id": "h2", "page": 2, "type": "header", "bbox": [40, 15, 500, 30]},
        {"id": "e2", "page": 2, "type": "table", "bbox": [40, 40, 500, 260]},
    ]
    linked = link_table_continuations([t1, t2], elems_pos)
    assert t2["continuation_of"] is None
    assert linked[0]["continuation_of"] is None
    assert linked[1]["continuation_of"] == "tbl_0001"

    elems_hdrless = [
        {"id": "e2", "page": 2, "type": "table", "bbox": [40, 520, 500, 740]},
        {"id": "e3", "page": 3, "type": "table", "bbox": [40, 40, 500, 220]},
    ]
    linked_hdrless = link_table_continuations([t2b, t3], elems_hdrless)
    assert linked_hdrless[1]["continuation_of"] == "tbl_0002"

    # Negative 1: mismatched num_cols.
    t_cols = _mk_tbl("tbl_0002", "e2", 2, (40, 40, 500, 260), 3, ["Param", "Value", "Unit"], True)
    assert link_table_continuations([t1, t_cols], elems_pos)[1]["continuation_of"] is None

    # Negative 2: intervening heading or body text between tables.
    elems_heading = [
        {"id": "e1", "page": 1, "type": "table", "bbox": [40, 500, 500, 740]},
        {"id": "hd", "page": 2, "type": "heading", "bbox": [40, 20, 300, 36]},
        {"id": "e2", "page": 2, "type": "table", "bbox": [40, 40, 500, 260]},
    ]
    assert link_table_continuations([t1, t2], elems_heading)[1]["continuation_of"] is None

    # Negative 3: different header row texts.
    t_diff_hdr = _mk_tbl("tbl_0002", "e2", 2, (40, 40, 500, 260), 2, ["Other", "Cols"], True)
    assert link_table_continuations([t1, t_diff_hdr], elems_pos)[1]["continuation_of"] is None

    # Negative 4: non-consecutive pages (page 1 -> page 3).
    t_p3 = _mk_tbl("tbl_0002", "e2", 3, (40, 40, 500, 260), 2, ["Param", "Value"], True)
    assert link_table_continuations([t1, t_p3], elems_pos)[1]["continuation_of"] is None

    # Negative 5: apply_structure() heading (type="text" with metadata role="heading" / heading_level).
    elems_role_heading = [
        {"id": "e1", "page": 1, "type": "table", "bbox": [40, 500, 500, 740]},
        {"id": "hd_role", "page": 1, "type": "text", "bbox": [300, 100, 520, 125], "metadata": {"role": "heading"}},
        {"id": "e2", "page": 2, "type": "table", "bbox": [40, 40, 500, 260]},
    ]
    assert link_table_continuations([t1, t2], elems_role_heading)[1]["continuation_of"] is None

    elems_level_heading = [
        {"id": "e1", "page": 1, "type": "table", "bbox": [40, 500, 500, 740]},
        {"id": "hd_lvl", "page": 1, "type": "text", "bbox": [300, 100, 520, 125], "metadata": {"heading_level": 2}},
        {"id": "e2", "page": 2, "type": "table", "bbox": [40, 40, 500, 260]},
    ]
    assert link_table_continuations([t1, t2], elems_level_heading)[1]["continuation_of"] is None


def test_table_to_html_never_splits_rowspan_across_thead_tbody():
    # Header cell spanning into a body row must not be split across <thead>/<tbody>.
    tbl_split = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 60.0),
        num_rows=2,
        num_cols=2,
        cells=(
            TableCell(0, 0, 2, 1, "Metric", (0.0, 0.0, 50.0, 60.0), is_header=True),
            TableCell(0, 1, 1, 1, "Values", (50.0, 0.0, 100.0, 30.0), is_header=True),
            TableCell(1, 1, 1, 1, "10", (50.0, 30.0, 100.0, 60.0), is_header=False),
        ),
        source="tatr_onnx",
        confidence=0.9,
    )
    html_split = table_to_html(tbl_split)
    assert "<thead>" not in html_split and "<tbody>" not in html_split
    assert html_split == '<table><tr><th rowspan="2">Metric</th><th>Values</th></tr><tr><td>10</td></tr></table>'
    assert teds_score(html_split, '<table><tr><td rowspan="2">Metric</td><td>Values</td></tr><tr><td>10</td></tr></table>') == 1.0

    # Row 0 stays in <thead> while row 1 rowspan=2 moves with row 2 into <tbody>.
    tbl_partial = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "H0", (0.0, 0.0, 50.0, 30.0), is_header=True),
            TableCell(0, 1, 1, 1, "H1", (50.0, 0.0, 100.0, 30.0), is_header=True),
            TableCell(1, 0, 2, 1, "Sub", (0.0, 30.0, 50.0, 90.0), is_header=True),
            TableCell(1, 1, 1, 1, "S1", (50.0, 30.0, 100.0, 60.0), is_header=True),
            TableCell(2, 1, 1, 1, "10", (50.0, 60.0, 100.0, 90.0), is_header=False),
        ),
        source="tatr_onnx",
        confidence=0.9,
    )
    html_partial = table_to_html(tbl_partial)
    assert html_partial == (
        "<table><thead><tr><th>H0</th><th>H1</th></tr></thead>"
        '<tbody><tr><th rowspan="2">Sub</th><th>S1</th></tr><tr><td>10</td></tr></tbody></table>'
    )

    # All-header multi-row group stays inside <thead> cleanly.
    tbl_hdr2 = ExtractedTable(
        bbox=(0.0, 0.0, 100.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 2, 1, "Metric", (0.0, 0.0, 50.0, 60.0), is_header=True),
            TableCell(0, 1, 1, 1, "Group", (50.0, 0.0, 100.0, 30.0), is_header=True),
            TableCell(1, 1, 1, 1, "Sub", (50.0, 30.0, 100.0, 60.0), is_header=True),
            TableCell(2, 0, 1, 1, "A", (0.0, 60.0, 50.0, 90.0), is_header=False),
            TableCell(2, 1, 1, 1, "1", (50.0, 60.0, 100.0, 90.0), is_header=False),
        ),
        source="tatr_onnx",
        confidence=0.9,
    )
    assert table_to_html(tbl_hdr2) == (
        '<table><thead><tr><th rowspan="2">Metric</th><th>Group</th></tr><tr><th>Sub</th></tr></thead>'
        "<tbody><tr><td>A</td><td>1</td></tr></tbody></table>"
    )


def test_auto_rejects_partial_pdfplumber_table_against_layout_box():
    import pdfplumber

    class _FourRowTatr:
        def __init__(self):
            self.extract_calls = 0

        def _objs(self, cw: float, ch: float):
            return [
                ("table", (0.0, 0.0, cw, ch), 0.94),
                ("table row", (0.0, 0.0, cw, ch * 0.25), 0.92),
                ("table row", (0.0, ch * 0.25, cw, ch * 0.50), 0.91),
                ("table row", (0.0, ch * 0.50, cw, ch * 0.75), 0.90),
                ("table row", (0.0, ch * 0.75, cw, ch), 0.89),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.93),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.93),
                ("table column header", (0.0, 0.0, cw, ch * 0.25), 0.92),
            ]

        def detect_objects(self, crop: Image.Image):
            return self._objs(float(crop.width), float(crop.height))

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            self.extract_calls += 1
            return objects_to_table(self._objs(float(image.width), float(image.height)), image.size, table_bbox_pt, tokens)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "partial_ruled.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=400, height=300)
        # Only top 2 of 4 rows are ruled (IoU = 0.50); bottom 2 rows are unruled.
        for x in (40, 160, 280):
            p.draw_line((x, 40), (x, 120), width=0.5)
        for y in (40, 80, 120):
            p.draw_line((40, y), (280, y), width=0.5)
        p.insert_text((55, 64), "H1", fontsize=10)
        p.insert_text((175, 64), "H2", fontsize=10)
        p.insert_text((55, 104), "R1", fontsize=10)
        p.insert_text((175, 104), "V1", fontsize=10)
        p.insert_text((55, 144), "R2", fontsize=10)
        p.insert_text((175, 144), "V2", fontsize=10)
        p.insert_text((55, 184), "R3", fontsize=10)
        p.insert_text((175, 184), "V3", fontsize=10)
        b.save(pdf_path)

        tatr = _FourRowTatr()
        with pdfplumber.open(str(pdf_path)) as doc:
            tbl = extract_tables_on_page(
                doc.pages[0],
                [(40.0, 40.0, 280.0, 200.0)],
                extractor=AutoTableExtractor(tatr_extractor=tatr),
            )[0]

    assert tatr.extract_calls == 1
    assert tbl.source == "auto_tatr"
    assert tbl.num_rows == 4 and tbl.num_cols == 2
    assert [c.text for c in tbl.cells] == ["H1", "H2", "R1", "V1", "R2", "V2", "R3", "V3"]


def test_auto_token_coverage_handles_tight_border_merged_words():
    import pdfplumber
    from pdf.backends.table_auto import _token_coverage

    class _NoFallbackTatr:
        def detect_objects(self, crop: Image.Image):
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.95),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.92),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.92),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.92),
            ]

        def extract(self, *_args, **_kwargs):
            raise AssertionError("TATR extract() fallback must not be called for tight-border words")

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "tight_border.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=300, height=200)
        for x in (40, 100, 180):
            p.draw_line((x, 40), (x, 120), width=0.5)
        for y in (40, 80, 120):
            p.draw_line((40, y), (180, y), width=0.5)
        # Gap across x=100 is < 2pt so extract_words merges ColA+ColB, while pdfplumber splits them.
        p.insert_text((77, 64), "ColA", fontsize=10)
        p.insert_text((100.7, 64), "ColB", fontsize=10)
        p.insert_text((55, 104), "Val1", fontsize=10)
        p.insert_text((115, 104), "Val2", fontsize=10)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            tbl = extract_tables_on_page(
                doc.pages[0],
                [(38.0, 38.0, 182.0, 122.0)],
                extractor=AutoTableExtractor(tatr_extractor=_NoFallbackTatr()),
            )[0]

    assert tbl.source == "auto_refined"
    assert [c.text for c in tbl.cells] == ["ColA", "ColB", "Val1", "Val2"]

    # Multi-line cells where top line tokens fused across vertical cell border also reach 1.0 coverage.
    multi_tbl = ExtractedTable(
        bbox=(40.0, 40.0, 180.0, 120.0),
        num_rows=1,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "ColA foo", (40.0, 40.0, 100.0, 120.0), True),
            TableCell(0, 1, 1, 1, "ColB bar", (100.0, 40.0, 180.0, 120.0), True),
        ),
        source="pdfplumber",
        confidence=1.0,
    )
    assert _token_coverage(
        multi_tbl,
        [("ColAColB", (77.0, 50.0, 123.0, 62.0)), ("foo", (77.0, 75.0, 95.0, 87.0)), ("bar", (105.0, 75.0, 125.0, 87.0))],
    ) == 1.0


def test_tatr_1d_clustering_and_snap_intervals_boundaries():
    from pdf.backends.tatr_onnx import _cluster_1d_tokens, _snap_intervals

    clustered = _cluster_1d_tokens(
        [
            (-10.0, -2.0, 5.0, 10.0),
            (105.0, 10.0, 120.0, 20.0),
            (-3.0, 15.0, 20.0, 25.0),
            (40.0, 30.0, 40.0, 40.0),
            (85.0, 50.0, 110.0, 60.0),
        ],
        axis=0,
        limit=100.0,
    )
    assert clustered == [(0.0, 20.0, 0.6), (85.0, 100.0, 0.6)]

    for raw, lim in [
        ([(0.0, 100.0, 0.9), (105.0, 120.0, 0.8)], 100.0),
        ([(0.0, 99.5, 0.9), (99.8, 100.0, 0.9)], 100.0),
        ([(0.0, 60.0, 0.9), (40.0, 100.0, 0.9)], 100.0),
        ([(0.0, 1.0, 0.9), (1.0, 2.0, 0.9), (2.0, 3.0, 0.9)], 1.5),
    ]:
        snapped = _snap_intervals(raw, lim)
        assert snapped
        assert snapped[0][0] == 0.0 and snapped[-1][1] == lim
        for idx, (lo, hi) in enumerate(snapped):
            assert 0.0 <= lo < hi <= lim
            if idx > 0:
                assert snapped[idx - 1][1] <= lo


def test_tatr_projected_header_filter_and_multiline_row_collapse():
    # Reject projected row header when tokens span >=2 separated columns; collapse over-segmented multi-line body row.
    objects = [
        ("table", (0.0, 0.0, 300.0, 180.0), 0.99),
        ("table column", (0.0, 0.0, 100.0, 180.0), 0.95),
        ("table column", (100.0, 0.0, 200.0, 180.0), 0.95),
        ("table column", (200.0, 0.0, 300.0, 180.0), 0.95),
        ("table row", (0.0, 0.0, 300.0, 40.0), 0.96),
        ("table row", (0.0, 40.0, 300.0, 80.0), 0.94),
        ("table row", (0.0, 80.0, 300.0, 120.0), 0.94),
        ("table row", (0.0, 120.0, 300.0, 180.0), 0.95),
        ("table column header", (0.0, 0.0, 300.0, 40.0), 0.96),
        ("table spanning cell", (0.0, 40.0, 100.0, 120.0), 0.92),
        ("table spanning cell", (200.0, 40.0, 300.0, 120.0), 0.91),
        ("table projected row header", (0.0, 120.0, 300.0, 180.0), 0.88),
    ]
    tokens = [
        ("Study", (10.0, 10.0, 60.0, 28.0)),
        ("Notes", (110.0, 10.0, 160.0, 28.0)),
        ("Result", (210.0, 10.0, 260.0, 28.0)),
        ("S1", (15.0, 60.0, 45.0, 85.0)),
        ("LineA", (110.0, 48.0, 160.0, 68.0)),
        ("LineB", (110.0, 88.0, 160.0, 108.0)),
        ("Pass", (215.0, 60.0, 260.0, 85.0)),
        ("S2", (15.0, 140.0, 45.0, 160.0)),
        ("Mid", (115.0, 140.0, 155.0, 160.0)),
        ("Fail", (215.0, 140.0, 255.0, 160.0)),
    ]
    tbl = objects_to_table(objects, (300, 180), (0.0, 0.0, 300.0, 180.0), tokens)
    assert tbl.num_rows == 3 and tbl.num_cols == 3
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(1, 0)].rowspan == 1 and by_rc[(1, 0)].text == "S1"
    assert by_rc[(1, 1)].text == "LineA LineB"
    assert by_rc[(2, 0)].colspan == 1 and by_rc[(2, 0)].text == "S2"
    assert by_rc[(2, 1)].text == "Mid"
    assert by_rc[(2, 2)].text == "Fail"


def test_tatr_undersegmented_splits_dot_leaders_and_vertical_headers():
    # Column 1 splits via body gutter; row 1 splits via aligned Y-bands; dot-leader splits across cols; vertical header sorts bottom-to-top.
    objects = [
        ("table", (0.0, 0.0, 300.0, 220.0), 0.99),
        ("table column", (0.0, 0.0, 100.0, 220.0), 0.95),
        ("table column", (100.0, 0.0, 300.0, 220.0), 0.95),
        ("table row", (0.0, 0.0, 300.0, 70.0), 0.96),
        ("table row", (0.0, 70.0, 300.0, 220.0), 0.94),
        ("table column header", (0.0, 0.0, 300.0, 70.0), 0.95),
    ]
    tokens = [
        ("generation", (20.0, 5.0, 40.0, 35.0)),
        ("Key", (20.0, 38.0, 40.0, 65.0)),
        ("Pts", (130.0, 20.0, 160.0, 42.0)),
        ("Team", (230.0, 20.0, 275.0, 42.0)),
        ("Alpha", (15.0, 80.0, 70.0, 100.0)),
        ("7½.....Coastal Carolina", (125.0, 80.0, 290.0, 100.0)),
        ("Beta", (15.0, 130.0, 65.0, 150.0)),
        ("3", (135.0, 130.0, 150.0, 150.0)),
        ("Miami", (230.0, 130.0, 280.0, 150.0)),
        ("Gamma", (15.0, 180.0, 70.0, 200.0)),
        ("5", (135.0, 180.0, 150.0, 200.0)),
        ("Duke", (230.0, 180.0, 275.0, 200.0)),
    ]
    tbl = objects_to_table(objects, (300, 220), (0.0, 0.0, 300.0, 220.0), tokens)
    assert tbl.num_rows == 4 and tbl.num_cols == 3
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 0)].text == "Key generation"
    assert by_rc[(1, 1)].text == "7½....."
    assert by_rc[(1, 2)].text == "Coastal Carolina"
    assert by_rc[(2, 1)].text == "3" and by_rc[(2, 2)].text == "Miami"
    assert by_rc[(3, 1)].text == "5" and by_rc[(3, 2)].text == "Duke"


def test_tatr_rotated_90_orientation_calibration_and_auto_1xn():
    import pdfplumber
    from pdf.backends.tatr_onnx import TatrOnnxTableExtractor

    # 90deg CCW rotated 2x2 table in a (120x200) crop; vertical tokens trigger CW 90deg rotation before TATR.
    class _RotTatr(TatrOnnxTableExtractor):
        def __init__(self):
            super().__init__()
            self.seen_sizes = []

        def ensure_loaded(self) -> bool:
            return False

        def detect_objects(self, crop: Image.Image):
            self.seen_sizes.append(crop.size)
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.9999),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.99),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.99),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.99),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.99),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.99),
            ]

    ext = _RotTatr()
    img = Image.new("RGB", (120, 200), (255, 255, 255))
    # Vertical tokens in original (120x200) -> after CW 90deg in (200x120): (200-y1, x0, 200-y0, x1).
    rot_tokens = [
        ("HdrA", (15.0, 140.0, 45.0, 190.0)),
        ("HdrB", (15.0, 10.0, 45.0, 70.0)),
        ("Val1", (75.0, 140.0, 105.0, 190.0)),
        ("Val2", (75.0, 10.0, 105.0, 70.0)),
        ("Extra", (75.0, 145.0, 105.0, 185.0)),
    ]
    tbl = ext.extract(img, (0.0, 0.0, 120.0, 200.0), rot_tokens)
    assert ext.seen_sizes == [(200, 120)]
    assert tbl.num_rows == 2 and tbl.num_cols == 2
    assert tbl.confidence <= 0.96 and all(c.confidence <= 0.96 for c in tbl.cells)
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 0)].text == "HdrA" and by_rc[(0, 1)].text == "HdrB"
    assert by_rc[(0, 0)].bbox == (0.0, 100.0, 60.0, 200.0)

    # Low-confidence grid scores strictly lower than clean high-confidence grid.
    degraded = objects_to_table(
        [
            ("table", (0.0, 0.0, 100.0, 80.0), 0.99),
            ("table row", (0.0, 0.0, 100.0, 40.0), 0.62),
            ("table row", (0.0, 40.0, 100.0, 80.0), 0.62),
            ("table column", (0.0, 0.0, 50.0, 80.0), 0.64),
            ("table column", (50.0, 0.0, 100.0, 80.0), 0.64),
        ],
        (100, 80),
        (0.0, 0.0, 100.0, 80.0),
        (),
    )
    assert degraded.confidence < tbl.confidence

    # AutoTableExtractor 1xN (1x2) falls back to TATR when TATR recovers >=2x2.
    class _Mock1x2Plumber:
        def extract_from_page(self, _page, table_boxes_pt, **_kw):
            b = table_boxes_pt[0]
            return [
                ExtractedTable(
                    bbox=b,
                    num_rows=1,
                    num_cols=2,
                    cells=(
                        TableCell(0, 0, 1, 1, "H1 R1", (b[0], b[1], (b[0] + b[2]) * 0.5, b[3]), True),
                        TableCell(0, 1, 1, 1, "H2 V1", ((b[0] + b[2]) * 0.5, b[1], b[2], b[3]), True),
                    ),
                    source="pdfplumber",
                    confidence=1.0,
                )
            ]

    class _Mock2x2Tatr:
        def _objs(self, cw: float, ch: float):
            return [
                ("table", (0.0, 0.0, cw, ch), 0.93),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.91),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.91),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.91),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.91),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.91),
            ]

        def detect_objects(self, crop: Image.Image):
            return self._objs(float(crop.width), float(crop.height))

        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            return objects_to_table(self._objs(float(image.width), float(image.height)), image.size, table_bbox_pt, tokens)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "one_row.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=300, height=200)
        p.insert_text((50, 60), "H1", fontsize=10)
        p.insert_text((170, 60), "H2", fontsize=10)
        p.insert_text((50, 100), "R1", fontsize=10)
        p.insert_text((170, 100), "V1", fontsize=10)
        b.save(pdf_path)
        with pdfplumber.open(str(pdf_path)) as doc:
            out = extract_tables_on_page(
                doc.pages[0],
                [(35.0, 40.0, 240.0, 125.0)],
                extractor=AutoTableExtractor(pdfplumber_extractor=_Mock1x2Plumber(), tatr_extractor=_Mock2x2Tatr()),
            )[0]
    assert out.source == "auto_tatr" and out.num_rows == 2 and out.num_cols == 2
    assert [c.text for c in out.cells] == ["H1", "H2", "R1", "V1"]


def test_pdfplumber_clipped_open_rowspan_slots_merge_and_backfill():
    from pdf.backends.table_pdfplumber import _convert_pdfplumber_table
    from pdf.models import Word

    class _BoxObj:
        def __init__(self, bbox, cells=None):
            self.bbox = bbox
            self.cells = cells

    class _FakePlumberTbl:
        bbox = (40.0, 50.0, 260.0, 170.0)
        columns = [_BoxObj((40.0, 50.0, 120.0, 170.0)), _BoxObj((120.0, 50.0, 260.0, 170.0))]
        rows = [
            _BoxObj((40.0, 50.0, 260.0, 80.0), cells=[(40.0, 50.0, 120.0, 80.0), (120.0, 50.0, 260.0, 80.0)]),
            _BoxObj((40.0, 80.0, 260.0, 110.0), cells=[None, (120.0, 80.0, 260.0, 110.0)]),
            _BoxObj((40.0, 110.0, 260.0, 140.0), cells=[None, (120.0, 110.0, 260.0, 140.0)]),
            _BoxObj((40.0, 140.0, 260.0, 170.0), cells=[None, (120.0, 140.0, 260.0, 170.0)]),
        ]

        def extract(self, **_kw):
            return [
                ["H1", "H2"],
                [None, "R1"],
                [None, "R2"],
                [None, "R3"],
            ]

    class _FakePage:
        bbox = (0.0, 0.0, 300.0, 250.0)
        # Rule between row 0 (H1) and row 1 (open slots 1..3), none between rows 1..3.
        lines = [{"x0": 40.0, "top": 80.0, "x1": 260.0, "bottom": 80.0}]
        rects = ()
        curves = ()

    words = [
        Word("H1", (50.0, 60.0, 70.0, 70.0), 10.0, False),
        Word("GroupX", (50.0, 115.0, 100.0, 125.0), 10.0, False),
    ]
    tbl = _convert_pdfplumber_table(_FakePlumberTbl(), (40.0, 50.0, 260.0, 170.0), page=_FakePage(), words=words)
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert (1, 0) in by_rc
    assert by_rc[(1, 0)].rowspan == 3
    assert by_rc[(1, 0)].text == "GroupX"
    assert by_rc[(0, 0)].rowspan == 1
    assert by_rc[(0, 0)].text == "H1"


def test_tatr_detect_objects_scale_invariant_white_padding():
    import numpy as np
    from pdf.backends.tatr_onnx import TatrOnnxTableExtractor

    class _DummySession:
        def __init__(self, expected_padded_hw):
            self.expected_padded_hw = expected_padded_hw
            self.seen_shapes = []

        def run(self, _outputs, inputs):
            arr = inputs["pixel_values"]
            self.seen_shapes.append(arr.shape)
            # Verify white border pixels remain white (normalized > 2.0 in all channels).
            assert float(arr[0, :, 0, 0].min()) > 2.0
            assert float(arr[0, :, -1, -1].min()) > 2.0
            # Box covering the unpadded region [pad..w+pad, pad..h+pad] in padded space.
            pw, ph = self.expected_padded_hw
            pad = (pw - 400) // 2
            logits = np.full((1, 2, 7), -10.0, dtype=np.float32)
            logits[0, 0, 0] = 5.0  # table
            logits[0, 1, 1] = 5.0  # table column
            boxes = np.array(
                [[
                    [0.5, 0.5, 400.0 / pw, 200.0 / ph],
                    [(pad + 45.0) / pw, 0.5, 100.0 / pw, 220.0 / ph],
                ]],
                dtype=np.float32,
            )
            return logits, boxes

    ext = TatrOnnxTableExtractor()
    ext.ensure_loaded = lambda: False
    ext._id2label = {0: "table", 1: "table column"}
    # 400x200 -> pad = max(8, min(48, round(0.04 * 400))) = 16 -> pw=432, ph=232 -> scaled longest edge 800 -> 800x430.
    sess = _DummySession((432, 232))
    ext._session = sess

    img = Image.new("RGB", (400, 200), (10, 10, 10))
    objs = ext.detect_objects(img)
    assert sess.seen_shapes == [(1, 3, 430, 800)]
    by_lbl = {lbl: box for lbl, box, _ in objs}
    assert abs(by_lbl["table"][0] - 0.0) < 1e-3 and abs(by_lbl["table"][2] - 400.0) < 1e-3
    assert abs(by_lbl["table"][1] - 0.0) < 1e-3 and abs(by_lbl["table"][3] - 200.0) < 1e-3
    # Clamped back to [0, 400] x [0, 200].
    assert by_lbl["table column"][0] == 0.0 and by_lbl["table column"][3] == 200.0
    assert abs(by_lbl["table column"][2] - 95.0) < 1e-3


def test_tatr_multicell_tier1_ink_projection_and_cjk_display_width():
    from PIL import ImageDraw

    objects = [
        ("table", (0.0, 0.0, 300.0, 80.0), 0.96),
        ("table row", (0.0, 0.0, 300.0, 40.0), 0.95),
        ("table row", (0.0, 40.0, 300.0, 80.0), 0.95),
        ("table column", (0.0, 0.0, 140.0, 80.0), 0.95),
        ("table column", (140.0, 0.0, 300.0, 80.0), 0.95),
        ("table column header", (0.0, 0.0, 300.0, 40.0), 0.95),
    ]
    # Case 1: With crop, "Col A" sits in [15..55] (col 0) and "100" sits in [220..260] (col 1),
    # separated by a wide gap even with a thin vertical rule at x=140.
    img = Image.new("RGB", (300, 80), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(140, 0), (140, 80)], fill=(0, 0, 0), width=1)
    draw.rectangle([15, 48, 35, 68], fill=(0, 0, 0))
    draw.rectangle([42, 48, 55, 68], fill=(0, 0, 0))
    draw.rectangle([220, 48, 260, 68], fill=(0, 0, 0))

    tokens = [
        ("Hdr0", (20.0, 10.0, 60.0, 30.0)),
        ("Hdr1", (180.0, 10.0, 220.0, 30.0)),
        ("Col A 100", (15.0, 48.0, 260.0, 68.0)),
    ]
    tbl_ink = objects_to_table(objects, (300, 80), (0.0, 0.0, 300.0, 80.0), tokens, crop=img)
    by_rc = {(c.row, c.col): c for c in tbl_ink.cells}
    assert by_rc[(1, 0)].text == "Col A"
    assert by_rc[(1, 1)].text == "100"

    # Case 2: Without crop, CJK characters use 2.0x display width vs 1.0x ASCII.
    # "東京 1" has widths (2+2)=4 vs 1 vs 1 -> "東京" ends at 4/6 of [20..200] = 140, "1" starts at 5/6 = 170.
    objects_cjk = [
        ("table", (0.0, 0.0, 220.0, 60.0), 0.95),
        ("table row", (0.0, 0.0, 220.0, 60.0), 0.95),
        ("table column", (0.0, 0.0, 150.0, 60.0), 0.95),
        ("table column", (150.0, 0.0, 220.0, 60.0), 0.95),
    ]
    tbl_cjk = objects_to_table(
        objects_cjk,
        (220, 60),
        (0.0, 0.0, 220.0, 60.0),
        [("東京 1", (20.0, 20.0, 200.0, 40.0))],
    )
    assert [c.text for c in tbl_cjk.cells] == ["東京", "1"]


def test_auto_raster_tier2_unspaced_cjk_split_padded_and_capped():
    import pdfplumber
    from PIL import ImageDraw

    class _Tier2Ocr:
        def __init__(self, *, empty_sub: bool = False):
            self.sub_calls = 0
            self.sub_sizes = []
            self.empty_sub = empty_sub

        def recognize(self, image: Image.Image):
            if image.width >= 200:
                return [
                    OcrLine("項目", (20.0, 8.0, 65.0, 28.0), 0.98),
                    OcrLine("値", (180.0, 8.0, 210.0, 28.0), 0.98),
                    # Single unspaced CJK token spanning both columns across a clear >1.5*line_h whitespace gap.
                    OcrLine("東京大阪", (20.0, 46.0, 230.0, 66.0), 0.95),
                ]
            self.sub_calls += 1
            self.sub_sizes.append(image.size)
            # Verify +16 px white padding on all 4 sides.
            assert image.getpixel((0, 0)) == (255, 255, 255)
            assert image.getpixel((image.width - 1, image.height - 1)) == (255, 255, 255)
            if self.empty_sub:
                return []
            txt = "東京" if self.sub_calls % 2 == 1 else "大阪"
            return [OcrLine(txt, (16.0, 16.0, float(image.width - 16), float(image.height - 16)), 0.97)]

    class _FakeTatr:
        def extract(self, image: Image.Image, table_bbox_pt, tokens=()):
            cw, ch = float(image.width), float(image.height)
            objs = [
                ("table", (0.0, 0.0, cw, ch), 0.93),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.92),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.92),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.92),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.92),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.92),
            ]
            return objects_to_table(objs, image.size, table_bbox_pt, tokens, crop=image)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "tier2.pdf"
        b = TestPdfBuilder()
        p = b.new_page(width=300, height=160)
        b.save(pdf_path)

        # Render synthetic crop with two dark ink blocks in row 1 separated by > 1.5 * line_h white gap.
        crop_img = Image.new("RGB", (260, 80), (255, 255, 255))
        draw = ImageDraw.Draw(crop_img)
        draw.rectangle([20, 46, 70, 66], fill=(0, 0, 0))
        draw.rectangle([180, 46, 230, 66], fill=(0, 0, 0))

        import pdf.backends.table_auto as ta_mod

        orig_crop = ta_mod.crop_page_region
        ta_mod.crop_page_region = lambda _pg, box, _dpi=250: (crop_img, box)
        try:
            with pdfplumber.open(str(pdf_path)) as doc:
                ocr_ok = _Tier2Ocr(empty_sub=False)
                tbl_ok = AutoTableExtractor(tatr_extractor=_FakeTatr(), ocr_recognizer=ocr_ok).extract_from_page(
                    doc.pages[0], [(20.0, 20.0, 280.0, 100.0)], is_raster=True
                )[0]
                assert ocr_ok.sub_calls == 2
                assert all(w >= 32 and h >= 32 for w, h in ocr_ok.sub_sizes)
                by_rc = {(c.row, c.col): c for c in tbl_ok.cells}
                assert by_rc[(1, 0)].text == "東京" and by_rc[(1, 1)].text == "大阪"

                # Empty sub-cell OCR retains original token rather than dropping text.
                ocr_empty = _Tier2Ocr(empty_sub=True)
                tbl_keep = AutoTableExtractor(tatr_extractor=_FakeTatr(), ocr_recognizer=ocr_empty).extract_from_page(
                    doc.pages[0], [(20.0, 20.0, 280.0, 100.0)], is_raster=True
                )[0]
                assert ocr_empty.sub_calls == 1
                assert any("東京大阪" in c.text for c in tbl_keep.cells)
        finally:
            ta_mod.crop_page_region = orig_crop


def test_tatr_low_conf_span_guard_bordered_and_borderless():
    from PIL import ImageDraw

    base_grid = [
        ("table", (0.0, 0.0, 200.0, 120.0), 0.96),
        ("table row", (0.0, 0.0, 200.0, 40.0), 0.95),
        ("table row", (0.0, 40.0, 200.0, 80.0), 0.95),
        ("table row", (0.0, 80.0, 200.0, 120.0), 0.95),
        ("table column", (0.0, 0.0, 100.0, 120.0), 0.95),
        ("table column", (100.0, 0.0, 200.0, 120.0), 0.95),
        ("table column header", (0.0, 0.0, 200.0, 40.0), 0.95),
    ]

    # 1. Bordered internal vertical line across x=100 rejects 0.65 colspan=2 (even with 1 token).
    bordered_img = Image.new("RGB", (200, 120), (255, 255, 255))
    ImageDraw.Draw(bordered_img).line([(100, 0), (100, 120)], fill=(0, 0, 0), width=2)
    tbl_bordered = objects_to_table(
        base_grid + [("table spanning cell", (0.0, 0.0, 200.0, 40.0), 0.65)],
        (200, 120),
        (0.0, 0.0, 200.0, 120.0),
        [("Summary", (20.0, 12.0, 75.0, 28.0))],
        crop=bordered_img,
    )
    assert all(c.colspan == 1 for c in tbl_bordered.cells)

    # 2. Borderless colspan=2 with 2 independent token clusters (>= 1.2 * line_h gap) rejects 0.65 span.
    borderless_img = Image.new("RGB", (200, 120), (255, 255, 255))
    tbl_borderless_rej = objects_to_table(
        base_grid + [("table spanning cell", (0.0, 40.0, 200.0, 80.0), 0.65)],
        (200, 120),
        (0.0, 0.0, 200.0, 120.0),
        [("12.3", (25.0, 52.0, 60.0, 68.0)), ("45.6", (135.0, 52.0, 170.0, 68.0))],
        crop=borderless_img,
    )
    assert all(c.colspan == 1 for c in tbl_borderless_rej.cells)

    # 3. Borderless rowspan=2 with independent tokens in >= 2 sub-rows rejects 0.65 span.
    tbl_rowspan_rej = objects_to_table(
        base_grid + [("table spanning cell", (0.0, 40.0, 100.0, 120.0), 0.65)],
        (200, 120),
        (0.0, 0.0, 200.0, 120.0),
        [("RowA", (20.0, 52.0, 60.0, 68.0)), ("RowB", (20.0, 92.0, 60.0, 108.0))],
        crop=borderless_img,
    )
    assert all(c.rowspan == 1 for c in tbl_rowspan_rej.cells)

    # 4. Clean [0.58, 0.72) span with NO internal line and single centered token cluster is accepted.
    tbl_accept = objects_to_table(
        base_grid + [("table spanning cell", (0.0, 0.0, 200.0, 40.0), 0.65)],
        (200, 120),
        (0.0, 0.0, 200.0, 120.0),
        [("Total", (75.0, 12.0, 125.0, 28.0)), ("Metrics", (80.0, 12.0, 125.0, 28.0))],
        crop=borderless_img,
    )
    by_rc = {(c.row, c.col): c for c in tbl_accept.cells}
    assert by_rc[(0, 0)].colspan == 2


def test_g4_empty_track_gate_protects_sparse_matrix_and_catches_oversegmented():
    import pdfplumber
    from pdf.backends.table_pdfplumber import PdfPlumberTableExtractor

    class _CompactTatr:
        def __init__(self):
            self.detect_calls = 0

        def detect_objects(self, crop: Image.Image):
            self.detect_calls += 1
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.94),
                ("table row", (0.0, 0.0, cw, ch * 0.5), 0.92),
                ("table row", (0.0, ch * 0.5, cw, ch), 0.92),
                ("table column", (0.0, 0.0, cw * 0.5, ch), 0.92),
                ("table column", (cw * 0.5, 0.0, cw, ch), 0.92),
                ("table column header", (0.0, 0.0, cw, ch * 0.5), 0.92),
            ]

        def extract(self, *_args, **_kwargs):
            raise AssertionError("TATR extract() must not run when detect_objects() result is reused")

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "g4_tracks.pdf"
        b = TestPdfBuilder()
        # Page 1: 4x4 sparse ruled matrix (empty_cell_frac=12/16=0.75, empty_row_frac=0, empty_col_frac=0).
        p1 = b.new_page(width=400, height=300)
        for x in (40, 100, 160, 220, 280):
            p1.draw_line((x, 40), (x, 200), width=0.5)
        for y in (40, 80, 120, 160, 200):
            p1.draw_line((40, y), (280, y), width=0.5)
        p1.insert_text((50, 64), "M0", fontsize=10)
        p1.insert_text((110, 104), "M1", fontsize=10)
        p1.insert_text((170, 144), "M2", fontsize=10)
        p1.insert_text((230, 184), "M3", fontsize=10)

        # Page 2: 2x2 table over-segmented by extra empty spacer rows (5x2, 3/5 empty rows >= 0.25).
        p2 = b.new_page(width=400, height=300)
        for x in (40, 160, 280):
            p2.draw_line((x, 40), (x, 200), width=0.5)
        for y in (40, 60, 100, 120, 160, 200):
            p2.draw_line((40, y), (280, y), width=0.5)
        p2.insert_text((55, 84), "H1", fontsize=10)
        p2.insert_text((175, 84), "H2", fontsize=10)
        p2.insert_text((55, 144), "V1", fontsize=10)
        p2.insert_text((175, 144), "V2", fontsize=10)

        # Page 3: non-strict filled rects only (used_strict_lines=False), 1 empty row in 5 (0.20) + 1 empty col in 6 (0.167) >= 0.30.
        p3 = b.new_page(width=400, height=300)
        for c_i, x0 in enumerate((40, 80, 120, 160, 200, 240)):
            for r_i, y0 in enumerate((40, 70, 100, 130, 160)):
                p3.draw_rect((x0, y0, x0 + 40, y0 + 30), fill=True, stroke=False, width=0.0)
        for x in (40, 280):
            p3.draw_line((x, 40), (x, 190), width=0.5)
        p3.insert_text((50, 58), "A1", fontsize=9)
        p3.insert_text((130, 58), "B1", fontsize=9)
        p3.insert_text((50, 118), "A2", fontsize=9)
        p3.insert_text((130, 118), "B2", fontsize=9)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            pl_ext = PdfPlumberTableExtractor()
            pl_sparse = pl_ext.extract_from_page(doc.pages[0], [(38.0, 38.0, 282.0, 202.0)])
            assert pl_sparse[0].num_rows == 4 and pl_sparse[0].num_cols == 4
            assert pl_ext.last_used_strict_lines == [True]

            tatr1 = _CompactTatr()
            out_sparse = AutoTableExtractor(tatr_extractor=tatr1).extract_from_page(
                doc.pages[0], [(38.0, 38.0, 282.0, 202.0)]
            )[0]
            assert out_sparse.source == "auto_refined"
            assert out_sparse.num_rows == 4 and out_sparse.num_cols == 4
            assert tatr1.detect_calls == 1

            tatr2 = _CompactTatr()
            out_overseg = AutoTableExtractor(tatr_extractor=tatr2).extract_from_page(
                doc.pages[1], [(38.0, 38.0, 282.0, 202.0)]
            )[0]
            assert out_overseg.source == "auto_tatr"
            assert out_overseg.num_rows == 2 and out_overseg.num_cols == 2
            assert tatr2.detect_calls == 1

            class _FakeNonStrictPlumber:
                last_used_strict_lines = [False]

                def extract_from_page(self, _page, table_boxes_pt, **_kw):
                    bx = table_boxes_pt[0]
                    cells = []
                    for r in range(5):
                        for c in range(6):
                            txt = ""
                            if r in (0, 2) and c in (0, 2):
                                txt = f"R{r}C{c}"
                            elif r in (1, 4) and c in (1, 3, 5):
                                txt = f"X{r}{c}"
                            cells.append(
                                TableCell(
                                    r, c, 1, 1, txt,
                                    (bx[0] + c * 40.0, bx[1] + r * 30.0, bx[0] + (c + 1) * 40.0, bx[1] + (r + 1) * 30.0),
                                    is_header=(r == 0),
                                )
                            )
                    # Leave row 3 and col 4 completely empty -> 1/5 + 1/6 = 0.367 >= 0.30.
                    for i, cell in enumerate(list(cells)):
                        if cell.row == 3 or cell.col == 4:
                            cells[i] = TableCell(cell.row, cell.col, 1, 1, "", cell.bbox, cell.is_header)
                    return [ExtractedTable(bx, 5, 6, tuple(cells), "pdfplumber", 1.0)]

            from pdf.models import Word

            fake_words = [
                Word("R0C0", (45.0, 50.0, 75.0, 62.0), 9.0, False),
                Word("R0C2", (125.0, 50.0, 155.0, 62.0), 9.0, False),
                Word("X11", (85.0, 80.0, 115.0, 92.0), 9.0, False),
                Word("R2C0", (45.0, 110.0, 75.0, 122.0), 9.0, False),
                Word("R2C2", (125.0, 110.0, 155.0, 122.0), 9.0, False),
                Word("X43", (165.0, 170.0, 195.0, 182.0), 9.0, False),
                Word("X45", (245.0, 170.0, 275.0, 182.0), 9.0, False),
            ]
            tatr3 = _CompactTatr()
            out_nonstrict = AutoTableExtractor(
                pdfplumber_extractor=_FakeNonStrictPlumber(),
                tatr_extractor=tatr3,
            ).extract_from_page(doc.pages[2], [(40.0, 40.0, 280.0, 190.0)], words=fake_words)[0]
            assert out_nonstrict.source == "auto_tatr"
            assert out_nonstrict.num_rows == 2 and out_nonstrict.num_cols == 2


def test_g4_booktabs_geometric_gate_and_single_eval_box_call():
    import pdfplumber

    class _BooktabsTatr:
        def __init__(self):
            self.detect_calls = 0

        def detect_objects(self, crop: Image.Image):
            self.detect_calls += 1
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.95),
                ("table row", (0.0, 0.0, cw, ch * 0.25), 0.94),
                ("table row", (0.0, ch * 0.25, cw, ch * 0.50), 0.93),
                ("table row", (0.0, ch * 0.50, cw, ch * 0.75), 0.92),
                ("table row", (0.0, ch * 0.75, cw, ch), 0.91),
                ("table column", (0.0, 0.0, cw / 3.0, ch), 0.94),
                ("table column", (cw / 3.0, 0.0, 2.0 * cw / 3.0, ch), 0.94),
                ("table column", (2.0 * cw / 3.0, 0.0, cw, ch), 0.94),
                ("table column header", (0.0, 0.0, cw, ch * 0.25), 0.94),
            ]

        def extract(self, *_args, **_kwargs):
            raise AssertionError("extract() should not be called when single detect_objects() on eval_box suffices")

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "booktabs.pdf"
        b = TestPdfBuilder()
        # Page 1: booktabs 2x3 in pdfplumber (header + 1 body row spanning 3 data rows across 3 cols).
        p1 = b.new_page(width=400, height=300)
        for x in (40, 140, 240, 340):
            p1.draw_line((x, 40), (x, 200), width=0.5)
        for y in (40, 80, 200):
            p1.draw_line((40, y), (340, y), width=0.5)
        p1.insert_text((55, 64), "Item", fontsize=9)
        p1.insert_text((155, 64), "Q1", fontsize=9)
        p1.insert_text((255, 64), "Q2", fontsize=9)
        for r_idx, (name, v1, v2, y_pt) in enumerate([("A", "10", "11", 104), ("B", "20", "21", 144), ("C", "30", "31", 184)]):
            p1.insert_text((55, y_pt), name, fontsize=9)
            p1.insert_text((155, y_pt), v1, fontsize=9)
            p1.insert_text((255, y_pt), v2, fontsize=9)

        # Page 2: 2x3 where ONLY 1 column has 2 vertical clusters (wrapped note) -> must stay auto_refined.
        p2 = b.new_page(width=400, height=300)
        for x in (40, 140, 240, 340):
            p2.draw_line((x, 40), (x, 160), width=0.5)
        for y in (40, 80, 160):
            p2.draw_line((40, y), (340, y), width=0.5)
        p2.insert_text((55, 64), "Key", fontsize=9)
        p2.insert_text((155, 64), "Note", fontsize=9)
        p2.insert_text((255, 64), "Val", fontsize=9)
        p2.insert_text((55, 118), "K1", fontsize=9)
        p2.insert_text((155, 102), "Line one", fontsize=9)
        p2.insert_text((155, 138), "Line two", fontsize=9)
        p2.insert_text((255, 118), "99", fontsize=9)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            tatr_bt = _BooktabsTatr()
            tbl_bt = AutoTableExtractor(tatr_extractor=tatr_bt).extract_from_page(
                doc.pages[0], [(36.0, 36.0, 344.0, 204.0)]
            )[0]
            assert tatr_bt.detect_calls == 1
            assert tbl_bt.source == "auto_tatr"
            assert tbl_bt.num_rows == 4 and tbl_bt.num_cols == 3

            tatr_wrap = _BooktabsTatr()
            tbl_wrap = AutoTableExtractor(tatr_extractor=tatr_wrap).extract_from_page(
                doc.pages[1], [(36.0, 36.0, 344.0, 164.0)]
            )[0]
            assert tatr_wrap.detect_calls == 1
            assert tbl_wrap.source == "auto_refined"
            assert tbl_wrap.num_rows == 2 and tbl_wrap.num_cols == 3


def test_g4_borderline_header_rescue_bold_and_shaded_vs_kv():
    import pdfplumber
    from pdf.backends.table_auto import _is_row0_styled

    class _BorderlineHdrTatr:
        def detect_objects(self, crop: Image.Image):
            cw, ch = float(crop.width), float(crop.height)
            return [
                ("table", (0.0, 0.0, cw, ch), 0.96),
                ("table row", (0.0, 0.0, cw, ch / 3.0), 0.94),
                ("table row", (0.0, ch / 3.0, cw, 2.0 * ch / 3.0), 0.94),
                ("table row", (0.0, 2.0 * ch / 3.0, cw, ch), 0.94),
                ("table column header", (0.0, 0.0, cw, ch / 3.0), 0.45),
            ]

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "hdr_rescue.pdf"
        b = TestPdfBuilder()
        # Page 1: unstyled KV table -> 0.45 header must NOT be rescued.
        p1 = b.new_page(width=400, height=300)
        for x in (40, 160, 280):
            p1.draw_line((x, 40), (x, 130), width=0.5)
        for y in (40, 70, 100, 130):
            p1.draw_line((40, y), (280, y), width=0.5)
        p1.insert_text((50, 58), "Name", fontsize=10, bold=False)
        p1.insert_text((170, 58), "DocuMind", fontsize=10, bold=False)
        p1.insert_text((50, 88), "Mode", fontsize=10, bold=False)
        p1.insert_text((170, 88), "Auto", fontsize=10, bold=False)
        p1.insert_text((50, 118), "Ver", fontsize=10, bold=False)
        p1.insert_text((170, 118), "2.0", fontsize=10, bold=False)

        # Page 2: bold header row 0 + regular body -> 0.45 header MUST be rescued.
        p2 = b.new_page(width=400, height=300)
        for x in (40, 160, 280):
            p2.draw_line((x, 40), (x, 130), width=0.5)
        for y in (40, 70, 100, 130):
            p2.draw_line((40, y), (280, y), width=0.5)
        p2.insert_text((50, 58), "Metric", fontsize=10, bold=True)
        p2.insert_text((170, 58), "Score", fontsize=10, bold=True)
        p2.insert_text((50, 88), "Acc", fontsize=10, bold=False)
        p2.insert_text((170, 88), "0.95", fontsize=10, bold=False)
        p2.insert_text((50, 118), "F1", fontsize=10, bold=False)
        p2.insert_text((170, 118), "0.93", fontsize=10, bold=False)
        b.save(pdf_path)

        with pdfplumber.open(str(pdf_path)) as doc:
            kv_tbl = AutoTableExtractor(tatr_extractor=_BorderlineHdrTatr()).extract_from_page(
                doc.pages[0], [(38.0, 38.0, 282.0, 132.0)]
            )[0]
            assert kv_tbl.source == "auto_refined"
            assert all(not c.is_header for c in kv_tbl.cells)

            bold_tbl = AutoTableExtractor(tatr_extractor=_BorderlineHdrTatr()).extract_from_page(
                doc.pages[1], [(38.0, 38.0, 282.0, 132.0)]
            )[0]
            assert bold_tbl.source == "auto_refined"
            assert all(c.is_header == (c.row == 0) for c in bold_tbl.cells)

    # Shaded row 0 vs zebra striping via _is_row0_styled + refine_table_headers.
    from PIL import ImageDraw

    tbl_3x2 = ExtractedTable(
        bbox=(0.0, 0.0, 200.0, 90.0),
        num_rows=3,
        num_cols=2,
        cells=(
            TableCell(0, 0, 1, 1, "H1", (0.0, 0.0, 100.0, 30.0), False),
            TableCell(0, 1, 1, 1, "H2", (100.0, 0.0, 200.0, 30.0), False),
            TableCell(1, 0, 1, 1, "A", (0.0, 30.0, 100.0, 60.0), False),
            TableCell(1, 1, 1, 1, "1", (100.0, 30.0, 200.0, 60.0), False),
            TableCell(2, 0, 1, 1, "B", (0.0, 60.0, 100.0, 90.0), False),
            TableCell(2, 1, 1, 1, "2", (100.0, 60.0, 200.0, 90.0), False),
        ),
        source="pdfplumber",
        confidence=1.0,
    )
    shaded_img = Image.new("RGB", (200, 90), (255, 255, 255))
    ImageDraw.Draw(shaded_img).rectangle([0, 0, 200, 30], fill=(215, 225, 235))
    assert _is_row0_styled(tbl_3x2, (), shaded_img, (0.0, 0.0, 200.0, 90.0)) is True
    rescued = refine_table_headers(
        tbl_3x2,
        [("table column header", (0.0, 0.0, 200.0, 30.0), 0.45), ("table row", (0.0, 30.0, 200.0, 60.0), 0.9)],
        (200, 90),
        (0.0, 0.0, 200.0, 90.0),
        row0_styled=True,
    )
    assert all(c.is_header == (c.row == 0) for c in rescued.cells)

    zebra_img = Image.new("RGB", (200, 90), (255, 255, 255))
    ImageDraw.Draw(zebra_img).rectangle([0, 0, 200, 30], fill=(230, 230, 230))
    ImageDraw.Draw(zebra_img).rectangle([0, 60, 200, 90], fill=(230, 230, 230))
    assert _is_row0_styled(tbl_3x2, (), zebra_img, (0.0, 0.0, 200.0, 90.0)) is False


def test_g5_split_undersegmented_rows_rule_and_borderless_guards():
    from PIL import ImageDraw
    from pdf.backends.tatr_onnx import _crop_to_gray, _split_undersegmented_rows

    # 1. Bordered table: wrapped 2-line body row WITHOUT internal horizontal line stays unsplit;
    # WITH internal horizontal line between sub-lines splits cleanly.
    row_ivs = [(0.0, 40.0), (40.0, 80.0), (80.0, 160.0)]
    row_sc = [0.95, 0.94, 0.92]
    col_ivs = [(0.0, 150.0), (150.0, 300.0)]
    toks = [
        (10.0, 10.0, 50.0, 26.0),
        (160.0, 10.0, 200.0, 26.0),
        (10.0, 50.0, 50.0, 66.0),
        (160.0, 50.0, 200.0, 66.0),
        (10.0, 90.0, 90.0, 106.0),
        (160.0, 90.0, 240.0, 106.0),
        (10.0, 128.0, 90.0, 144.0),
        (160.0, 128.0, 240.0, 144.0),
    ]
    img_bordered_no_internal = Image.new("RGB", (300, 160), (255, 255, 255))
    d1 = ImageDraw.Draw(img_bordered_no_internal)
    d1.line([(0, 40), (300, 40)], fill=(0, 0, 0), width=2)
    d1.line([(0, 80), (300, 80)], fill=(0, 0, 0), width=2)
    out_r, _, did_split = _split_undersegmented_rows(
        row_ivs, row_sc, col_ivs, toks, 160.0, {0}, _crop_to_gray(img_bordered_no_internal)
    )
    assert did_split is False and len(out_r) == 3

    img_bordered_with_internal = img_bordered_no_internal.copy()
    ImageDraw.Draw(img_bordered_with_internal).line([(0, 117), (300, 117)], fill=(0, 0, 0), width=2)
    out_r2, _, did_split2 = _split_undersegmented_rows(
        row_ivs, row_sc, col_ivs, toks, 160.0, {0}, _crop_to_gray(img_bordered_with_internal)
    )
    assert did_split2 is True and len(out_r2) == 4

    # 2. Borderless table: tall row with wide gap splits on non-prose, stays unsplit on wrapped continuous prose.
    img_borderless = Image.new("RGB", (300, 160), (255, 255, 255))
    out_bl, _, did_bl = _split_undersegmented_rows(
        row_ivs,
        row_sc,
        col_ivs,
        toks,
        160.0,
        {0},
        _crop_to_gray(img_borderless),
        tok_texts=["H1", "H2", "R1", "10", "R2", "20", "R3", "30"],
    )
    assert did_bl is True and len(out_bl) == 4

    out_prose, _, did_prose = _split_undersegmented_rows(
        row_ivs,
        row_sc,
        col_ivs,
        toks,
        160.0,
        {0},
        _crop_to_gray(img_borderless),
        tok_texts=["H1", "H2", "R1", "10", "Total operating cost", "Quarterly revenue note", "for current period.", "excluding tax items."],
    )
    assert did_prose is False and len(out_prose) == 3


def test_g5_multitier_header_split_and_span_synthesis():
    from pdf.backends.tatr_onnx import _has_valid_grid

    # Single TATR header row [0..60] containing 2 tiers without spanning cell -> splits & synthesizes colspan + rowspan.
    objects = [
        ("table", (0.0, 0.0, 360.0, 120.0), 0.98),
        ("table column", (0.0, 0.0, 90.0, 120.0), 0.95),
        ("table column", (90.0, 0.0, 180.0, 120.0), 0.95),
        ("table column", (180.0, 0.0, 270.0, 120.0), 0.95),
        ("table column", (270.0, 0.0, 360.0, 120.0), 0.95),
        ("table row", (0.0, 0.0, 360.0, 60.0), 0.96),
        ("table row", (0.0, 60.0, 360.0, 120.0), 0.95),
        ("table column header", (0.0, 0.0, 360.0, 60.0), 0.96),
    ]
    tokens = [
        ("Param", (15.0, 22.0, 65.0, 38.0)),
        ("Limits", (155.0, 8.0, 205.0, 24.0)),
        ("Unit", (290.0, 22.0, 330.0, 38.0)),
        ("Min", (115.0, 36.0, 150.0, 52.0)),
        ("Max", (205.0, 36.0, 240.0, 52.0)),
        ("Voltage", (15.0, 82.0, 70.0, 98.0)),
        ("1.0", (120.0, 82.0, 145.0, 98.0)),
        ("5.0", (210.0, 82.0, 235.0, 98.0)),
        ("V", (305.0, 82.0, 320.0, 98.0)),
    ]
    tbl = objects_to_table(objects, (360, 120), (0.0, 0.0, 360.0, 120.0), tokens)
    assert _has_valid_grid(tbl)
    assert tbl.num_rows == 3 and tbl.num_cols == 4
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 0)].rowspan == 2 and by_rc[(0, 0)].text == "Param" and by_rc[(0, 0)].is_header
    assert by_rc[(0, 1)].colspan == 2 and by_rc[(0, 1)].text == "Limits" and by_rc[(0, 1)].is_header
    assert by_rc[(0, 3)].rowspan == 2 and by_rc[(0, 3)].text == "Unit" and by_rc[(0, 3)].is_header
    assert by_rc[(1, 1)].text == "Min" and by_rc[(1, 2)].text == "Max"

    # Normal 2-line wrapped headers per column (no upper X-cluster spanning >= 2 cols) must NOT split.
    wrapped_objs = [
        ("table", (0.0, 0.0, 200.0, 100.0), 0.98),
        ("table column", (0.0, 0.0, 100.0, 100.0), 0.95),
        ("table column", (100.0, 0.0, 200.0, 100.0), 0.95),
        ("table row", (0.0, 0.0, 200.0, 55.0), 0.96),
        ("table row", (0.0, 55.0, 200.0, 100.0), 0.95),
        ("table column header", (0.0, 0.0, 200.0, 55.0), 0.96),
    ]
    wrapped_toks = [
        ("Total", (20.0, 8.0, 60.0, 24.0)),
        ("Revenue", (20.0, 30.0, 75.0, 46.0)),
        ("Net", (120.0, 8.0, 150.0, 24.0)),
        ("Income", (120.0, 30.0, 175.0, 46.0)),
        ("100", (30.0, 70.0, 60.0, 86.0)),
        ("20", (130.0, 70.0, 155.0, 86.0)),
    ]
    tbl_wrapped = objects_to_table(wrapped_objs, (200, 100), (0.0, 0.0, 200.0, 100.0), wrapped_toks)
    assert tbl_wrapped.num_rows == 2 and tbl_wrapped.num_cols == 2

    # Caption line above table column header inside row 0 must NOT split off into a fake leading row.
    cap_objs = [
        ("table", (0.0, 0.0, 300.0, 110.0), 0.98),
        ("table column", (0.0, 0.0, 100.0, 110.0), 0.95),
        ("table column", (100.0, 0.0, 200.0, 110.0), 0.95),
        ("table column", (200.0, 0.0, 300.0, 110.0), 0.95),
        ("table row", (0.0, 0.0, 300.0, 58.0), 0.96),
        ("table row", (0.0, 58.0, 300.0, 110.0), 0.95),
        ("table column header", (0.0, 28.0, 300.0, 58.0), 0.94),
    ]
    cap_toks = [
        ("Table 2 Structure of Dutch questionnaire", (10.0, 4.0, 260.0, 20.0)),
        ("Dimensions", (15.0, 34.0, 85.0, 50.0)),
        ("Scale", (130.0, 34.0, 170.0, 50.0)),
        ("Example", (225.0, 34.0, 280.0, 50.0)),
        ("Work", (25.0, 72.0, 65.0, 88.0)),
        ("Pace", (135.0, 72.0, 165.0, 88.0)),
        ("Fast?", (235.0, 72.0, 270.0, 88.0)),
    ]
    tbl_cap = objects_to_table(cap_objs, (300, 110), (0.0, 0.0, 300.0, 110.0), cap_toks)
    assert tbl_cap.num_rows == 2 and tbl_cap.num_cols == 3


def test_g5_internal_rule_glyph_safety_and_low_conf_span_thresholds():
    from PIL import ImageDraw
    from pdf.backends.tatr_onnx import _has_internal_rule, _passes_low_conf_span_guard

    # 1. Short cell (< 18px) or partial tall glyph 'I' (< 85% cell height) does NOT kill 0.80 colspan.
    short_img = Image.new("RGB", (200, 40), (255, 255, 255))
    ImageDraw.Draw(short_img).line([(100, 0), (100, 16)], fill=(0, 0, 0), width=2)
    tbl_short = objects_to_table(
        [
            ("table", (0.0, 0.0, 200.0, 40.0), 0.96),
            ("table row", (0.0, 0.0, 200.0, 16.0), 0.95),
            ("table row", (0.0, 16.0, 200.0, 40.0), 0.95),
            ("table column", (0.0, 0.0, 100.0, 40.0), 0.95),
            ("table column", (100.0, 0.0, 200.0, 40.0), 0.95),
            ("table column header", (0.0, 0.0, 200.0, 16.0), 0.95),
            ("table spanning cell", (0.0, 0.0, 200.0, 16.0), 0.80),
        ],
        (200, 40),
        (0.0, 0.0, 200.0, 40.0),
        [("I", (98.0, 2.0, 102.0, 14.0)), ("1", (40.0, 22.0, 50.0, 34.0)), ("2", (140.0, 22.0, 150.0, 34.0))],
        crop=short_img,
    )
    assert {(c.row, c.col): c for c in tbl_short.cells}[(0, 0)].colspan == 2

    # 2. Tall cell (h=30 >= 18px) with a thin continuous vertical stroke right at x=100 rejects 0.80 colspan,
    # whereas a vertical stroke 9px away (> tol_x <= 6px) does NOT trigger _has_internal_rule.
    tall_img = Image.new("RGB", (200, 60), (255, 255, 255))
    ImageDraw.Draw(tall_img).line([(109, 0), (109, 30)], fill=(0, 0, 0), width=2)
    import numpy as np

    gray_off = np.asarray(tall_img.convert("L"), dtype=np.uint8)
    assert _has_internal_rule(gray_off, 0.0, 0.0, 200.0, 30.0, [100.0], ()) is False

    ImageDraw.Draw(tall_img).line([(100, 0), (100, 30)], fill=(0, 0, 0), width=2)
    gray_on = np.asarray(tall_img.convert("L"), dtype=np.uint8)
    assert _has_internal_rule(gray_on, 0.0, 0.0, 200.0, 30.0, [100.0], ()) is True

    # 3. _passes_low_conf_span_guard y_gap thresholds: < 0.70*line_h keeps merged;
    # [0.70, 0.95)*line_h rejects discrete numbers and keeps wrapped prose; >= 0.95*line_h rejects.
    r_ivs = [(0.0, 30.0), (30.0, 60.0)]
    c_ivs = [(0.0, 100.0), (100.0, 200.0)]
    # line_h = 20.0; gap=10 (0.50*line_h < 0.70) -> True.
    assert _passes_low_conf_span_guard(
        None, r_ivs, c_ivs, [(20.0, 8.0, 80.0, 28.0), (20.0, 38.0, 80.0, 58.0)], 0, 1, 0, 0, tok_texts=["10", "20"]
    ) is True
    # gap=16 (0.80*line_h in [0.70, 0.95)): discrete numbers -> False; wrapped prose -> True.
    tok_mid = [(20.0, 6.0, 80.0, 26.0), (20.0, 42.0, 80.0, 62.0)]
    assert _passes_low_conf_span_guard(
        None, r_ivs, [(0.0, 100.0)], tok_mid, 0, 1, 0, 0, tok_texts=["12.3", "45.6"]
    ) is False
    assert _passes_low_conf_span_guard(
        None, r_ivs, [(0.0, 100.0)], tok_mid, 0, 1, 0, 0, tok_texts=["Operating", "expenses"]
    ) is True
    # gap=20 (1.00*line_h >= 0.95): always False.
    assert _passes_low_conf_span_guard(
        None, r_ivs, [(0.0, 100.0)], [(20.0, 2.0, 80.0, 22.0), (20.0, 42.0, 80.0, 62.0)], 0, 1, 0, 0, tok_texts=["Operating", "expenses"]
    ) is False


def test_g5_collapse_multiline_rows_rule_and_content_guards():
    from PIL import ImageDraw
    from pdf.backends.tatr_onnx import _collapse_multiline_rows, _crop_to_gray

    # 1. 4-col table with 2 spanned cols + 2 wrapped prose cols (previously blocked by n_spanning > 2*n_multi) collapses!
    cells_wrap = [
        TableCell(0, 0, 2, 1, "ID-1", (0.0, 0.0, 50.0, 60.0), False),
        TableCell(0, 1, 1, 1, "Fast vector", (50.0, 0.0, 150.0, 30.0), False),
        TableCell(0, 2, 1, 1, "Low memory", (150.0, 0.0, 250.0, 30.0), False),
        TableCell(0, 3, 2, 1, "OK", (250.0, 0.0, 300.0, 60.0), False),
        TableCell(1, 1, 1, 1, "rendering mode", (50.0, 30.0, 150.0, 60.0), False),
        TableCell(1, 2, 1, 1, "footprint here", (150.0, 30.0, 250.0, 60.0), False),
    ]
    collapsed, n_rows = _collapse_multiline_rows(cells_wrap, 2, 4)
    assert n_rows == 1
    by_rc = {(c.row, c.col): c for c in collapsed}
    assert by_rc[(0, 1)].text == "Fast vector rendering mode"
    assert by_rc[(0, 2)].text == "Low memory footprint here"

    # 2. Internal horizontal ruling across unspanned col blocks collapse.
    rule_img = Image.new("RGB", (300, 60), (255, 255, 255))
    ImageDraw.Draw(rule_img).line([(50, 30), (250, 30)], fill=(0, 0, 0), width=2)
    kept_rule, n_rule = _collapse_multiline_rows(
        cells_wrap, 2, 4, crop_gray=_crop_to_gray(rule_img), table_bbox_pt=(0.0, 0.0, 300.0, 60.0)
    )
    assert n_rule == 2 and len(kept_rule) == 6

    # 3. Unspanned col with discrete numeric/categorical values blocks collapse.
    cells_num = [
        TableCell(0, 0, 2, 1, "S1", (0.0, 0.0, 100.0, 60.0), False),
        TableCell(0, 1, 1, 1, "10.5", (100.0, 0.0, 200.0, 30.0), False),
        TableCell(0, 2, 2, 1, "Done", (200.0, 0.0, 300.0, 60.0), False),
        TableCell(1, 1, 1, 1, "20.5", (100.0, 30.0, 200.0, 60.0), False),
    ]
    _, n_num = _collapse_multiline_rows(cells_num, 2, 3)
    assert n_num == 2

    cells_cat = [
        TableCell(0, 0, 2, 1, "S1", (0.0, 0.0, 100.0, 60.0), False),
        TableCell(0, 1, 1, 1, "Pass", (100.0, 0.0, 200.0, 30.0), False),
        TableCell(0, 2, 2, 1, "Done", (200.0, 0.0, 300.0, 60.0), False),
        TableCell(1, 1, 1, 1, "Fail", (100.0, 30.0, 200.0, 60.0), False),
    ]
    _, n_cat = _collapse_multiline_rows(cells_cat, 2, 3)
    assert n_cat == 2


def test_rapid_table_unitable_conversion_and_registry():
    import numpy as np
    from pdf.backends import registered
    from pdf.backends.table_rapid import rapid_output_to_table

    assert "unitable" in registered("table")
    assert "auto-unitable" in registered("table")

    cell_bboxes = np.asarray(
        [
            [0.0, 0.0, 100.0, 50.0],
            [100.0, 0.0, 300.0, 50.0],
            [0.0, 50.0, 100.0, 150.0],
            [100.0, 50.0, 200.0, 100.0],
            [200.0, 50.0, 300.0, 100.0],
            [100.0, 100.0, 200.0, 150.0],
            [200.0, 100.0, 300.0, 150.0],
        ],
        dtype=np.float32,
    )
    logic_points = np.asarray(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 2],
            [1, 2, 0, 0],
            [1, 1, 1, 1],
            [1, 1, 2, 2],
            [2, 2, 1, 1],
            [2, 2, 2, 2],
        ],
        dtype=np.int64,
    )
    tokens = [
        ("項目", (20.0, 10.0, 60.0, 30.0)),
        ("数値", (160.0, 10.0, 220.0, 30.0)),
        ("A", (20.0, 90.0, 50.0, 110.0)),
        ("1", (130.0, 65.0, 150.0, 85.0)),
        ("2", (230.0, 65.0, 250.0, 85.0)),
    ]
    tbl = rapid_output_to_table(
        cell_bboxes,
        logic_points,
        (300, 150),
        (0.0, 0.0, 300.0, 150.0),
        tokens,
        ["fallback0", "f1", "f2", "f3", "f4", "3", "4"],
        source="unitable",
    )
    assert tbl.num_rows == 3 and tbl.num_cols == 3
    by_rc = {(c.row, c.col): c for c in tbl.cells}
    assert by_rc[(0, 1)].colspan == 2 and by_rc[(0, 1)].text == "数値"
    assert by_rc[(1, 0)].rowspan == 2 and by_rc[(1, 0)].text == "A"
    assert by_rc[(2, 1)].text == "3"


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
