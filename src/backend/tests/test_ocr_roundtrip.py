import asyncio
import json
from pathlib import Path

from PIL import Image

from backend.parsing.post_processing.annotate.strikethrough.pdf import vision
from backend.parsing.post_processing.pdf_text_verify import _accept_readback
from backend.parsing.pre_processing.inspect import inspect_xlsx_sheet_red_flags


def test_strikethrough_cannot_replace_or_duplicate_a_table_row(monkeypatch):
    source = '<table><tr><td>JOB-202600</td><td>0.45</td></tr><tr><td>JOB-202603</td></tr></table>'
    duplicate = '<table><tr><td><del>JOB-202603</del></td><td>0.45</td></tr><tr><td>JOB-202603</td></tr></table>'
    block = {'type': 'table', 'payload': {'html': source}}
    monkeypatch.setattr(vision, 'cache_get', lambda key: {
        'has_strikethrough': True, 'annotated_table_html': duplicate,
    })

    changed = asyncio.run(vision.annotate_block_with_gemini_async(None, pil_img=Image.new('RGB', (8, 8)), block=block))

    assert not changed
    assert block['payload']['html'] == source


def test_xlsx_note_vml_does_not_require_ocr(tmp_path):
    from openpyxl import Workbook
    from openpyxl.comments import Comment

    workbook = Workbook()
    workbook.active['C3'].comment = Comment('Note survives', 'Reviewer')
    original = tmp_path / 'notes.xlsx'
    workbook.save(original)
    assert inspect_xlsx_sheet_red_flags(original) == {}


def test_numbered_scan_heading_disagreement_preserves_original():
    assert _accept_readback('6. 检验', '6. 結語', 'heading', confirmation='6. 結論') is None
    assert _accept_readback('6. 检验', '6. 結論', 'heading', confirmation='6. 結論') == '6. 結論'


def test_ocr_raw_artifact_is_separate_from_unified_json(tmp_path, monkeypatch):
    from backend.parsing.parser import pdf_paddle

    original = tmp_path / 'input.pdf'
    original.touch()
    monkeypatch.setattr(pdf_paddle, '_chunk_large_pdf', lambda source: [(0, b'pdf')])
    monkeypatch.setattr(pdf_paddle, '_send_pdf_chunk', lambda *args, **kwargs: [{'res': {'width': 20}}])
    result = pdf_paddle.parse_with_paddle(original, remote_url='http://unused.test')

    assert result.json_path == tmp_path / 'input.paddle.json'
    assert json.loads(result.json_path.read_text(encoding='utf-8')) == [{'res': {'width': 20, 'page_index': 0}}]
    assert not (tmp_path / 'input.json').exists()


def test_xlsx_grid_keeps_exact_values_and_source_order(tmp_path):
    from openpyxl import Workbook
    from openpyxl.styles import Font

    from backend.parsing.run import parse

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(['Job', 'Cost', 'Change'])
    sheet.append(['JOB-202600', 0.45, '-22%'])
    sheet.append(['JOB-202603', '=SUM(B2:B2)', 'Pending Approved'])
    sheet['A3'].font = Font(strike=True)
    original = tmp_path / 'grid.xlsx'
    workbook.save(original)
    result = parse(original, outputs_root=tmp_path / 'outputs', do_enrich=False)

    blocks = json.loads(Path(result.unified_json_path).read_text(encoding='utf-8'))['blocks']
    table = next(b for b in blocks if b['type'] == 'table')
    assert table['payload']['cells']['C2'] == '-22%'
    assert table['payload']['cells']['B3'] == '=SUM(B2:B2)'
    assert '<del>JOB-202603</del>' in table['payload']['html']
    assert table['payload']['html'].index('JOB-202600') < table['payload']['html'].index('JOB-202603')


def test_pdf_native_annotations_round_trip_text_and_ink(tmp_path):
    import pymupdf
    from backend.parsing.parser.pdf_source import attach_pdf_annotations

    source = tmp_path / 'annotations.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.add_text_annot((20, 20), 'Original review note.')
        ink = page.add_ink_annot([[(20, 80), (35, 100), (50, 80)]])
        ink.set_info(content='Original pen stroke.')
        ink.update()
        ink_bbox = list(ink.rect)
        pdf.save(source)
    unified = {'pages': [{'page_no': 1, 'width': 595, 'height': 842}], 'blocks': [
        {'type': 'figure', 'heading_path': [], 'provenance': {'page_no': 1, 'bbox': ink_bbox}},
    ]}
    assert attach_pdf_annotations(unified, source) == 2
    assert [(b['payload']['subtype'], b['text']) for b in unified['blocks']] == [
        ('Text', 'Original review note.'), ('Ink', 'Original pen stroke.'),
    ]
    assert len(unified['blocks'][1]['payload']['ink_strokes'][0]) == 3


def test_xlsx_mixed_drawing_keeps_embedded_raster(tmp_path):
    from backend.parsing.parser.xlsx_native import native_raster_figures

    source = Path(__file__).resolve().parents[3] / 'data/inputs/demo/xlsx_complex.xlsx'
    figures, replace_ocr = native_raster_figures(source, tmp_path, {'II. Table (JA)': 2})['II. Table (JA)']

    assert not replace_ocr
    assert len(figures) == 1
    assert figures[0]['payload']['anchor_cell']
    assert (tmp_path / figures[0]['payload']['image_path']).exists()


def test_xlsx_chart_uses_source_series_values_and_reading_order():
    from backend.parsing.parser.xlsx_native import native_xlsx_charts

    source = Path(__file__).resolve().parents[3] / 'data/inputs/demo/xlsx_complex.xlsx'
    blocks = native_xlsx_charts(source, {})['IV. Chart (Simple)']
    charts = [b['enrichment']['charts'][0] for b in blocks]

    assert [chart['title'] for chart in charts] == [
        'Quarterly Documents Parsed (EN)', 'Input Format Distribution (%)', '月次OCR解析精度の推移 (%)',
    ]
    assert charts[1]['series'][0]['name'] == 'Share %'
    assert charts[1]['series'][0]['values'] == ['48', '27', '16', '9']


def test_raster_diagram_can_reach_enrichment_when_ocr_returns_only_text(tmp_path):
    from backend.parsing.parser.pdf_source import attach_raster_figures

    png = tmp_path / 'sketch.png'
    Image.new('RGB', (20, 10), 'white').save(png)
    unified = {'pages': [{'page_no': 1, 'width': 20, 'height': 10}], 'blocks': [
        {'id': 'b_0001', 'order': 1, 'type': 'paragraph', 'text': 'An OCR label', 'heading_path': [],
         'provenance': {'page_no': 1}},
    ]}
    attach_raster_figures(unified, png, tmp_path / 'out')
    assert [b['type'] for b in unified['blocks']] == ['paragraph', 'figure']
    assert (tmp_path / 'out' / unified['blocks'][1]['payload']['image_path']).is_file()
