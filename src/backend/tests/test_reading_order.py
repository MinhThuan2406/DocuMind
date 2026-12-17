from unittest import TestCase

from backend.parsing.parser.unify.paddle import _fix_multicolumn_zigzag, _restore_section_titles
from backend.parsing.run import _order_sheet_comments


def paragraph(left, top):
    return {"block_label": "text", "block_bbox": [left, top, left + 440, top + 100]}


class ReadingOrderTests(TestCase):
    def test_narrow_columns_keep_paragraph_order(self):
        left = [paragraph(50, y) for y in (100, 200, 300)]
        right = [paragraph(505, y) for y in (100, 200, 300)]
        title = {"block_label": "doc_title", "block_bbox": [90, 10, 920, 60]}
        items = [title, *left[:2], *right[:2], left[2], right[2]]
        self.assertEqual(_fix_multicolumn_zigzag(items, 1000, 1000), [title, *left, *right])

    def test_small_panels_in_right_column_do_not_split_left_column(self):
        left = [paragraph(50, y) for y in (100, 200, 300)]
        right = [paragraph(505, y) for y in (100, 300)]
        panels = [
            {"block_label": "text", "block_bbox": [x, 200, x + 180, 280]}
            for x in (505, 740)
        ]
        footer = {"block_label": "footer", "block_bbox": [50, 420, 250, 440]}
        items = [*left[:2], right[0], *panels, left[2], right[1], footer]
        expected = [*left, right[0], *panels, right[1], footer]
        self.assertEqual(_fix_multicolumn_zigzag(items, 1000, 1000), expected)

    def test_alternating_rows_are_not_columns(self):
        items = [paragraph(x, y) for y in (100, 200, 300) for x in (50, 505)]
        self.assertEqual(_fix_multicolumn_zigzag(items, 1000, 1000), items)

    def test_promote_only_intermediate_numbered_section(self):
        for text, expected in (("IV. Results", "paragraph_title"), ("IV.1 Chart", "figure_title"),
                               ("VI. Results", "figure_title"), ("Figure 4", "figure_title")):
            items = [
                {"block_label": "paragraph_title", "block_content": "III. Methods"},
                {"block_label": "figure_title", "block_content": text},
                {"block_label": "paragraph_title", "block_content": "V. Discussion"},
            ]
            _restore_section_titles(items)
            self.assertEqual(items[1]["block_label"], expected)

    def test_sort_is_stable_and_local_to_each_table(self):
        blocks = [
            {"type": "comment", "id": i, "payload": {"target_block_id": key}, "provenance": {"page_no": page}}
            for i, (key, page) in enumerate([("a", 2), ("a", 1), ("a", 1), ("b", 1)])
        ]
        _order_sheet_comments(blocks)
        self.assertEqual([b["id"] for b in blocks], [1, 2, 0, 3])
