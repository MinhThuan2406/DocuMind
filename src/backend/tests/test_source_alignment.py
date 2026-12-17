from unittest import TestCase

from lxml import etree, html

from backend.parsing.post_processing.annotate.notes.pptx import _selected_text_target
from backend.parsing.post_processing.annotate.notes.schema import CommentItem, CommentReply, build_comment_block
from backend.parsing.post_processing.render.run import render_block
from backend.parsing.post_processing.structure.furniture import dedup_running_furniture, promote_unique_headers
from backend.parsing.post_processing.structure.heading import assign_heading_levels
from backend.parsing.post_processing.structure.office_text import _correct, _index, _restore_labels


def block(kind, text, page=1):
    return {"type": kind, "text": text, "provenance": {"page_no": page}, "payload": {}}


class SourceAlignmentTests(TestCase):
    def test_exact_or_ambiguous_text_stays_unchanged(self):
        groups = _index(["旧手動管理区", "新手動管理区"])
        self.assertEqual(_correct("汨手動管理区", groups), "汨手動管理区")
        self.assertEqual(_correct("旧手動管理区", groups), "旧手動管理区")
        self.assertEqual(_correct("月産総額100", _index(["月産総額101"])), "月産総額100")

    def test_recover_single_character_and_preserve_currency(self):
        self.assertEqual(_correct("旧管理区¥500", _index(["新管理区¥500"])), "新管理区¥500")
        self.assertEqual(_correct("文書種別¥拋点", _index(["文書種別 \\ 拠点"])), "文書種別\\拠点")

    def test_word_merge_needs_matching_adjacent_column(self):
        source = etree.fromstring("""
        <tbl xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <tr><tc><tcPr><vMerge w:val="restart"/></tcPr><t>Site</t></tc><tc><t>A</t></tc></tr>
          <tr><tc><tcPr><vMerge/></tcPr></tc><tc><t>B</t></tc></tr>
        </tbl>""")
        table = html.fromstring("<table><tr><td>Site</td><td>A</td></tr><tr><td>Site</td><td>C</td></tr></table>")
        self.assertFalse(_restore_labels(table, [source]))
        table[1][1].text = "B"
        self.assertTrue(_restore_labels(table, [source]))
        self.assertEqual(table[0][0].get("rowspan"), "2")
        self.assertEqual(len(table[1]), 1)

    def test_duplicate_header_is_hidden_only_on_same_page(self):
        items = [block("header", "Chapter A"), block("heading", "Chapter A"), block("header", "Chapter B", 2)]
        dedup_running_furniture(promote_unique_headers(items))
        self.assertFalse(items[0]["include_in_markdown"])
        self.assertEqual(items[2]["type"], "heading")

    def test_last_page_footer_stops_heading_inheritance(self):
        for footer, expected in [("Page 1 / 2", ["Chapter A"]), ("Page 2 / 2", [])]:
            items = [block("heading", "Chapter A"), block("footer", footer), block("paragraph", "Body", 2)]
            assign_heading_levels(items)
            self.assertEqual(items[-1]["heading_path"], expected)

    def test_header_selection_requires_unique_shape_text(self):
        item = CommentItem("1", "A", "", "Check", anchor_text="Title", host_text="Title",
                           page_no=1, norm_box=(0, 0, 1, 0.1))
        header = block("header", "Title")
        self.assertEqual(_selected_text_target([header], item), 0)
        self.assertIsNone(_selected_text_target([header, block("heading", "Title")], item))

    def test_image_reply_keeps_author_and_image(self):
        item = CommentItem("1", "A", "", "Review", replies=[CommentReply("Bob", "", "", ["imgs/a.png"])])
        result = build_comment_block(item, block_id="b_1", target_block_id=None, page_no=1, bbox=None, heading_path=[])
        self.assertEqual(result["payload"]["replies"][0]["image_paths"], ["imgs/a.png"])
        self.assertIn("Bob", render_block(result))
