from unittest import TestCase
from unittest.mock import Mock

from backend.parsing.post_processing.structure.japanese_scan import _heading, _paragraph, _table


class JapaneseScanTests(TestCase):
    def test_heading_needs_matching_prose(self):
        self.assertEqual(_heading("对象顾客", "対象顧客の満足度"), "対象顧客")
        self.assertEqual(_heading("标准FW", "標準化する"), "標準FW")
        self.assertEqual(_heading("标准FW", "未確認"), "标准FW")
        self.assertEqual(_heading("标准FW", "标准と標準"), "标准FW")

    def test_table_needs_both_prose_and_ocr(self):
        markup = '<table><tr><td rowspan="2">奥天トラベル</td><td>0.82</td></tr></table>'
        read = Mock(return_value="提携先\n楽天トラベル\n082")
        for prose in ["未確認", "楽天トラベルと晴天トラベル", "奥天トラベルと楽天トラベル"]:
            self.assertEqual(_table(markup, prose, read), (markup, set()))
        read.assert_not_called()
        self.assertEqual(_table(markup, "楽天ドラベル", lambda: ""), (markup, set()))
        fixed, names = _table(markup, "楽天ドラベル", read)
        self.assertEqual(fixed, markup.replace("奥天", "楽天"))
        self.assertEqual(names, {"楽天トラベル"})

    def test_paragraph_needs_verified_table_and_local_spelling(self):
        text = "提携先は楽天ドラベル、ABC。"
        names = {"楽天トラベル"}
        self.assertEqual(_paragraph(text, names, lambda: ""), text)
        self.assertEqual(_paragraph(text, names, lambda: "楽天ドラベル、天トラベル"), text)
        self.assertEqual(_paragraph(text, set(), self.fail), text)
        self.assertEqual(_paragraph(text, names, lambda: "薬天トラベル"), "提携先は楽天トラベル、ABC。")

    def test_unrelated_names_and_nested_markup_stay_intact(self):
        markup = "<table><tr><td>東京ホテル</td><td><del>大阪ホテル</del></td></tr></table>"
        self.assertEqual(_table(markup, "京都ホテル", self.fail), (markup, set()))
