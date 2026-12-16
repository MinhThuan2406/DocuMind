import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pymupdf

from backend.parsing.parser.unify.docling import from_docling
from backend.parsing.post_processing.annotate.notes.docx import link_docx_comments
from backend.parsing.post_processing.annotate.notes.pptx import (
    link_pptx_notes_and_comments,
)
from backend.parsing.post_processing.annotate.notes.schema import CommentItem
from backend.parsing.post_processing.preview import align_word_preview
from backend.parsing.post_processing.structure.heading import assign_heading_levels
from backend.parsing.run import _align_xlsx_preview_pages


def text_item(i, text, top=5, bottom=14):
    return {
        "self_ref": f"#/texts/{i}",
        "label": "text",
        "text": text,
        "formatting": {"bold": True},
        "prov": [{"page_no": 1, "bbox": {"l": 4, "t": top, "r": 96, "b": bottom}}],
    }


def slide():
    return from_docling(
        {
            "pages": {"1": {"page_no": 1, "size": {"width": 100, "height": 100}}},
            "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(3)]},
            "texts": [
                text_item(0, "Section", 1, 8),
                text_item(1, "Topic", 9, 15),
                text_item(2, "Body", 20, 80),
            ],
        },
        source_format="pptx",
    )


class OfficeTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sample.json"
        self.pdf = self.path.with_suffix(".pdf")
        with pymupdf.open() as pdf:
            for title in ("First paragraph", "Second paragraph"):
                page = pdf.new_page()
                page.insert_text((30, 40), "Chapter")
                page.insert_text((30, 70), title)
            pdf.save(self.pdf)

    def test_comments_preserve_literal_author_text(self):
        raw = {
            "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/groups/0"}]},
            "groups": [
                {
                    "self_ref": "#/groups/0",
                    "label": "comment_section",
                    "children": [{"$ref": "#/texts/1"}],
                }
            ],
            "texts": [text_item(0, "[author: body]"), text_item(1, "[author: note]")],
        }
        for fmt in ("docx", "xlsx"):
            self.assertEqual(len(from_docling(raw, source_format=fmt)["blocks"]), 2)
            blocks = from_docling(raw, source_format=fmt, separate_notes=True)["blocks"]
            self.assertEqual([b["text"] for b in blocks], ["**[author: body]**"])

    def test_speaker_notes_do_not_duplicate_body_text(self):
        note = text_item(1, "Cue", 0, 0)
        note["content_layer"] = "notes"
        raw = {
            "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}]},
            "texts": [text_item(0, "Message"), note],
        }
        native = from_docling(raw, source_format="pptx")
        self.assertEqual(len(native["blocks"]), 2)
        self.assertIsNone(native["blocks"][1]["provenance"]["bbox"])
        doc = from_docling(raw, source_format="pptx", separate_notes=True)
        self.assertEqual([b["text"] for b in doc["blocks"]], ["**Message**"])

    def test_slide_titles_exclude_bold_body(self):
        blocks = assign_heading_levels(slide()["blocks"])
        self.assertEqual(
            [b["type"] for b in blocks], ["heading", "heading", "paragraph"]
        )
        self.assertEqual(blocks[-1]["heading_path"], ["Section", "Topic"])

    @patch(
        "backend.parsing.post_processing.annotate.notes.pptx.extract_pptx_notes_and_comments"
    )
    def test_slide_geometry_and_slide_wide_comments(self, extract):
        extract.return_value = (
            [
                CommentItem(
                    "1", "", "", "Object", page_no=1, norm_box=(0.1, 0.3, 0.5, 0.5)
                ),
                CommentItem(
                    "2", "", "", "Slide", page_no=1, source_label="pptx_slide_comment"
                ),
            ],
            [],
        )
        links, _ = link_pptx_notes_and_comments(slide(), "sample.pptx")
        self.assertEqual(links[0][1:], (2, 1, [10, 30, 50, 50]))
        self.assertIsNone(links[1][1])

    @patch("backend.parsing.post_processing.annotate.notes.docx.extract_docx_comments")
    def test_word_marker_keeps_target_and_uses_com_position(self, extract):
        extract.return_value = [CommentItem("9", "Reviewer", "", "Check this")]
        self.pdf.with_suffix(".word_comments.json").write_text(
            json.dumps(
                [
                    {
                        "page_no": 2,
                        "x_pt": 50,
                        "y_pt": 63,
                        "text": "Check this",
                        "author": "Reviewer",
                    }
                ]
            )
        )
        doc = {"blocks": [{"text": "⟦CM:9⟧Title", "heading_path": ["⟦CM:9⟧Title"]}]}
        links = link_docx_comments(doc, "sample.docx", pdf_path=self.pdf)
        self.assertEqual(links[0][1:], (0, 2, [50, 63, 70, 75]))
        self.assertEqual(doc["blocks"][0]["heading_path"], ["Title"])

    def test_word_repeated_titles_and_ambiguous_body(self):
        blocks = [
            {"id": str(i), "text": text, "type": kind, "provenance": {}, "payload": {}}
            for i, (kind, text) in enumerate(
                [
                    ("heading", "Chapter"),
                    ("paragraph", "First paragraph"),
                    ("heading", "Chapter"),
                    ("paragraph", "paragraph"),
                    ("paragraph", "Absent"),
                ]
            )
        ]
        self.path.write_text(json.dumps({"document": {}, "blocks": blocks}))
        align_word_preview(self.path, self.pdf)
        result = json.loads(self.path.read_text())
        self.assertEqual(result["document"]["num_pages"], 2)
        self.assertEqual(
            [b["provenance"].get("page_no") for b in result["blocks"]],
            [1, 1, 2, None, None],
        )

    def test_excel_sheet_spans_two_pages(self):
        self.path.write_text(
            json.dumps(
                {
                    "document": {"parser_backend": "xml_docling", "num_pages": 1},
                    "blocks": [
                        {
                            "id": "t1",
                            "type": "table",
                            "heading_path": ["Finance"],
                            "provenance": {"bbox": [0, 0, 4, 50]},
                        },
                        {
                            "type": "comment",
                            "heading_path": ["Finance"],
                            "payload": {
                                "target_block_id": "t1",
                                "anchor_text": "A50: Second paragraph",
                            },
                            "provenance": {"bbox": [0, 0, 4, 50]},
                        },
                    ],
                }
            )
        )
        _align_xlsx_preview_pages(self.path, self.pdf, [("Finance", 1, 2)])
        doc = json.loads(self.path.read_text())
        self.assertEqual(doc["document"]["num_pages"], 2)
        prov = doc["blocks"][0]["provenance"]
        self.assertEqual(prov["sheet_bbox"], [0, 0, 4, 50])
        self.assertEqual((prov["page_no"], prov["page_end"]), (1, 2))
        self.assertEqual(prov["extra_bboxes"][0]["page_no"], 2)
        note = doc["blocks"][1]["provenance"]
        self.assertEqual(note["page_no"], 2)
        self.assertEqual(note["bbox_source"], "table")
        self.assertEqual(note["bbox"], prov["extra_bboxes"][0]["bbox"])
