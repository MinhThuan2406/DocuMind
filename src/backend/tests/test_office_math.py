from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from backend.parsing.post_processing.render.run import render_block
from backend.parsing.post_processing.structure.linear_math import linear_latex
from backend.parsing.post_processing.structure.office_math import restore_office_math


class OfficeMathTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def restore(self, path, blocks, strike=True):
        doc = {"blocks": blocks, "pages": [{"page_no": 1, "width": 100, "height": 100}]}
        restore_office_math(doc, path, self.root / "preview.pdf", strike=strike)

    def test_unicode_exponents_and_grouped_radicals(self):
        self.assertEqual(linear_latex("∫₀^∞ e^(−x²) dx = √π / 2"), r"\int_{0}^{\infty} e^{-x^{2}} dx = \sqrt{\pi} / 2")
        latex = linear_latex("σ=√(Σᵢ₌₁ᴺ(xᵢ−μ)²)")
        self.assertEqual(latex.replace(" ", ""), r"\sigma=\sqrt{\sum_{i=1}^{N}(x_{i}-\mu)^{2}}")
        self.assertEqual(linear_latex("M_old=log₁₀(x)"), r"M_{old}=\log_{10}(x)")
        for value in ["e^(", "x^", "√(a))", "a+b\nc", r"\unknown"]:
            self.assertIsNone(linear_latex(value))

    def test_truncated_word_fraction_retains_source_strike_and_respects_toggle(self):
        source = self.root / "test.docx"
        xml = """
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                    xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
          <w:body><w:p>
            <w:r><w:rPr><w:strike/></w:rPr><w:t>Original:</w:t></w:r>
            <m:oMath>
              <m:r><w:rPr><w:strike/></w:rPr><m:t>Q=</m:t></m:r>
              <m:f>
                <m:num><m:r><w:rPr><w:strike/></w:rPr><m:t>a</m:t></m:r></m:num>
                <m:den><m:r><w:rPr><w:strike/></w:rPr><m:t>b</m:t></m:r></m:den>
              </m:f>
            </m:oMath>
          </w:p></w:body>
        </w:document>
        """
        with ZipFile(source, "w") as z:
            z.writestr("word/document.xml", xml)
        block = {"type": "paragraph", "text": "Original: Q=a"}
        self.restore(source, [block, block.copy()])
        self.assertEqual(block["text"], "Original: Q=a")
        plain = block.copy()
        self.restore(source, [plain], strike=False)
        self.assertEqual(plain["text"], r"Original: $Q=\frac{a}{b}$")
        self.restore(source, [block])
        self.assertEqual(block["text"], "~~" + plain["text"] + "~~")

    def test_slide_image_preserved_and_ambiguous_region_ignored(self):
        source = self.root / "test.pptx"
        with ZipFile(source, "w") as z:
            z.writestr("slide.xml", """
              <slide xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
                <sp><nvSpPr><cNvPr id="2"/></nvSpPr>
                <m:oMath><m:r><m:t>Q_0 = x²</m:t></m:r></m:oMath></sp>
              </slide>""")
        block = {
            "id": "b_1", "type": "figure", "text": "", "payload": {"image_path": "eq.png"},
            "provenance": {"page_no": 1, "bbox": [15, 15, 70, 30]},
        }
        slide = "backend.parsing.post_processing.annotate.notes.pptx"
        shapes = {"2": ((0.1, 0.1, 0.9, 0.4), "Model:", "")}
        with (
            patch(slide + "._visible_slides_and_size", return_value=([(1, "slide.xml")], (100, 100))),
            patch(slide + "._extract_slide_shapes", return_value=shapes),
        ):
            self.restore(source, [block, block.copy()])
            self.assertNotIn("latex", block["payload"])
            self.restore(source, [block])
        self.assertIn("eq.png", render_block(block, "preview"))
        self.assertNotIn("eq.png", render_block(block, "index"))
        for mode in ("index", "preview"):
            self.assertIn("Model: $Q_{0} = x^{2}$", render_block(block, mode))

    def test_excel_equations_match_only_one_drawing_on_source_sheet(self):
        source = self.root / "test.xlsx"
        rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        pkg_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        with ZipFile(source, "w") as z:
            z.writestr("xl/workbook.xml", f'<book xmlns:r="{rel_ns}"><sheets><sheet name="Data" r:id="s"/></sheets></book>')
            for part, rid, kind, target in (
                ("xl/_rels/workbook.xml.rels", "s", "worksheet", "worksheets/sheet.xml"),
                ("xl/worksheets/_rels/sheet.xml.rels", "d", "drawing", "../drawings/math.xml"),
            ):
                z.writestr(part, f'<Relationships xmlns="{pkg_ns}"><Relationship Id="{rid}" Type="{rel_ns}/{kind}" '
                                f'Target="{target}"/></Relationships>')
            z.writestr("xl/drawings/math.xml", "<drawing><txBody><p><r><t>A=√(x²+y²)</t></r></p></txBody></drawing>")
        original = "A=v(x^{2}+y^{2})"
        block = {"type": "formula", "payload": {"latex": original}, "heading_path": ["Data"]}
        other = {"type": "formula", "payload": {"latex": original}, "heading_path": ["Other"]}
        self.restore(source, [block, block.copy()])
        self.assertEqual(block["payload"]["latex"], original)
        self.restore(source, [block, other])
        self.assertEqual(block["payload"]["latex"], r"A=\sqrt{x^{2}+y^{2}}")
        self.assertEqual(other["payload"]["latex"], original)
