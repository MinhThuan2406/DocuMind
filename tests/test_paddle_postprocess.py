import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.adapters.pdf_postprocess import order_numbered_pairs, recover_margin_text
from src.adapters.vlm.base import Completion, recover_separator_text
from src.adapters.vlm.profile import MediaConfig
from src.adapters.vlm.refinements import _encode, table_text
from src.adapters.vlm_content import join_text, math_steps
from src.models import Element


def element(text, box, kind="text", page=1):
    return Element(id=text, type=kind, text=text, reading_order=0, bbox=box, page=page)


def test_math_steps_preserve_tokens_and_paragraph_boundaries():
    text = "求解\n" + r"\(x + y = 3\)" + "\n\n" + r"\(x-y=1\)"
    steps = math_steps(text)
    assert steps == text.replace("求解\n", "求解\n\n")
    assert join_text("Next", steps) == "Next " + steps
    assert join_text(steps, "done") == steps + " done"
    choices = "(A) \\(x\\)\n(B) \\(y\\)"
    assert math_steps(choices) == choices.replace("\n", "\n\n")


@pytest.mark.parametrize(
    "text",
    [
        "Line one\nLine two",
        "\\(x\\)\n\\(y",
        "\\(x\\)\n\\(\\begin{cases} a\\)\n\\(b\\end{cases}\\)",
        "\\(\\textcircled{b} x\\)\n\\(\\textcircled{c} y\\)",
        "\\(^{1}\\) Institute\n\\(^{2}\\) University",
        "\\(\\underline{\\text{LINK}}\\)\n\\(\\underline{\\text{more}}\\)",
        "\\(a\\) 12 34 56\n\\(b\\) 23 45 67",
        "(A) \\(x\\)\n(C) \\(y\\)",
        "Given \\(x\\)\n\\(x = 2\\)\nGiven \\(y\\)\n\\(y = 3\\)",
    ],
)
def test_ambiguous_math_stays_unchanged(text):
    assert math_steps(text) is None


def test_separator_needs_two_matching_complete_outputs():
    body = "task\n" + "*" * 70 + "\nresult: submitted\n"
    done = Completion(body, "stop")
    assert recover_separator_text("algorithm", done, done) == body.strip()
    for bad in (
        Completion(body, "length"),
        Completion(body + "extra", "stop"),
        Completion(body, None),
    ):
        assert recover_separator_text("algorithm", bad, done) is None
        assert recover_separator_text("algorithm", done, bad) is None
    assert recover_separator_text("text", done, done) is None
    loop = Completion(body + "repeatme" * 50, "stop")
    assert recover_separator_text("algorithm", loop, loop) is None


def test_leaders_preserve_numbers_and_require_agreement():
    def toc(size, last):
        return Completion(
            "\n".join(
                name + "." * size + str(num)
                for name, num in zip(
                    ["Alpha", "Bravo", "Charlie"], [1, 8, last], strict=True
                )
            ),
            "stop",
        )

    assert (
        recover_separator_text("content", toc(38, 12), toc(64, 12))
        == "Alpha ... 1\nBravo ... 8\nCharlie ... 12"
    )
    assert recover_separator_text("content", toc(38, 11), toc(64, 12)) is None


def test_border_search_requires_edges_and_matching_inner_separators():
    rows = [
        ["地区", "水系", "植被"],
        ["甲", "河", "松"],
        ["", "", "柏"],
        ["乙", "湖", "柳"],
        ["", "", "杨"],
    ]
    source = _encode(rows)
    img = Image.new("L", (601, 501), 255)
    draw = ImageDraw.Draw(img)
    for x in (4, 200, 400, 596):
        draw.line((x, 4, x, 496), 0, width=4)
    for y in (4, 95, 295):
        draw.line((4, y, 596, y), 0, width=4)
    draw.line((4, 192, 596, 192), 90, width=4)
    assert (
        table_text(source, "", lambda: np.asarray(img), detect_borders=True) == source
    )
    draw.line((4, 496, 596, 496), 145, width=4)
    assert table_text(source, "", lambda: np.asarray(img)) == source
    assert table_text(
        source, "", lambda: np.asarray(img), detect_borders=True
    ) == _encode([rows[0], ["甲", "河", "松柏"], ["乙", "湖", "柳杨"]])


def test_margin_recovery_preserves_running_furniture_and_duplicates():
    pages = {i: {"width_pt": 100, "height_pt": 100} for i in (1, 2)}
    box = [20, 4, 80, 8]
    headers = [element(f"Edition {i}", box, "page_header", i) for i in (1, 2)]
    title = element("Archive Collections Request Form", box, "page_header")
    title.metadata.update(source_line_count=2, is_running_furniture=True)
    duplicate = element("Unit 4", box, "page_header")
    question = element("Which sources were used?", [10, 80, 90, 82], "page_footer")
    footer = element("Where can I learn more?", [10, 91, 90, 94], "page_footer")
    recover_margin_text(
        [
            *headers,
            duplicate,
            element("Unit 4", [10, 20, 90, 30]),
            question,
            footer,
        ],
        pages,
    )
    assert all(e.type == "page_header" for e in [*headers, duplicate])
    numbered = element("Revision 2", box, "page_header", 2)
    recover_margin_text([title, numbered], pages)
    assert title.type == numbered.type == "section_header"
    assert "is_running_furniture" not in title.metadata
    assert question.type == "text" and footer.type == "page_footer"


@pytest.mark.parametrize(
    "title", ["Page 123", "Volume 5", "December 2025", "Copyright 2026"]
)
def test_generic_numbered_furniture_is_not_a_title(title):
    header = element(title, [5, 3, 45, 8], "page_header")
    recover_margin_text([header], {1: {"width_pt": 100, "height_pt": 100}})
    assert header.type == "page_header"


@pytest.mark.parametrize("kind", ["page_header", "section_header", "title", "table"])
def test_centered_header_needs_sparse_untitled_page(kind):
    title = element("Business insurance", [20, 3, 80, 8], "page_header")
    title.metadata["source_line_count"] = 2
    other = element("Exhibit 7", [86, 2, 96, 4], kind)
    recover_margin_text([title, other], {1: {"width_pt": 100, "height_pt": 100}})
    assert title.type == "page_header"


def test_two_column_order_requires_geometry_and_same_page():
    pairs = [
        element(f"{n:02} Topic", [x, y, x + 30, y + 6])
        for n, x, y in [(1, 10, 10), (3, 10, 30), (2, 60, 10), (4, 60, 30)]
    ]
    for change in (
        {"page": 2},
        {"bbox": [60, 42, 90, 48]},
        {"text": "05 Topic"},
        {"type": "caption"},
    ):
        run = [*pairs[:-1], pairs[-1].model_copy(update=change)]
        original = run.copy()
        order_numbered_pairs(run)
        assert run == original
    order_numbered_pairs(pairs)
    assert [e.text[:2] for e in pairs] == ["01", "02", "03", "04"]
    original = pairs.copy()
    order_numbered_pairs(pairs)
    assert pairs == original


def test_new_rules_are_opt_in_for_other_profiles():
    config = MediaConfig()
    assert not any(
        (
            config.preserve_math_steps,
            config.detect_table_borders,
            config.recover_separators,
            config.recover_margin_text,
            config.order_numbered_pairs,
        )
    )
