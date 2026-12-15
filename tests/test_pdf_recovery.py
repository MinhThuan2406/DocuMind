import pytest

from src.adapters.pdf import _make_element
from src.adapters.pdf_postprocess import tag_furniture
from src.adapters.vlm.base import VlmBlock
from src.adapters.vlm_content import parse_latex, recover_latex
from src.models import SourceRef


def make(label, text, *, box=(200, 45, 800, 110), page=1, warnings=()):
    block = VlmBlock(label, box, text, warnings=warnings)
    ref = SourceRef(file="test.pdf", page=page, bbox=list(box))
    return _make_element(block, ref, [], {})


def test_extra_brace_before_row_break():
    raw = r"\[\begin{array}{l}\frac{x}{2}}\\+3\end{array}\]"
    assert parse_latex(raw) is None
    e, flags = make("formula", raw)
    assert e.type == "formula"
    assert e.metadata["latex"] == r"\begin{array}{l}\frac{x}{2}\\+3\end{array}"
    assert e.metadata["vlm_raw_text"] == raw
    assert flags == {"formula_recovered", "low_confidence"}


def test_truncated_nested_formula_only_keeps_complete_rows():
    raw = r"\[\begin{array}{l}\left\{x\right\}\\a_{\substack{i\\j}}\\b_{\substack{a\\b"
    e, flags = make("formula", raw, warnings=("vlm_repetition_truncated",))
    assert (
        e.metadata["latex"]
        == r"\begin{array}{l}\left\{x\right\}\\a_{\substack{i\\j}}\end{array}"
    )
    assert "vlm_repetition_truncated" in flags
    assert "formula_recovered" in flags
    assert e.metadata["vlm_raw_text"] == raw


@pytest.mark.parametrize(
    "raw",
    [
        r"\begin{array}{l}a\\\begin{matrix}x\\y",
        r"\begin{array}{l}a\\x_{1}",
    ],
)
def test_truncated_array_closes_at_outer_row(raw):
    assert recover_latex(raw, truncated=True) == r"\begin{array}{l}a\end{array}"
    assert recover_latex(raw, truncated=False) is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        r"\frac{x}{2}}",
        r"\begin{array}{l}a}}\\b\end{array}",
        r"\begin{array}{l}a}\\b}\end{array}",
        r"\begin{array}{l}a_{x\\b",
        r"\begin{array}{cc}a&b\\c_{",
        r"\begin{array}{l}a\end{matrix}\\x_{",
        r"\begin{array}{l}\substack{i\\j}x_{",
        r"\begin{array}{l}x}_{2}\\y\end{array}",
    ],
)
def test_no_unsafe_repair(raw):
    assert recover_latex(raw, truncated=True) is None
    e, flags = make("formula", raw)
    assert e.type == "figure" and "formula_parse_empty" in flags


def test_complete_formula_unchanged():
    raw = r"\[\begin{array}{l}a_{x}\\b_{y}\end{array}\]"
    e, flags = make("formula", raw)
    assert e.metadata["latex"] == raw[2:-2]
    assert not flags and "vlm_raw_text" not in e.metadata


def classify(*elements):
    pages = {e.page: {"height_pt": 1000, "width_pt": 1000} for e in elements}
    tag_furniture(list(elements), pages)


def test_promote_only_prominent_or_numbered_heading():
    title, _ = make("page_header", "矩阵运算与线性代数")
    example, _ = make("page_header", "EXAMPLE 9", box=(55, 66, 250, 111))
    classify(title, example)
    for item in [title, example]:
        assert item.type == "section_header"
        assert item.metadata["heading_level"] == 1
        assert item.metadata["layout_label"] == "page_header"
        assert not item.metadata.get("is_running_furniture")


@pytest.mark.parametrize(
    "text",
    [
        "www.example.org",
        "Page 1\nAnnual report",
        "12345",
        "Name | Product",
        "A sentence.",
        "A" * 81,
    ],
)
def test_furniture_preserved(text):
    e, _ = make("page_header", text)
    classify(e)
    assert e.type == "page_header" and e.metadata["is_running_furniture"]


def test_page_numbers_repeated_titles_and_duplicate_body():
    items = [make("page_header", f"Monthly Report {i}", page=i)[0] for i in (1, 2)]
    items.extend(
        [
            make("page_footer", "123")[0],
            make("page_header", "Document Title")[0],
            make("page_header", "Small header", box=(300, 50, 700, 72))[0],
            make("page_header", "Left label", box=(10, 50, 300, 100))[0],
        ]
    )
    body, _ = make("text", "Document title — Section 1", box=(10, 200, 800, 260))
    classify(*items, body)
    assert all(e.metadata.get("is_running_furniture") for e in items)
    assert body.type == "text"
