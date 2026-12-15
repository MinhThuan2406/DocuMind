from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.adapters.vlm.base import VlmBlock
from src.adapters.vlm.profile import MediaConfig
from src.adapters.vlm.refinements import _encode, refine_page, table_text
from src.adapters.vlm_content import _otsl_to_html


def grid(missing=None):
    image = Image.new("L", (301, 301), 255)
    draw = ImageDraw.Draw(image)
    for x in (3, 100, 200, 297):
        draw.line((x, 3, x, 297), 0, width=3)
        draw.line((3, x, 297, x), 0, width=3)
    if missing:
        draw.line(missing, 255, width=5)
    return np.asarray(image)


@pytest.mark.parametrize(
    ("gap", "span"), [((100, 6, 100, 97), "colspan"), ((104, 100, 196, 100), "rowspan")]
)
def test_missing_rule_requires_empty_target(gap, span):
    rows = [["名称", "类型", "其他"], ["甲", "乙", "丙"], ["丁", "戊", "己"]]
    crop = grid(gap)
    assert table_text(_encode(rows), "", lambda: crop) == _encode(rows)
    rows[0 if span == "colspan" else 1][1] = ""
    original = _encode(rows)
    assert table_text(original, "", grid) == original
    result = table_text(original, "", lambda: crop)
    assert f'{span}="2"' in _otsl_to_html(result)
    assert table_text(result, "", lambda: crop) == result


def test_wrapped_rows_need_matching_rules():
    rows = [
        ["区域", "类别", "作物"],
        ["北", "甲", "麦"],
        ["方", "", "豆"],
        ["南", "乙", "稻"],
        ["方", "", "茶"],
    ]
    source = _encode(rows)
    assert table_text(source, "", lambda: np.full((300, 300), 255, np.uint8)) == source
    img = Image.new("L", (601, 501), 255)
    draw = ImageDraw.Draw(img)
    for y in (4, 95, 295, 496):
        draw.line((4, y, 596, y), 0, width=4)
    for x in (4, 200, 400, 596):
        draw.line((x, 4, x, 496), 0, width=4)
    assert table_text(source, "", lambda: np.asarray(img)) == _encode(
        [rows[0], ["北方", "甲", "麦豆"], ["南方", "乙", "稻茶"]]
    )


def test_auxiliary_requires_matching_content_and_unbalanced_pair():
    original = _encode([["名称", "植物（北）"], ["类型", "方）"], ["其他", "甲"]])
    aux = "名称 植物(北\n类型 方)\n其他 甲"
    assert table_text(original, aux) == _encode(
        [["名称类型", "植物（北方）"], ["其他", "甲"]]
    )
    for wrong in (
        "",
        aux.replace("北", "南"),
        aux.replace("北", "北)"),
        aux + "\n更多",
    ):
        assert table_text(original, wrong) == original


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<fcel>甲<nl>" * 3,
        "<fcel>甲<ucel><nl>" * 3,
        "<fcel>甲<ecel><nl>" * 2 + "<fcel>乙<nl>",
        "<table></table>",
    ],
)
def test_unsupported_tables_remain_unchanged(text):
    assert table_text(text, "", lambda: pytest.fail("unexpected crop")) == text


def apply(blocks, inline=(), **options):
    return refine_page(
        blocks,
        set(inline),
        Image.new("L", (100, 100)),
        (100, 100),
        {},
        MediaConfig(**options),
    )


def test_inline_requires_same_line_and_layout():
    text = VlmBlock("text", (10, 10, 40, 20), "Let")
    formula = VlmBlock("formula", (42, 10, 60, 20), r"\[x^2\]")
    pair = [text, formula]
    assert apply(pair, inline_math=True) == pair
    assert apply(pair, [formula.bbox], inline_math=True)[1] == replace(
        formula, label="text", text=r"\(x^2\)"
    )
    for item in (
        replace(formula, angle=90),
        replace(formula, warnings=("timeout",)),
        replace(formula, text=r"\[x\tag{1}\]"),
        replace(formula, bbox=(42, 35, 60, 55)),
    ):
        assert apply([text, item], [item.bbox], inline_math=True)[1] == item


def test_order_preserves_anchors_and_contact_notes():
    blocks = [
        VlmBlock("text", (x, y, x + 35, y + 10), "Some paragraph. " * 4)
        for y in (10, 30, 50)
        for x in (5, 55)
    ]
    assert apply(blocks) == blocks
    ordered = blocks[::2] + blocks[1::2]
    assert apply(blocks, refine_order=True) == ordered
    assert apply(ordered, refine_order=True) == ordered
    for label in ("title", "caption", "table", "formula"):
        anchored = [*blocks[:3], replace(blocks[0], label=label), *blocks[3:]]
        assert apply(anchored, refine_order=True) == anchored
    notes = [
        *ordered[:2],
        *ordered[3:],
        replace(ordered[2], text="Correspondence:\n" + ordered[2].text),
    ]
    assert apply(notes, refine_order=True) == notes
