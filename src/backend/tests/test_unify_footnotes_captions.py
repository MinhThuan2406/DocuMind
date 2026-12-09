"""Unit tests for 3-tier Footnote detection (EN + JA), Caption attachment, and Markdown rendering."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure `src/` is on sys.path so `backend.*` imports resolve regardless of working dir.
_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.parser.unify import (
    _attach_captions,
    _extract_footnote_marker,
    _is_markdown_emphasis,
    _make_block,
    _promote_footnotes,
)
from backend.parsing.post_processing.render.run import render_block


def _blk(
    order: int,
    btype: str,
    text: str = "",
    *,
    payload: dict[str, Any] | None = None,
    page_no: int | None = 1,
    bbox: list[float] | None = None,
    source_label: str = "text",
) -> dict[str, Any]:
    return _make_block(
        order,
        btype,
        ["Section 1"],
        text,
        payload if payload is not None else {},
        {
            "page_no": page_no,
            "page_end": None,
            "bbox": bbox,
            "source_backend": "pdf_paddle",
            "source_label": source_label,
            "source_id": str(order),
        },
    )


PAGES_1000 = [{"page_no": 1, "width": 800.0, "height": 1000.0, "unit": "px"}]


# ---------------------------------------------------------------------------
# Tier 2 — Unambiguous explicit markers (EN + JA)
# ---------------------------------------------------------------------------


def test_tier2_japanese_and_english_explicit_markers():
    cases = [
        ("※ 消費税は別途申し受けます。", "※"),
        ("※1 交通費は実費精算とする。", "※1"),
        ("（*1）宿泊費の上限は15,000円です。", "（*1）"),
        ("（＊2）全角アスタリスクの注釈。", "（＊2）"),
        ("(*3) Applies to full-time employees.", "(*3)"),
        ("[*4] Bracketed star reference.", "[*4]"),
        ("*1 Applicable from FY2026.", "*1"),
        ("＊2 適用対象外。", "＊2"),
        ("† Adjusted for seasonal effects.", "†"),
        ("†† Restated in 2025.", "††"),
        ("‡ Preliminary figure.", "‡"),
        ("§2 See legal annex.", "§2"),
        ("¹ See Appendix A for full breakdown.", "¹"),
        ("注: 金額は税込表示です。", "注:"),
        ("注：全角コロンの注釈。", "注："),
        ("注1: 2026年4月より適用。", "注1:"),
        ("注1）丸括弧閉じの注釈。", "注1）"),
        ("注）括弧のみの注釈。", "注）"),
        ("注記: 詳細は規程集を参照。", "注記:"),
        ("※注: 併用不可。", "※注:"),
    ]
    blocks = [_blk(i + 1, "paragraph", txt, bbox=[50, 200, 750, 230]) for i, (txt, _) in enumerate(cases)]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)

    for (txt, expected_marker), blk in zip(cases, out):
        assert blk["type"] == "footnote", f"Expected footnote for: {txt}"
        assert blk["payload"]["marker"] == expected_marker, f"Wrong marker for: {txt}"
        assert blk["payload"]["detection_source"] == "explicit"


# ---------------------------------------------------------------------------
# Negative guards — Anti-false-positive checks
# ---------------------------------------------------------------------------


def test_japanese_words_starting_with_chu_are_never_footnotes():
    non_footnotes = [
        "注意事項：本製品を高温多湿の場所に保管しないでください。",
        "注文書番号は右上に記載されています。",
        "注目すべき点として、売上が前年比20%増加しました。",
        "注射後の経過観察が必要です。",
    ]
    blocks = [_blk(i + 1, "paragraph", txt, bbox=[50, 850, 750, 880]) for i, txt in enumerate(non_footnotes)]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)

    for blk in out:
        assert blk["type"] == "paragraph", f"False positive footnote on: {blk['text']}"


def test_markdown_emphasis_and_bullet_lists_are_never_footnotes():
    assert _is_markdown_emphasis("*italic phrase* continues here")
    assert _is_markdown_emphasis("**Bold heading**")
    assert not _is_markdown_emphasis("*1 Footnote with *italic* inside")

    blocks = [
        _blk(1, "paragraph", "*Important emphasis* at bottom of page.", bbox=[50, 820, 750, 850]),
        _blk(2, "paragraph", "**Summary** of findings.", bbox=[50, 860, 750, 890]),
        # Bullet list cluster mislabeled as `text` by OCR (even near bottom of page)
        _blk(3, "paragraph", "* First bullet item", bbox=[50, 880, 750, 900]),
        _blk(4, "paragraph", "* Second bullet item", bbox=[50, 910, 750, 930]),
    ]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)
    for blk in out:
        assert blk["type"] == "paragraph", f"False positive footnote on: {blk['text']}"


def test_mid_body_english_note_and_unreferenced_numbered_list_stay_paragraphs():
    blocks = [
        _blk(1, "paragraph", "Note: Passwords must be rotated every 90 days.", bbox=[50, 300, 750, 330]),
        _blk(2, "paragraph", "Note that the system restarts automatically.", bbox=[50, 850, 750, 880]),
        _blk(3, "paragraph", "(1) First step in the procedure.", bbox=[50, 400, 750, 430]),
        _blk(4, "paragraph", "(2) Second step in the procedure.", bbox=[50, 440, 750, 470]),
    ]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)
    for blk in out:
        assert blk["type"] == "paragraph", f"False positive footnote on: {blk['text']}"


# ---------------------------------------------------------------------------
# Tier 3 — Contextual (Signal A), Layout (Signal B), Consecutive (Signal C)
# ---------------------------------------------------------------------------


def test_tier3_signal_a_contextual_inline_refs():
    blocks = [
        _blk(1, "paragraph", "出張費は対象に含めます（1）。また特別手当も支給します*。", bbox=[50, 200, 750, 240]),
        _blk(2, "paragraph", "（1）宿泊費は上限15,000円まで。", bbox=[50, 400, 750, 430]),
        _blk(3, "paragraph", "* 管理職は別途規程を適用。", bbox=[50, 440, 750, 470]),
        # Consecutive footnote (2) right after (1) + *
        _blk(4, "paragraph", "（2）日当は距離に応じて算出。", bbox=[50, 480, 750, 510]),
    ]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)

    assert out[0]["type"] == "paragraph"
    assert out[1]["type"] == "footnote"
    assert out[1]["payload"]["marker"] == "（1）"
    assert out[1]["payload"]["ref_block_id"] == "b_0001"
    assert out[1]["payload"]["detection_source"] == "contextual"

    assert out[2]["type"] == "footnote"
    assert out[2]["payload"]["marker"] == "*"
    assert out[2]["payload"]["ref_block_id"] == "b_0001"
    assert out[2]["payload"]["detection_source"] == "contextual"

    assert out[3]["type"] == "footnote"
    assert out[3]["payload"]["marker"] == "（2）"
    assert out[3]["payload"]["detection_source"] == "layout"


def test_tier3_signal_b_post_table_and_bottom_of_page():
    blocks = [
        _blk(1, "table", "", payload={"caption": "", "markdown": "| Item | Cost |\n|---|---|\n| A | 100 |"}, bbox=[50, 200, 750, 400]),
        _blk(2, "paragraph", "Source: FY2025 Annual Report.", bbox=[50, 420, 750, 445]),
        _blk(3, "paragraph", "a) Adjusted for inflation.", bbox=[50, 450, 750, 475]),
        # Mid-body paragraph breaks adjacency
        _blk(4, "paragraph", "Normal discussion paragraph.", bbox=[50, 520, 750, 560]),
        # Bottom-of-page English Note:
        _blk(5, "paragraph", "Note: All figures are unaudited.", bbox=[50, 820, 750, 850]),
    ]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)

    assert out[1]["type"] == "footnote"
    assert out[1]["payload"]["marker"] == "Source:"
    assert out[1]["payload"]["detection_source"] == "layout"

    assert out[2]["type"] == "footnote"
    assert out[2]["payload"]["marker"] == "a)"
    assert out[2]["payload"]["detection_source"] == "layout"

    assert out[3]["type"] == "paragraph"

    assert out[4]["type"] == "footnote"
    assert out[4]["payload"]["marker"] == "Note:"
    assert out[4]["payload"]["detection_source"] == "layout"


def test_tier3_section_reset_on_heading():
    blocks = [
        _blk(1, "paragraph", "See details in item (1).", bbox=[50, 150, 750, 180]),
        _blk(2, "heading", "Section 2", payload={"level": 2}, bbox=[50, 220, 750, 250]),
        # New section: (1) was NOT referenced in Section 2, so it must stay paragraph
        _blk(3, "paragraph", "(1) New section item.", bbox=[50, 280, 750, 310]),
    ]
    out = _promote_footnotes(blocks, pages_meta=PAGES_1000)
    assert out[2]["type"] == "paragraph"


# ---------------------------------------------------------------------------
# Caption attachment & Markdown rendering
# ---------------------------------------------------------------------------


def test_attach_captions_for_table_figure_and_orphan():
    blocks = [
        _blk(1, "caption", "Table 1: Quarterly Revenue", bbox=[50, 100, 750, 125], source_label="table_title"),
        _blk(2, "table", "", payload={"caption": "", "markdown": "| Q | Rev |"}, bbox=[50, 140, 750, 300], source_label="table"),
        _blk(3, "figure", "", payload={"caption": "", "image_path": "fig.png", "ocr_text": ""}, bbox=[50, 350, 750, 550], source_label="image"),
        _blk(4, "caption", "Figure 1: System Architecture", bbox=[50, 565, 750, 590], source_label="figure_title"),
        _blk(5, "caption", "Orphan caption far away", bbox=[50, 900, 750, 925], source_label="caption"),
    ]
    out = _attach_captions(blocks, pages_meta=PAGES_1000)

    assert len(out) == 3
    assert [b["id"] for b in out] == ["b_0001", "b_0002", "b_0003"]
    assert out[0]["type"] == "table"
    assert out[0]["payload"]["caption"] == "Table 1: Quarterly Revenue"
    assert out[1]["type"] == "figure"
    assert out[1]["payload"]["caption"] == "Figure 1: System Architecture"
    assert out[2]["type"] == "caption"
    assert out[2]["text"] == "Orphan caption far away"


def test_render_footnote_and_caption():
    fn = _blk(1, "footnote", "Note: All values in USD.", payload={"marker": "Note:", "detection_source": "layout"})
    assert render_block(fn, mode="preview") == "> **Note:** All values in USD."
    assert render_block(fn, mode="index") == "> *Footnote:* Note: All values in USD."

    cap = _blk(2, "caption", "Figure 2: Latency comparison")
    assert render_block(cap, mode="preview") == "*Figure 2: Latency comparison*"

    assert _extract_footnote_marker("※1 消費税別途") == "※1"
    assert _extract_footnote_marker("注意事項です。") == ""


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
