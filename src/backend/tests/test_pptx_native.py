"""Unit & integration tests for native OOXML PPTX parsing (off-canvas, overlapping text, notes, expanded PDF)."""

from __future__ import annotations

import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.parser.pptx_native import (
    _RawItem,
    _detect_connector_diagram_clusters,
    _extract_math_text,
    _extract_paragraph_text,
    _extract_standalone_math_latex,
    _extract_table_payload,
    _unwrap_alternate_content,
)
from backend.parsing.run import parse

_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def test_ooxml_paragraph_and_table_strikethrough():
    p_xml = (
        f'<a:p xmlns:a="{_A_NS}">'
        '<a:r><a:rPr strike="sngStrike"/><a:t>Old Spec</a:t></a:r>'
        "<a:r><a:t> -> New Spec</a:t></a:r>"
        "</a:p>"
    )
    txt, _, _, _, _ = _extract_paragraph_text(ET.fromstring(p_xml), html_strike=False)
    assert txt == "~~Old Spec~~ -> New Spec", f"Unexpected text: {txt!r}"

    tbl_xml = (
        f'<a:tbl xmlns:a="{_A_NS}">'
        '<a:tr><a:tc gridSpan="2"><a:txBody><a:p><a:r><a:t>Header</a:t></a:r></a:p></a:txBody></a:tc><a:tc hMerge="1"/></a:tr>'
        '<a:tr><a:tc><a:txBody><a:p><a:r><a:rPr strike="sngStrike"/><a:t>100</a:t></a:r></a:p></a:txBody></a:tc>'
        "<a:tc><a:txBody><a:p><a:r><a:t>200</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"
        "</a:tbl>"
    )
    payload = _extract_table_payload(ET.fromstring(tbl_xml))
    assert payload["has_merged_cells"] is True
    assert 'colspan="2"' in payload["html"]
    assert "<del>100</del>" in payload["html"]
    assert "~~100~~" in payload["markdown"]


def test_pptx_stresstest_end_to_end_off_canvas_and_overlapping_text():
    sample = Path(__file__).resolve().parents[3] / "data" / "inputs" / "runs" / "pptx_stresstest.pptx"
    if not sample.exists():
        print(f"SKIP: {sample} not found")
        return

    with tempfile.TemporaryDirectory() as td:
        progress_logs: list[tuple[str, str, str]] = []
        res = parse(
            sample,
            outputs_root=td,
            do_enrich=False,
            on_progress=lambda st, act, msg: progress_logs.append((st, act, msg)),
        )
        assert any(
            st == "pre" and act == "inspect" and "routed to PPTX (native OOXML)" in msg
            for st, act, msg in progress_logs
        ), f"Expected native PPTX inspect routing log, got {progress_logs}"
        assert not any("routed to PDF" in msg for _, _, msg in progress_logs), "PPTX must not log 'routed to PDF'"
        assert any(
            st == "post" and act == "annotate" and "Strikethrough handled natively in PPTX OOXML" in msg
            for st, act, msg in progress_logs
        ), f"Expected native PPTX annotate log, got {progress_logs}"
        assert res.unified_json_path.exists()
        assert res.index_md_path.exists()
        assert res.preview_md_path.exists()
        preview_pdf = res.output_dir / f"{sample.stem}.pdf"
        assert preview_pdf.exists() and preview_pdf.stat().st_size > 0

        doc = json.loads(res.unified_json_path.read_text(encoding="utf-8"))
        assert doc["document"]["parser_backend"] == "xml_pptx"
        assert doc["document"]["num_pages"] == 6
        # Expanded canvas must be wider than original 960pt slide width
        assert doc["pages"][0]["width"] > 1200.0

        s1_blocks = [b for b in doc["blocks"] if b["provenance"]["page_no"] == 1]
        s1_texts = " ".join(
            (b.get("text") or "")
            + " "
            + ((b.get("payload") or {}).get("markdown") or "")
            + " "
            + ((b.get("payload") or {}).get("ocr_text") or "")
            for b in s1_blocks
        )
        assert "Service annex / 保守付録" in s1_texts, "Missing off-canvas title on slide 1"
        assert "再検 RETEST" in s1_texts, "Missing off-canvas table on slide 1"
        assert "P01-NOTES" in s1_texts, "Missing speaker notes on slide 1"
        assert any(
            b["type"] == "figure" and b["provenance"]["source_label"] == "pptx_diagram_off_canvas"
            for b in s1_blocks
        ), "Missing off-canvas diagram figure on slide 1"
        assert any(
            b["type"] == "figure" and b["provenance"]["source_label"] == "pptx_pic_off_canvas"
            for b in s1_blocks
        ), "Missing off-canvas picture figure on slide 1"

        # Slide 1 two-column reading order: R01 -> R02 -> R02a/R02b -> R03 -> R04 -> Batch B7
        s1_para_texts = [b.get("text") or "" for b in s1_blocks if b["type"] == "paragraph"]
        pos_r01 = next(i for i, t in enumerate(s1_para_texts) if "R01" in t)
        pos_r02 = next(i for i, t in enumerate(s1_para_texts) if "R02  Intake" in t or "R02 Intake" in t)
        pos_r02a = next(i for i, t in enumerate(s1_para_texts) if "R02a" in t)
        pos_r03 = next(i for i, t in enumerate(s1_para_texts) if "R03" in t)
        pos_r04 = next(i for i, t in enumerate(s1_para_texts) if "R04" in t)
        pos_hold = next(i for i, t in enumerate(s1_para_texts) if "Batch B7" in t)
        assert pos_r01 < pos_r02 < pos_r02a < pos_r03 < pos_r04 < pos_hold, (
            f"Slide 1 reading order wrong: R01={pos_r01}, R02={pos_r02}, R02a={pos_r02a}, "
            f"R03={pos_r03}, R04={pos_r04}, HOLD={pos_hold}"
        )

        s2_blocks = [b for b in doc["blocks"] if b["provenance"]["page_no"] == 2]
        s2_texts = [b.get("text") or "" for b in s2_blocks]
        # All 4 overlapping/rotated/coincident lines on Slide 2 must be preserved verbatim!
        for expected in (
            "Probe A 再検査",
            "品質確認 HOLD B7",
            "LOCK / ロック",
            "解除後 / CLEAR",
            "Sensor A 温度 NG",
            "扉 DOOR 監視",
            "FLOW A 再測定",
            "保留 B7 CHECK",
            "P02 LEFT / 左側注記",
            "P02 EDGE / 右端クリップ",
        ):
            assert any(expected in t for t in s2_texts), f"Missing Slide 2 text: {expected!r}"
        assert any("P02-NOTES" in t for t in s2_texts), "Missing speaker notes on slide 2"

        # Rotated text (Sensor A 温度 NG, +32 deg) must have rotated AABB height > 100pt (not flat 36pt)
        sensor_blk = next(b for b in s2_blocks if "Sensor A 温度 NG" in (b.get("text") or ""))
        sb = sensor_blk["provenance"]["bbox"]
        assert (sb[3] - sb[1]) > 100.0, f"Expected rotated AABB height > 100pt, got {sb[3] - sb[1]:.1f}"

        # The 4 overlapping lines must appear contiguously (not split by Sensor A 温度 NG)
        probe_idx = next(i for i, t in enumerate(s2_texts) if "Probe A 再検査" in t)
        cluster_4 = s2_texts[probe_idx : probe_idx + 4]
        assert any("品質確認 HOLD B7" in t for t in cluster_4), f"Overlapping cluster split: {cluster_4}"
        assert any("LOCK / ロック" in t for t in cluster_4), f"Overlapping cluster split: {cluster_4}"
        assert any("解除後 / CLEAR" in t for t in cluster_4), f"Overlapping cluster split: {cluster_4}"

        # Slide 4: oMath shape wrapped in mc:AlternateContent must be extracted (not dropped or duplicated),
        # and PASS / 合格 absorbed into diagram
        s4_blocks = [b for b in doc["blocks"] if b["provenance"]["page_no"] == 4]
        s4_para_texts = [b.get("text") or "" for b in s4_blocks if b["type"] == "paragraph"]
        formulas = [b for b in s4_blocks if b["type"] == "formula"]
        assert len(formulas) == 1
        assert formulas[0]["payload"]["latex"] == r"\Delta T=|T_{A}-T_{B}|"
        assert formulas[0]["text"] == "ΔT = |T_A − T_B|   •   μ = Σxᵢ / n   •   2σ ≤ 1.0 °C"
        assert not any("PASS / 合格" in t for t in s4_para_texts), f"Diagram edge label leaked on Slide 4: {s4_para_texts}"
        assert any("Release workflow" in t for t in s4_para_texts), "Section title on Slide 4 was wrongly absorbed"

        # Slide 6: section titles above diagram must remain intact
        s6_para_texts = [
            b.get("text") or ""
            for b in doc["blocks"]
            if b["provenance"]["page_no"] == 6 and b["type"] == "paragraph"
        ]
        assert any("FIELD BUS" in t for t in s6_para_texts), "FIELD BUS title on Slide 6 was wrongly absorbed"
        assert any("EVENT ROUTING" in t for t in s6_para_texts), "EVENT ROUTING title on Slide 6 was wrongly absorbed"

        # Running header ("COLD CHAIN / 冷蔵物流 / P01..P06") must be detected as header & excluded from markdown
        hdr_blocks = [b for b in doc["blocks"] if b["type"] == "header"]
        assert len(hdr_blocks) == 6, f"Expected 6 running header blocks, got {len(hdr_blocks)}"
        assert all(b["include_in_markdown"] is False for b in hdr_blocks)
        preview_md = res.preview_md_path.read_text(encoding="utf-8")
        assert "COLD CHAIN  /  冷蔵物流  /  P01" not in preview_md, "Running header should be excluded from preview.md"


def test_omath_extraction_and_alternate_content_unwrap():
    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    p_ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    mc_ns = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    a14_ns = "http://schemas.microsoft.com/office/drawing/2010/main"

    omath_xml = (
        f'<m:oMath xmlns:m="{m_ns}">'
        '<m:r><m:t>𝛥</m:t></m:r><m:r><m:t>𝑇</m:t></m:r><m:r><m:t>=</m:t></m:r>'
        '<m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr>'
        '<m:e>'
        '<m:sSub><m:e><m:r><m:t>𝑇</m:t></m:r></m:e><m:sub><m:r><m:t>𝐴</m:t></m:r></m:sub></m:sSub>'
        '<m:r><m:t>−</m:t></m:r>'
        '<m:sSub><m:e><m:r><m:t>𝑇</m:t></m:r></m:e><m:sub><m:r><m:t>𝐵</m:t></m:r></m:sub></m:sSub>'
        '</m:e></m:d></m:oMath>'
    )
    el = ET.fromstring(omath_xml)
    assert _extract_math_text(el, latex=True) == r"\Delta T=|T_{A}-T_{B}|"
    assert _extract_math_text(el, latex=False) == "ΔT=|T_A−T_B|"

    tx_xml = f'<p:txBody xmlns:p="{p_ns}" xmlns:a="{_A_NS}" xmlns:a14="{a14_ns}" xmlns:m="{m_ns}"><a:p><a14:m>{omath_xml}</a14:m></a:p></p:txBody>'
    assert _extract_standalone_math_latex(ET.fromstring(tx_xml)) == r"\Delta T=|T_{A}-T_{B}|"

    ac_xml = (
        f'<mc:AlternateContent xmlns:mc="{mc_ns}" xmlns:p="{p_ns}">'
        '<mc:Choice Requires="a14"><p:sp id="choice"/></mc:Choice>'
        '<mc:Fallback><p:sp id="fallback"/></mc:Fallback>'
        '</mc:AlternateContent>'
    )
    unwrapped = _unwrap_alternate_content(ET.fromstring(ac_xml))
    assert len(unwrapped) == 1 and unwrapped[0].attrib.get("id") == "choice"


def test_diagram_cluster_absorbs_edge_label_not_section_title():
    items = [
        _RawItem("shape", "1", (100, 100, 180, 140), (100, 100, 180, 140), False, 1, text="Node A"),
        _RawItem("shape", "2", (240, 100, 320, 140), (240, 100, 320, 140), False, 2, text="Node B"),
        _RawItem("shape", "3", (240, 180, 320, 220), (240, 180, 320, 220), False, 3, text="Node C"),
        _RawItem("connector", "10", (180, 118, 240, 122), (180, 118, 240, 122), False, 4, st_cxn_id="1", end_cxn_id="2"),
        _RawItem("connector", "11", (180, 130, 240, 195), (180, 130, 240, 195), False, 5, st_cxn_id="1", end_cxn_id="3"),
        # Edge label slightly above top connector (protrudes 10pt above uy0=100)
        _RawItem("shape", "20", (185, 90, 235, 112), (185, 90, 235, 112), False, 6, text="PASS / 合格"),
        # Detached section title well above diagram
        _RawItem("shape", "21", (95, 50, 330, 76), (95, 50, 330, 76), False, 7, text="Release workflow"),
    ]
    clusters, consumed = _detect_connector_diagram_clusters(items)
    assert len(clusters) == 1
    assert 5 in consumed, "Edge label near connector should be absorbed"
    assert 6 not in consumed, "Detached section title should NOT be absorbed"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")


