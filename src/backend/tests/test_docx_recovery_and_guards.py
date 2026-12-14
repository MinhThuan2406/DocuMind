"""Tests for DOCX overlapping textbox recovery, spurious footer reclassification, and Gemini call timeout/retry."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from google.genai import types

from backend.parsing.parser.docx_textbox_recovery import recover_docx_overlapping_textboxes
from backend.parsing.parser.unify import _reclassify_spurious_headers_footers
from backend.parsing.post_processing.annotate.strikethrough.xml import ooxml_has_strikethrough
from backend.parsing.post_processing.utils import _generate_with_retry_async

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DOCX_STRESS = _REPO_ROOT / "data" / "inputs" / "runs" / "docx_stresstest.docx"
_DOCX_STRESS_JSON = _REPO_ROOT / "data" / "outputs" / "runs" / "docx_stresstest" / "docx_stresstest.json"


def test_docx_overlapping_textbox_recovery_on_stresstest() -> None:
    if not _DOCX_STRESS.exists() or not _DOCX_STRESS_JSON.exists():
        print("SKIP: docx_stresstest fixture not present")
        return

    doc = json.loads(_DOCX_STRESS_JSON.read_text(encoding="utf-8"))
    already_recovered = any(
        (b.get("provenance") or {}).get("source_backend") == "xml_docx_recovery" for b in doc["blocks"]
    )
    changed = recover_docx_overlapping_textboxes(doc, _DOCX_STRESS)
    if already_recovered:
        assert changed == 0, f"Recovery should be idempotent on already-recovered JSON, got {changed}"
    else:
        assert changed >= 5, f"Expected >=5 recovered/repaired overlapping textboxes, got {changed}"

    by_page: dict[int, list[str]] = {}
    for blk in doc["blocks"]:
        pno = int((blk.get("provenance") or {}).get("page_no") or 1)
        by_page.setdefault(pno, []).append(blk.get("text") or "")

    p1_joined = "\n".join(by_page.get(1, []))
    assert "LOCK / ロック" in p1_joined, "Missing LOCK / ロック on page 1"
    assert "解除後 / CLEAR" in p1_joined, "Missing 解除後 / CLEAR on page 1"

    p5_joined = "\n".join(by_page.get(5, []))
    assert "LOCK / ロック" in p5_joined, "Missing LOCK / ロック on page 5"
    assert "解除後 / CLEAR" in p5_joined, "Missing 解除後 / CLEAR on page 5"
    assert "扉 DOOR 監視" in p5_joined, "Missing 扉 DOOR 監視 on page 5"
    assert "Sensor A 温度 NG" in p5_joined, "Missing Sensor A 温度 NG on page 5"
    assert "FLOW A 再測定" in p5_joined, "Missing FLOW A 再測定 on page 5"
    assert "保留 B7 CHECK" in p5_joined, "Missing 保留 B7 CHECK on page 5"
    assert "Se扇DOOR" not in p5_joined, "Garbled OCR text was not replaced on page 5"

    # Ensure no spurious insertions on clean pages 2, 3, 4, 6
    for pno in (2, 3, 4, 6):
        rec = [
            b for b in doc["blocks"]
            if (b.get("provenance") or {}).get("page_no") == pno
            and (b.get("provenance") or {}).get("source_backend") == "xml_docx_recovery"
        ]
        assert not rec, f"Unexpected recovery on page {pno}: {rec}"


def test_reclassify_spurious_headers_footers() -> None:
    pages = [{"page_no": p, "width": 1224, "height": 1584} for p in range(1, 7)]
    blocks = [
        # Genuine repeating header & footer + page numbers
        {"id": "b1", "type": "header", "text": "COLD CHAIN OPERATIONS", "include_in_markdown": False,
         "provenance": {"page_no": 1, "bbox": [100, 42, 450, 68], "source_label": "header"}},
        {"id": "b2", "type": "header", "text": "COLD CHAIN OPERATIONS", "include_in_markdown": False,
         "provenance": {"page_no": 2, "bbox": [100, 42, 450, 68], "source_label": "header"}},
        {"id": "b3", "type": "footer", "text": "SHIFT REGISTER", "include_in_markdown": False,
         "provenance": {"page_no": 1, "bbox": [110, 1512, 365, 1537], "source_label": "footer"}},
        {"id": "b4", "type": "footer", "text": "SHIFT REGISTER", "include_in_markdown": False,
         "provenance": {"page_no": 3, "bbox": [110, 1513, 365, 1537], "source_label": "footer"}},
        {"id": "b5", "type": "footer", "text": "3", "include_in_markdown": False,
         "provenance": {"page_no": 3, "bbox": [414, 1515, 432, 1536], "source_label": "number"}},
        # Spurious footers (non-repeating content blocks)
        {"id": "b6", "type": "footer", "text": "FAIL / 不合格", "include_in_markdown": False,
         "provenance": {"page_no": 3, "bbox": [795, 1111, 923, 1134], "source_label": "footer"}},
        {"id": "b7", "type": "footer", "text": "W04 EDGE / 右端", "include_in_markdown": False,
         "provenance": {"page_no": 5, "bbox": [999, 1405, 1223, 1436], "source_label": "footer"}},
    ]

    out = _reclassify_spurious_headers_footers(copy.deepcopy(blocks), pages_meta=pages)
    by_id = {b["id"]: b for b in out}

    assert by_id["b1"]["type"] == "header" and by_id["b1"]["include_in_markdown"] is False
    assert by_id["b3"]["type"] == "footer" and by_id["b3"]["include_in_markdown"] is False
    assert by_id["b5"]["type"] == "footer" and by_id["b5"]["include_in_markdown"] is False

    assert by_id["b6"]["type"] == "paragraph" and by_id["b6"]["include_in_markdown"] is True
    assert by_id["b7"]["type"] == "paragraph" and by_id["b7"]["include_in_markdown"] is True


def test_generate_with_retry_timeout_and_callback() -> None:
    prev_rpm = os.environ.get("GEMINI_RPM_LIMIT")
    os.environ["GEMINI_RPM_LIMIT"] = "0"
    try:
        calls = {"n": 0}
        retries_logged: list[tuple[int, int, str]] = []

        class _FakeModels:
            async def generate_content(self, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    await asyncio.sleep(2.0)  # will time out at 1.0s
                return SimpleNamespace(text="ok", usage_metadata=None)

        fake_cli = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))

        async def _run():
            return await _generate_with_retry_async(
                fake_cli,  # type: ignore[arg-type]
                model="gemini-3.1-flash-lite",
                contents=["hello"],
                config=types.GenerateContentConfig(),
                max_retries=1,
                timeout_sec=1.0,
                on_retry=lambda att, tot, exc, delay: retries_logged.append((att, tot, type(exc).__name__)),
            )

        resp = asyncio.run(_run())
        assert resp.text == "ok"
        assert calls["n"] == 2
        assert len(retries_logged) == 1
        assert retries_logged[0][0] == 1 and retries_logged[0][1] == 1
    finally:
        if prev_rpm is None:
            os.environ.pop("GEMINI_RPM_LIMIT", None)
        else:
            os.environ["GEMINI_RPM_LIMIT"] = prev_rpm


def test_ooxml_has_strikethrough_guard() -> None:
    if _DOCX_STRESS.exists():
        assert ooxml_has_strikethrough(_DOCX_STRESS) is False, "docx_stresstest.docx has no strike tags"

    with tempfile.TemporaryDirectory() as td:
        clean_docx = Path(td) / "clean.docx"
        with zipfile.ZipFile(clean_docx, "w") as zf:
            zf.writestr("word/document.xml", "<w:document><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>")
        assert ooxml_has_strikethrough(clean_docx) is False

        struck_docx = Path(td) / "struck.docx"
        with zipfile.ZipFile(struck_docx, "w") as zf:
            zf.writestr("word/document.xml", "<w:document><w:body><w:p><w:r><w:rPr><w:strike/></w:rPr><w:t>Old</w:t></w:r></w:p></w:body></w:document>")
        assert ooxml_has_strikethrough(struck_docx) is True


if __name__ == "__main__":
    test_docx_overlapping_textbox_recovery_on_stresstest()
    test_reclassify_spurious_headers_footers()
    test_generate_with_retry_timeout_and_callback()
    test_ooxml_has_strikethrough_guard()
    print("ALL 4 TESTS PASSED!")
