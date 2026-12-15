"""Unit tests for Step 1 enrichment infrastructure:
- Model capability (`temperature` guard for Gemini 3.5+) & pricing registry
- Cross-process SQLite WAL `_GlobalRateLimiter`
- SHA256 content-addressed cache & in-flight deduplication
- 1-pass figure enrichment (including `diagram_xml` Pass 2 & conditional Step 3 repair)
- Validation hardening (duplicate edges, misplaced layout directions) & Mermaid edge dedup
- PDF strikethrough vision integration with shared rate limiter & capability guard
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from backend.parsing.post_processing.annotate.strikethrough.pdf.vision import (
    StrikeBlockResult,
    annotate_block_with_gemini_async,
)
from backend.parsing.post_processing.enrich.cache import (
    cache_get,
    cache_put,
    make_image_cache_key,
    make_text_cache_key,
)
from backend.parsing.post_processing.enrich.run import enrich_async, enrich_image_async
from backend.parsing.post_processing.enrich.schema import (
    DiagramData,
    DiagramEdge,
    DiagramNode,
    ImageEnrichment,
    TableEnrichment,
)
from backend.parsing.post_processing.enrich.utils import json_to_mermaid
from backend.parsing.post_processing.enrich.validate import validate_json
from backend.parsing.post_processing.utils import (
    _GlobalRateLimiter,
    _UsageTracker,
    build_generate_config,
    get_model_pricing,
    model_supports_temperature,
)


class _FakeUsage:
    def __init__(self, inp: int = 1000, out: int = 500, thk: int = 200) -> None:
        self.prompt_token_count = inp
        self.candidates_token_count = out
        self.thoughts_token_count = thk


class _FakeResponse:
    def __init__(self, text: str, usage: _FakeUsage | None = None) -> None:
        self.text = text
        self.usage_metadata = usage or _FakeUsage()


class _FakeGeminiClient:
    """Minimal async fake for `google.genai.Client` recording calls and returning scripted responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content),
            aclose=self._aclose,
        )

    async def _generate_content(self, *, model: str, contents: list[Any], config: Any) -> _FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("FakeGeminiClient ran out of scripted responses")
        return _FakeResponse(self._responses.pop(0))

    async def _aclose(self) -> None:
        return None


def test_model_capability_and_pricing_registry():
    assert model_supports_temperature("gemini-3.1-flash-lite") is True
    assert model_supports_temperature("gemini-3-flash-preview") is True
    assert model_supports_temperature("models/gemini-3.5-flash-lite") is False
    assert model_supports_temperature("gemini-3.6-flash") is False
    assert model_supports_temperature("gemini-3.8-flash") is False

    cfg_31 = build_generate_config("gemini-3.1-flash-lite", temperature=0.0, thinking="low")
    assert cfg_31.temperature == 0.0

    cfg_35 = build_generate_config("gemini-3.5-flash-lite", temperature=0.0, thinking="low")
    assert cfg_35.temperature is None

    assert get_model_pricing("gemini-3.1-flash-lite") == (0.25, 1.50)
    assert get_model_pricing("models/gemini-3.5-flash-lite") == (0.30, 2.50)

    tracker = _UsageTracker()
    tracker.add(_FakeResponse("{}", _FakeUsage(inp=1_000_000, out=500_000, thk=500_000)), "gemini-3.1-flash-lite")
    d = tracker.to_dict()
    assert d["cost_usd"] == 1.75, f"Expected $1.75, got {d['cost_usd']}"


def test_cross_process_sqlite_rate_limiter():
    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "rl.db"
        rl_worker1 = _GlobalRateLimiter(db_path=db_file)
        rl_worker2 = _GlobalRateLimiter(db_path=db_file)
        assert rl_worker1._use_sqlite and rl_worker2._use_sqlite

        # RPM=2 across two separate limiter instances (simulating --workers 2)
        assert rl_worker1._try_acquire_slot(rpm=2) == 0.0
        assert rl_worker2._try_acquire_slot(rpm=2) == 0.0
        wait = rl_worker1._try_acquire_slot(rpm=2)
        assert wait > 0.0, "3rd call across shared SQLite limiter should wait"

        # Cooldown set by worker 2 must block worker 1 immediately
        rl_worker2.notify_cooldown(5.0)
        wait_cd = rl_worker1._try_acquire_slot(rpm=0)
        assert wait_cd > 1.0, f"Expected cooldown wait > 1s, got {wait_cd}"


def test_validate_json_and_mermaid_edge_dedup():
    dup_diag = ImageEnrichment(
        image_type="diagram_json",
        description="Simple flow",
        diagram_json=DiagramData(
            diagram_type="LR",
            layout_direction="LR",
            nodes=[DiagramNode(id="N1", label="Start"), DiagramNode(id="N2", label="End")],
            edges=[
                DiagramEdge(source="N1", target="N2", label="LR"),
                DiagramEdge(source="N1", target="N2", label="LR"),
            ],
        ),
    )
    issues = validate_json(dup_diag)
    assert any("diagram_type" in x for x in issues)
    assert any("layout direction token" in x for x in issues)
    assert any("Duplicate edge" in x for x in issues)

    # Mermaid rendering must deduplicate identical edges
    mmd = json_to_mermaid(dup_diag.diagram_json)
    assert mmd is not None
    assert mmd.count("N1 -->") == 1


def test_cache_read_write_and_bypass():
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td)
        old_en = os.environ.get("ENRICH_CACHE_ENABLED")
        try:
            os.environ["ENRICH_CACHE_ENABLED"] = "1"
            k = make_text_cache_key(kind="table", model="gemini-3.1-flash-lite", body_text="| A |\n|---|\n| 1 |")
            assert cache_get(k, cache_dir=cache_dir) is None
            cache_put(k, {"description": "Cached table"}, cache_dir=cache_dir)
            assert cache_get(k, cache_dir=cache_dir) == {"description": "Cached table"}

            os.environ["ENRICH_CACHE_ENABLED"] = "0"
            assert cache_get(k, cache_dir=cache_dir) is None

            # Image cache key: identical pixels -> same key, 1-pixel diff -> different key
            im1 = Image.new("RGB", (256, 256), (10, 20, 30))
            im2 = Image.new("RGBA", (256, 256), (10, 20, 30, 255))
            im3 = Image.new("RGB", (256, 256), (10, 20, 30))
            im3.putpixel((0, 0), (11, 20, 30))
            k1 = make_image_cache_key(model="gemini-3.1-flash-lite", pil_img=im1)
            k2 = make_image_cache_key(model="gemini-3.1-flash-lite", pil_img=im2)
            k3 = make_image_cache_key(model="gemini-3.1-flash-lite", pil_img=im3)
            assert k1 == k2, "RGB and equivalent RGBA image should share cache key"
            assert k1 != k3, "1-pixel difference must produce a different cache key"
        finally:
            if old_en is None:
                os.environ.pop("ENRICH_CACHE_ENABLED", None)
            else:
                os.environ["ENRICH_CACHE_ENABLED"] = old_en


def test_1pass_diagram_json_repair_and_diagram_xml():
    old_rpm = os.environ.get("GEMINI_RPM_LIMIT")
    os.environ["GEMINI_RPM_LIMIT"] = "0"
    try:
        _run_1pass_tests()
    finally:
        if old_rpm is None:
            os.environ.pop("GEMINI_RPM_LIMIT", None)
        else:
            os.environ["GEMINI_RPM_LIMIT"] = old_rpm


def _run_1pass_tests():
    img = Image.new("RGB", (64, 64), (255, 255, 255))

    # 1) Clean 1-pass diagram_json -> exactly 1 API call
    good_diagram = ImageEnrichment(
        image_type="diagram_json",
        description="A -> B flow",
        diagram_json=DiagramData(
            diagram_type="flowchart",
            layout_direction="LR",
            nodes=[DiagramNode(id="N1", label="A"), DiagramNode(id="N2", label="B")],
            edges=[DiagramEdge(source="N1", target="N2", label="go")],
        ),
    ).model_dump_json()

    cli1 = _FakeGeminiClient([good_diagram])
    res1 = asyncio.run(
        enrich_image_async(
            img,
            model="gemini-3.1-flash-lite",
            figure_mode="1pass",
            client=cli1,  # type: ignore[arg-type]
            use_cache=False,
        )
    )
    assert len(cli1.calls) == 1, f"Expected 1 call in clean 1-pass, got {len(cli1.calls)}"
    assert res1["image_type"] == "diagram_json"
    assert res1["diagram_mermaid"] and "N1" in res1["diagram_mermaid"]

    # 2) Duplicate edge in 1-pass -> triggers Step 3 repair (2 calls total)
    bad_diagram = ImageEnrichment(
        image_type="diagram_json",
        description="A -> B flow",
        diagram_json=DiagramData(
            diagram_type="flowchart",
            layout_direction="LR",
            nodes=[DiagramNode(id="N1", label="A"), DiagramNode(id="N2", label="B")],
            edges=[
                DiagramEdge(source="N1", target="N2", label="go"),
                DiagramEdge(source="N1", target="N2", label="go"),
            ],
        ),
    ).model_dump_json()
    cli2 = _FakeGeminiClient([bad_diagram, good_diagram])
    res2 = asyncio.run(
        enrich_image_async(
            img,
            model="gemini-3.1-flash-lite",
            figure_mode="1pass",
            client=cli2,  # type: ignore[arg-type]
            use_cache=False,
        )
    )
    assert len(cli2.calls) == 2, f"Expected 2 calls with repair, got {len(cli2.calls)}"
    assert len(res2["diagram_json"]["edges"]) == 1

    # 3) diagram_xml in 1-pass -> Pass 1 classify + Pass 2 XML (2 calls total)
    xml_classify = ImageEnrichment(
        image_type="diagram_xml",
        description="Dense ML architecture with 30 nodes",
    ).model_dump_json()
    valid_xml = (
        '<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
        '<mxCell id="2" value="Encoder" vertex="1" parent="1"><mxGeometry x="10" y="10" width="80" height="40" as="geometry"/></mxCell>'
        '<mxCell id="3" value="Decoder" vertex="1" parent="1"><mxGeometry x="120" y="10" width="80" height="40" as="geometry"/></mxCell>'
        '<mxCell id="4" value="" edge="1" source="2" target="3" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>'
        "</root></mxGraphModel>"
    )
    cli3 = _FakeGeminiClient([xml_classify, valid_xml])
    res3 = asyncio.run(
        enrich_image_async(
            img,
            model="gemini-3.5-flash-lite",
            figure_mode="1pass",
            client=cli3,  # type: ignore[arg-type]
            use_cache=False,
        )
    )
    assert len(cli3.calls) == 2
    assert cli3.calls[0]["config"].temperature is None
    assert cli3.calls[1]["config"].temperature is None
    assert res3["image_type"] == "diagram_xml"
    assert res3["diagram_json"] and len(res3["diagram_json"]["nodes"]) == 2


def test_enrich_async_dedup_and_disk_cache():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        img_path = td_path / "fig1.png"
        Image.new("RGB", (32, 32), (240, 240, 240)).save(img_path)

        doc = {
            "schema_version": "1.0.0",
            "document": {"doc_id": "test"},
            "pages": [],
            "blocks": [
                {
                    "id": "b_0001",
                    "type": "table",
                    "heading_path": ["Sec 1"],
                    "payload": {"markdown": "| A | B |\n|---|---|\n| 1 | 2 |"},
                    "enrichment": None,
                },
                # Identical duplicate table -> should be deduplicated in-flight!
                {
                    "id": "b_0002",
                    "type": "table",
                    "heading_path": ["Sec 1"],
                    "payload": {"markdown": "| A | B |\n|---|---|\n| 1 | 2 |"},
                    "enrichment": None,
                },
                {
                    "id": "b_0003",
                    "type": "figure",
                    "heading_path": ["Sec 1"],
                    "payload": {"image_path": "fig1.png", "caption": "Logo"},
                    "enrichment": None,
                },
            ],
        }
        doc_path = td_path / "doc.json"
        doc_path.write_text(json.dumps(doc), encoding="utf-8")

        old_dir = os.environ.get("ENRICH_CACHE_DIR")
        old_en = os.environ.get("ENRICH_CACHE_ENABLED")
        old_rpm = os.environ.get("GEMINI_RPM_LIMIT")
        import backend.parsing.post_processing.enrich.run as enrich_mod

        orig_factory = enrich_mod._create_gemini_client
        try:
            os.environ["ENRICH_CACHE_DIR"] = str(td_path / "cache")
            os.environ["ENRICH_CACHE_ENABLED"] = "1"
            os.environ["GEMINI_RPM_LIMIT"] = "0"

            tbl_resp = TableEnrichment(description="Summary of A/B").model_dump_json()
            fig_resp = ImageEnrichment(image_type="picture", description="Simple logo").model_dump_json()
            fake_cli = _FakeGeminiClient([tbl_resp, fig_resp])
            enrich_mod._create_gemini_client = lambda api_key=None: fake_cli  # type: ignore[assignment]

            usage1: dict[str, Any] = {}
            asyncio.run(enrich_async(doc_path, model="gemini-3.1-flash-lite", usage_out=usage1))
            assert usage1["calls"] == 2, f"Expected 2 API calls (1 table deduped + 1 fig), got {usage1['calls']}"
            assert usage1["cache_hits"] == 1

            # Second run on same doc -> 0 API calls, 3 disk cache hits
            fake_cli2 = _FakeGeminiClient([])
            enrich_mod._create_gemini_client = lambda api_key=None: fake_cli2  # type: ignore[assignment]
            usage2: dict[str, Any] = {}
            asyncio.run(enrich_async(doc_path, model="gemini-3.1-flash-lite", usage_out=usage2))
            assert usage2["calls"] == 0, f"Expected 0 API calls on cached re-run, got {usage2['calls']}"
            assert usage2["cache_hits"] == 3
        finally:
            enrich_mod._create_gemini_client = orig_factory
            for k, v in (("ENRICH_CACHE_DIR", old_dir), ("ENRICH_CACHE_ENABLED", old_en), ("GEMINI_RPM_LIMIT", old_rpm)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_strikethrough_vision_respects_no_temperature_model():
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    blk = {"type": "paragraph", "text": "Old value 100"}
    resp_json = StrikeBlockResult(has_strikethrough=True, annotated_text="~~Old value 100~~").model_dump_json()
    fake_cli = _FakeGeminiClient([resp_json])

    old_rpm = os.environ.get("GEMINI_RPM_LIMIT")
    try:
        os.environ["GEMINI_RPM_LIMIT"] = "0"
        updated = asyncio.run(
            annotate_block_with_gemini_async(
                fake_cli,  # type: ignore[arg-type]
                pil_img=img,
                block=blk,
                model="gemini-3.5-flash-lite",
                use_cache=False,
            )
        )
        assert updated is True
        assert blk["text"] == "~~Old value 100~~"
        assert fake_cli.calls[0]["config"].temperature is None
    finally:
        if old_rpm is None:
            os.environ.pop("GEMINI_RPM_LIMIT", None)
        else:
            os.environ["GEMINI_RPM_LIMIT"] = old_rpm


def test_strikethrough_propagates_to_table_caption_only_when_fully_struck():
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    old_rpm = os.environ.get("GEMINI_RPM_LIMIT")
    try:
        os.environ["GEMINI_RPM_LIMIT"] = "0"
        original_html = (
            "<table><tr><th>Site</th><th>Node</th></tr>"
            "<tr><td>Fab-1</td><td>2nm</td></tr></table>"
        )

        # Case 1: Entire table crossed out -> caption wrapped in ~~...~~
        full_tbl_html = (
            "<table><tr><th><del>Site</del></th><th><del>Node</del></th></tr>"
            "<tr><td><del>Fab-1</del></td><td><del>2nm</del></td></tr></table>"
        )
        blk_full = {
            "type": "table",
            "payload": {"caption": "Foundry Monthly Wafer Starts", "html": original_html},
        }
        cli_full = _FakeGeminiClient(
            [StrikeBlockResult(has_strikethrough=True, annotated_table_html=full_tbl_html).model_dump_json()]
        )
        assert asyncio.run(
            annotate_block_with_gemini_async(
                cli_full, pil_img=img, block=blk_full, model="gemini-3.1-flash-lite", use_cache=False  # type: ignore[arg-type]
            )
        )
        assert blk_full["payload"]["caption"] == "~~Foundry Monthly Wafer Starts~~"

        # Case 2: Only 1 cell struck -> caption must remain untouched
        partial_tbl_html = (
            "<table><tr><th>Site</th><th>Node</th></tr>"
            "<tr><td><del>Fab-1</del></td><td>2nm</td></tr></table>"
        )
        blk_part = {
            "type": "table",
            "payload": {"caption": "Active Fab Table", "html": original_html},
        }
        cli_part = _FakeGeminiClient(
            [StrikeBlockResult(has_strikethrough=True, annotated_table_html=partial_tbl_html).model_dump_json()]
        )
        assert asyncio.run(
            annotate_block_with_gemini_async(
                cli_part, pil_img=img, block=blk_part, model="gemini-3.1-flash-lite", use_cache=False  # type: ignore[arg-type]
            )
        )
        assert blk_part["payload"]["caption"] == "Active Fab Table"
    finally:
        if old_rpm is None:
            os.environ.pop("GEMINI_RPM_LIMIT", None)
        else:
            os.environ["GEMINI_RPM_LIMIT"] = old_rpm


def test_strikethrough_vision_caches_positive_and_negative_results():
    with tempfile.TemporaryDirectory() as td:
        old_dir = os.environ.get("ENRICH_CACHE_DIR")
        old_en = os.environ.get("ENRICH_CACHE_ENABLED")
        old_rpm = os.environ.get("GEMINI_RPM_LIMIT")
        try:
            os.environ["ENRICH_CACHE_DIR"] = td
            os.environ["ENRICH_CACHE_ENABLED"] = "1"
            os.environ["GEMINI_RPM_LIMIT"] = "0"

            img_neg = Image.new("RGB", (64, 32), (255, 255, 255))
            blk_neg = {"type": "paragraph", "text": "Clean text"}
            cli_neg = _FakeGeminiClient([StrikeBlockResult(has_strikethrough=False).model_dump_json()])
            stats = {"hits": 0}
            assert (
                asyncio.run(
                    annotate_block_with_gemini_async(
                        cli_neg,  # type: ignore[arg-type]
                        pil_img=img_neg,
                        block=blk_neg,
                        model="gemini-3.1-flash-lite",
                        cache_stats=stats,
                    )
                )
                is False
            )
            assert len(cli_neg.calls) == 1
            assert stats["hits"] == 0

            # 2nd run on identical negative block -> 0 API calls, 1 cache hit
            cli_empty = _FakeGeminiClient([])
            assert (
                asyncio.run(
                    annotate_block_with_gemini_async(
                        cli_empty,  # type: ignore[arg-type]
                        pil_img=img_neg,
                        block=blk_neg,
                        model="gemini-3.1-flash-lite",
                        cache_stats=stats,
                    )
                )
                is False
            )
            assert len(cli_empty.calls) == 0
            assert stats["hits"] == 1
        finally:
            for k, v in (("ENRICH_CACHE_DIR", old_dir), ("ENRICH_CACHE_ENABLED", old_en), ("GEMINI_RPM_LIMIT", old_rpm)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_has_strike_cv_formula_and_vertical_text_guards():
    from PIL import ImageDraw
    from backend.parsing.post_processing.annotate.strikethrough.pdf.vision import has_strike_cv

    # 1) Plain black horizontal bar inside a formula (like \frac) must NOT trigger CV
    formula_img = Image.new("RGB", (200, 80), (255, 255, 255))
    draw = ImageDraw.Draw(formula_img)
    draw.rectangle([40, 15, 160, 30], fill=(0, 0, 0))  # numerator
    draw.line([35, 40, 165, 40], fill=(0, 0, 0), width=2)  # fraction bar
    draw.rectangle([40, 50, 160, 65], fill=(0, 0, 0))  # denominator
    assert has_strike_cv(formula_img, btype="formula") is False

    # 2) Vertical text with red vertical strike line MUST trigger CV
    vert_img = Image.new("RGB", (50, 300), (255, 255, 255))
    draw_v = ImageDraw.Draw(vert_img)
    draw_v.line([25, 30, 25, 240], fill=(220, 20, 20), width=3)
    assert has_strike_cv(vert_img, btype="paragraph") is True

    # 3) Horizontal text with black continuous strike line through middle MUST trigger CV
    horiz_img = Image.new("RGB", (300, 40), (255, 255, 255))
    draw_h = ImageDraw.Draw(horiz_img)
    for x in range(20, 220, 14):
        draw_h.rectangle([x, 8, x + 8, 16], fill=(0, 0, 0))
        draw_h.rectangle([x, 24, x + 8, 32], fill=(0, 0, 0))
    draw_h.line([20, 20, 220, 20], fill=(0, 0, 0), width=2)
    assert has_strike_cv(horiz_img, btype="paragraph") is True


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
