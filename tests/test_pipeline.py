from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import active_children, get_context

import pytest
from PIL import Image

from pdf._test_pdf import TestPdfBuilder as PdfBuilder
from src import cli
from src.adapters.pdf import PdfAdapter
from src.adapters.vlm import LayoutBlock, VlmConfig, VlmTimeoutError, create_vlm_runner
from src.gpu_pipeline import GpuEndpoint, GpuPipeline, gpu_devices, monitor_gpus
from src.markdown import ir_to_markdown
from src.models import validate_ir_contract
from src.pipeline import DocumentPipeline


def make_pdf(path, pages=1):
    builder = PdfBuilder()
    for n in range(pages):
        page = builder.new_page(200 + n * 10, 200)
        page.insert_text((10, 30), f"{path.stem} page {n + 1}", fontsize=14)
        page.insert_text((30, 85), "A B 7 8", fontsize=12)
        page.insert_text((50, 155), "x+y=z", fontsize=12)
    return builder.save(path)


def runner_with(handler, config=None, **options):
    httpx = pytest.importorskip("httpx")

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"][1]["text"]
        text = handler(prompt)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]},
        )

    def detect(image):
        return [
            LayoutBlock("text", (0.04, 0.04, 0.9, 0.2)),
            LayoutBlock("table", (0.1, 0.26, 0.9, 0.58)),
            LayoutBlock("display_formula", (0.2, 0.7, 0.9, 0.87)),
        ]

    return create_vlm_runner(
        config or VlmConfig("http://test.local/v1", **options),
        client=httpx.Client(transport=httpx.MockTransport(respond)),
        detector=detect,
    )


def answer(prompt):
    return {
        "Table Recognition:": "<fcel>Quantity<fcel>Description<nl><fcel>Seven<fcel>Eight<nl>",
        "Formula Recognition:": "x+y=z",
    }.get(prompt, "Test page")


def assets(folder):
    return {p.name: p.read_bytes() for p in folder.glob("*.png")}


def test_pipeline_preserves_ir_markdown_and_assets(tmp_path):
    sources = [make_pdf(tmp_path / f"file{i}.pdf", 3) for i in range(3)]
    with runner_with(
        answer, layout_batch_size=2, crop_batch_size=3, max_pending_crops=2
    ) as runner:
        reference = {
            p: PdfAdapter(
                runner, asset_dir=tmp_path / "ref" / p.stem, extract_diagrams=False
            ).parse(p)
            for p in sources
        }
        pipeline = DocumentPipeline(
            runner,
            workers=2,
            render_workers=2,
            max_inflight_pages=5,
            extract_diagrams=False,
        )
        results = list(
            pipeline.parse_many(sources, assets=lambda p: tmp_path / "batch" / p.stem)
        )
    assert len(results) == 3
    for result in results:
        assert result.error is None
        ir = validate_ir_contract(result.ir)
        assert ir.model_dump_json() == reference[result.source].model_dump_json()
        assert ir_to_markdown(ir) == ir_to_markdown(reference[result.source])
        files = assets(tmp_path / "batch" / result.source.stem)
        assert files and files == assets(tmp_path / "ref" / result.source.stem)
        assert [t.id for t in ir.tables] == ["tbl_0001", "tbl_0002", "tbl_0003"]
    assert pipeline.metrics["layout_pages"] == 9


def test_shared_batches_and_crop_budget(tmp_path, monkeypatch):
    sources = [make_pdf(tmp_path / f"{n}.pdf") for n in range(4)]
    calls = 0
    peak = 0
    lock = threading.Lock()
    ready = threading.Event()

    def respond(prompt):
        nonlocal calls, peak
        with lock:
            calls += 1
            peak = max(peak, calls)
            if calls == 2:
                ready.set()
        assert ready.wait(5)
        with lock:
            calls -= 1
        return answer(prompt)

    with runner_with(
        respond, layout_batch_size=4, crop_batch_size=6, max_pending_crops=2
    ) as runner:
        batches = []
        detect = runner._detect

        def capture(images):
            batches.append(len(images))
            return detect(images)

        monkeypatch.setattr(runner, "_detect", capture)
        pipe = DocumentPipeline(
            runner,
            workers=4,
            max_inflight_pages=4,
            batch_wait_ms=1000,
            extract_diagrams=False,
        )
        results = list(pipe.parse_many(sources))
    assert batches == [4]
    assert all(r.error is None for r in results)
    assert peak == 2
    assert pipe.metrics["peak_pending_crops"] == 2


def test_slow_first_page_does_not_block_refill(tmp_path, monkeypatch):
    third = threading.Event()
    seen = []
    with runner_with(answer, layout_batch_size=2) as runner:
        original = runner._recognize_all

        def recognize(image, blocks, size, *args):
            if size[0] == 200:
                assert third.wait(5)
                raise VlmTimeoutError("first")
            if size[0] == 220:
                third.set()
                raise VlmTimeoutError("third")
            seen.append(size[0])
            return original(image, blocks, size, *args)

        monkeypatch.setattr(runner, "_recognize_all", recognize)
        pipe = DocumentPipeline(runner, max_inflight_pages=2, extract_diagrams=False)
        (result,) = pipe.parse_many([make_pdf(tmp_path / "slow.pdf", 4)])
    assert result.error is None
    assert seen == [210, 230]
    ir = validate_ir_contract(result.ir)
    assert [t.page for t in ir.tables] == [2, 4]
    assert [
        w["message"] for w in ir.metadata.warnings if w["code"] == "vlm_timeout"
    ] == ["first", "third"]


def test_correction_failure_settles_every_page(monkeypatch):
    with runner_with(answer) as runner, runner.open_stream(batch_wait_ms=0) as stream:

        def fail(*args):
            raise ValueError("bad correction")

        monkeypatch.setattr(runner, "_page_correction", fail)
        with Image.new("RGB", (80, 80)) as image:
            futures = stream.submit_batch([(image, (80, 80))] * 3)
            for future in futures:
                with pytest.raises(ValueError, match="bad correction"):
                    future.result(timeout=3)


def test_cli_parallel_native_isolates_bad_file(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    make_pdf(tmp_path / "a.pdf")
    make_pdf(tmp_path / "b.pdf")
    (tmp_path / "bad.pdf").write_bytes(b"broken")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as status:
        cli.main(
            [
                str(tmp_path),
                "-o",
                str(out),
                "--workers",
                "2",
                "--render-workers",
                "2",
                "--stats",
                "--no-diagrams",
            ]
        )
    assert status.value.code == 1
    err = capsys.readouterr().err
    assert "FAIL bad.pdf" in err
    assert json.loads(err.splitlines()[-1])["pages"] == 2
    for name in ("a", "b"):
        assert (out / name / f"{name}.ir.json").exists()
        assert (out / name / f"{name}.md").exists()


def test_mixed_batch_failure_isolated_by_source(tmp_path, monkeypatch):
    good = make_pdf(tmp_path / "good.pdf")
    bad = make_pdf(tmp_path / "bad.pdf")
    with runner_with(answer, layout_batch_size=2) as runner:
        original = runner._detect
        calls = []

        def detect(images):
            calls.append(len(images))
            if len(calls) <= 2:
                raise ValueError("broken detector input")
            return original(images)

        monkeypatch.setattr(runner, "_detect", detect)
        pipe = DocumentPipeline(
            runner,
            workers=2,
            max_inflight_pages=2,
            batch_wait_ms=1000,
            extract_diagrams=False,
        )
        results = list(pipe.parse_many([good, bad]))
    assert calls == [2, 1, 1]
    assert sum(r.ir is not None for r in results) == 1
    assert sum(isinstance(r.error, ValueError) for r in results) == 1


def test_pipeline_empty_and_invalid_limits():
    pipe = DocumentPipeline()
    assert list(pipe.parse_many([])) == []
    assert pipe.metrics["pages"] == 0
    for invalid in (
        {"workers": 0},
        {"max_inflight_pages": 0},
        {"batch_wait_ms": -1},
        {"render_workers": -1},
    ):
        with pytest.raises(ValueError):
            DocumentPipeline(**invalid)
    for invalid in ({"max_pending_crops": 0}, {"max_connections": 0}):
        with pytest.raises(ValueError):
            VlmConfig("http://test.local/v1", **invalid)


def test_round_robin_layout_and_partial_batch_flush(monkeypatch):
    with runner_with(answer, layout_batch_size=4) as runner:
        batches = []

        def capture(images):
            batches.append([image.width for image in images])
            return [([], None) for _ in images]

        monkeypatch.setattr(runner, "_detect", capture)
        with Image.new("RGB", (40, 30)) as a, Image.new("RGB", (50, 30)) as b:
            with (
                runner.open_stream(batch_wait_ms=1000) as stream,
                ThreadPoolExecutor(1) as other,
            ):
                first = stream.submit_batch([(a, a.size)] * 3)
                second = other.submit(stream.submit_batch, [(b, b.size)] * 2).result(3)
                assert second[-1].result(3) == []
            assert first[-1].result(1) == []
            assert batches == [[40, 50, 40, 50], [40]]
            with pytest.raises(RuntimeError, match="closed"):
                stream.submit_batch([(a, a.size)])


def test_pipeline_does_not_preload_document_list(tmp_path):
    path = make_pdf(tmp_path / "single.pdf")
    consumed = []

    def sources():
        for index in range(20):
            consumed.append(index)
            yield path

    results = DocumentPipeline(workers=2, extract_diagrams=False).parse_many(sources())
    try:
        assert next(results).error is None
        assert consumed == [0, 1]
    finally:
        results.close()


def gpu_runner(profile, config):
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    assert config.base_url == f"http://test.local/{device}"
    assert profile == "paddleocr_vl_18"
    return runner_with(answer, config)


def delayed_runner(release, profile, config):
    if os.environ["CUDA_VISIBLE_DEVICES"] == "3":
        assert release.wait(30)
    return gpu_runner(profile, config)


def broken_runner(profile, config):
    raise ValueError("detector initialization failed")


def gpu_endpoints():
    return [GpuEndpoint(d, VlmConfig(f"http://test.local/{d}")) for d in ("3", "5")]


def test_gpu_cli_matches_serial_outputs(tmp_path, monkeypatch, capsys):
    pytest.importorskip("httpx")
    monkeypatch.setenv("VLM_BASE_URL", "http://unused.local")
    monkeypatch.setattr(cli, "create_vlm_runner", gpu_runner)
    monkeypatch.setattr(
        cli, "GpuPipeline", partial(GpuPipeline, runner_factory=gpu_runner)
    )
    inputs = tmp_path / "pdf"
    inputs.mkdir()
    sources = [make_pdf(inputs / f"doc{i}.pdf", 2) for i in range(5)]
    (inputs / "broken.pdf").write_bytes(b"bad")
    args = [
        str(inputs),
        "--endpoint",
        "http://test.local/3",
        "--no-diagrams",
        "--stats",
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    for name, flags in [
        ("serial", []),
        ("single", ["--p2"]),
        (
            "multi",
            [
                "--endpoint",
                "http://test.local/5",
                "--workers",
                "2",
                "--crop-batch-size",
                "3",
            ],
        ),
    ]:
        if name == "multi":
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
        out = tmp_path / name
        with pytest.raises(SystemExit) as status:
            cli.main([*args, "-o", str(out), *flags])
        assert status.value.code == 1
        err = capsys.readouterr().err
        assert err.count("FAIL broken.pdf") == 1
        stats = json.loads(err.splitlines()[-1])
        assert (stats["pages"], stats["documents"], stats["failed"]) == (10, 5, 1)
        if flags:
            assert set(stats["gpus"]) == set(
                os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            )
            assert all(m["documents"] + m["failed"] for m in stats["gpus"].values())
        for source in sources:
            stem = source.stem
            dest = out / stem
            ref = tmp_path / "serial" / stem
            ir = json.loads((dest / f"{stem}.ir.json").read_bytes())
            assert len(ir["tables"]) == 2
            assert any(e["type"] == "formula" for e in ir["elements"])
            assert assets(dest / "assets") == assets(ref / "assets")
            assert (dest / f"{stem}.md").read_bytes() == (
                ref / f"{stem}.md"
            ).read_bytes()
            assert ir == json.loads((ref / f"{stem}.ir.json").read_bytes())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"


def test_gpu_preset_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_BASE_URL", "http://test.local/4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    for i in range(10):
        (tmp_path / f"{i}.pdf").touch()
    checked = []

    def check(pipeline, sources, *, assets):
        assert pipeline.options["workers"] == 8
        assert pipeline.options["render_workers"] == 2
        assert pipeline.options["max_inflight_pages"] == 16
        assert pipeline.options["batch_wait_ms"] == 20
        (endpoint,) = pipeline.endpoints
        assert endpoint.device == "4"
        assert endpoint.config == VlmConfig(
            "http://test.local/4",
            layout_batch_size=4,
            crop_batch_size=32,
            max_pending_crops=128,
            step2_crop_timeout_sec=120,
            page_timeout_sec=300,
        )
        checked.append(len(sources))
        yield from ()

    monkeypatch.setattr(GpuPipeline, "parse_many", check)
    cli.main([str(tmp_path), "-o", str(tmp_path / "out"), "--p2"])
    assert checked == [10]


def test_gpu_dynamic_dispatch_and_shutdown(tmp_path):
    pytest.importorskip("httpx")
    release = get_context("spawn").Event()
    sources = [make_pdf(tmp_path / f"file{i}.pdf") for i in range(6)]
    pipeline = GpuPipeline(
        gpu_endpoints(),
        "paddleocr_vl_18",
        runner_factory=partial(delayed_runner, release),
        workers=1,
        extract_diagrams=False,
    )
    results = pipeline.parse_many(sources)
    try:
        fast = [next(results) for _ in range(5)]
        assert [r.source for r in fast] == sources[1:]
        assert all(not r.error for r in fast)
    finally:
        release.set()
    assert [r.source for r in results] == sources[:1]
    assert pipeline.metrics["gpus"]["5"]["documents"] == 5
    results = pipeline.parse_many(sources)
    assert not next(results).error
    results.close()
    assert not any(p.name.startswith("documind-gpu-") for p in active_children())


def test_gpu_startup_failure_and_empty_input(tmp_path):
    pipeline = GpuPipeline(
        gpu_endpoints(), "paddleocr_vl_18", runner_factory=broken_runner
    )
    assert list(pipeline.parse_many([])) == []
    with pytest.raises(
        RuntimeError, match="GPU 3: ValueError: detector initialization failed"
    ):
        list(pipeline.parse_many([tmp_path / "x.pdf"]))
    assert not any(p.name.startswith("documind-gpu-") for p in active_children())


def test_gpu_cli_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("VLM_BASE_URL", raising=False)
    assert gpu_devices(2) == ["0", "1"]
    source = make_pdf(tmp_path / "test.pdf")

    def invalid(*args):
        with pytest.raises(SystemExit) as status:
            cli.main([str(source), "-o", str(tmp_path / "out"), *args])
        assert status.value.code == 2

    invalid("--p2")
    invalid("--endpoint", "http://a", "--endpoint", "http://a/")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    invalid("--endpoint", "http://a", "--endpoint", "http://b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,1")
    invalid("--endpoint", "http://a", "--endpoint", "http://b")


def test_gpu_monitor_stops_on_failure(tmp_path, monkeypatch):
    from unittest.mock import Mock

    proc = Mock()
    proc.poll.return_value = None
    launch = Mock(return_value=proc)
    monkeypatch.setattr("src.gpu_pipeline.subprocess.Popen", launch)
    path = tmp_path / "gpu.csv"
    with pytest.raises(ValueError, match="abort"), monitor_gpus(path, ["3", "5"]):
        raise ValueError("abort")
    assert "3,5" in launch.call_args.args[0]
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
    with pytest.raises(FileExistsError), monitor_gpus(path, ["3"]):
        pass
