import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from src.adapters.vlm import VlmConfig, create_vlm_runner
from src.adapters.vlm.base import LayoutBlock, VlmBlock, VlmTimeoutError

from .prepare import digest
from .pull import apply_repairs
from .retry_timeouts import repair
from .run import publish


def test_crop_isolation(monkeypatch):
    layouts = [
        LayoutBlock("text", (0, 0, 1, 0.1)),
        LayoutBlock("table", (0, 0.1, 1, 0.8)),
        LayoutBlock("text", (0, 0.8, 1, 1)),
    ]

    def timeout(*args, **kwargs):
        raise VlmTimeoutError("timeout")

    def recognize(image, block, *args):
        if block == layouts[-1]:
            timeout()
        if block.label == "table":
            return VlmBlock("table", (0, 10, 100, 80), "<fcel>A<nl>")
        return VlmBlock("text", (0, 0, 100, 10), "Reading order matters. " * 10)

    with (
        create_vlm_runner(
            "paddleocr_vl_18",
            VlmConfig("http://offline.invalid/v1"),
            detector=lambda _: layouts,
        ) as runner,
        ThreadPoolExecutor(3) as pool,
        Image.new("RGB", (100, 100)) as image,
    ):

        def parse():
            return runner._recognize_all(
                image,
                layouts,
                (100, 100),
                None,
                None,
                None,
                {"text": "OCR:"},
                100,
                pool,
            )

        monkeypatch.setattr(runner, "_recognize_crop", recognize)
        monkeypatch.setattr(runner, "_complete", timeout)
        body, table, missing = parse()
        assert body.text.startswith("Reading order")
        assert table.text == "<fcel>A<nl>" and table.label == "table"
        assert table.warnings == missing.warnings == ("vlm_timeout",)
        assert not missing.text
        monkeypatch.setattr(runner, "_recognize_crop", timeout)
        with pytest.raises(VlmTimeoutError):
            parse()

        def bug(*args):
            raise ValueError("bug")

        monkeypatch.setattr(runner, "_recognize_crop", bug)
        with pytest.raises(ValueError, match="bug"):
            parse()


def test_retry_lifecycle(tmp_path):
    root = tmp_path
    source = root / "input"
    source.mkdir()
    out = root / "result"
    out.mkdir()
    jobs = {}
    for i in range(3):
        key = f"{i:05}"
        pdf = source / (key + ".pdf")
        pdf.write_bytes(b"pdf")
        jobs[key] = ["omni", key + ".jpg", pdf.name, digest(pdf)]
    manifest = source / "jobs.json"
    manifest.write_text(json.dumps(jobs))
    (out / "config.json").write_text(json.dumps([digest(manifest), 32, ["offline"]]))
    (out / "retry.pending").touch()
    with pytest.raises(ValueError, match="summary"):
        repair(root)

    def write(folder, key, fail):
        folder.mkdir(parents=True)
        (folder / "prediction.json").write_text(
            json.dumps({key + ".md": "" if fail else "fixed"})
        )
        (folder / "ir.json").write_text(json.dumps({"metadata": {"warnings": []}}))
        (folder / "raw.jsonl").write_text(
            json.dumps({"page": 1, "error": "VlmTimeoutError"}) if fail else ""
        )
        for name in ["blocks", "layout"]:
            (folder / (name + ".jsonl")).touch()
        (folder / "meta.json").write_text(
            json.dumps(
                {
                    "pages": 1,
                    "source": jobs[key],
                    "hashes": {p.name: digest(p) for p in folder.iterdir()},
                }
            )
        )

    for key in jobs:
        write(out / "documents" / key, key, key != "00000")
    (out / "summary.tar.sha256").touch()
    (out / "batch-00000.tar.sha256").touch()
    calls = []

    def retry(folder, trial, urls, batch, profile):
        assert batch == 1 and profile == "retry"
        calls.append(list(json.loads((folder / "jobs.json").read_bytes())))
        for i, key in enumerate(calls[-1]):
            target = trial / "documents" / key
            write(target, key, key == "00002")
            publish(trial, f"batch-{i:05}", [target])

    report = repair(root, retry)
    assert calls == [["00001", "00002"], ["00002"]]
    assert report["unresolved"] == ["00002"] and report["accepted"] == ["00001"]
    assert not (out / "retry.pending").exists()
    shutil.copytree(out / "documents", root / "saved")
    shutil.copy(out / "repairs.tar.gz", root)
    apply_repairs(root, jobs)
    assert (root / "pred/omni/00001.md").read_text() == "fixed"
    assert (root / "saved/00002/raw.jsonl").read_bytes()
    assert (out / "documents/00001/raw.jsonl").read_bytes()
