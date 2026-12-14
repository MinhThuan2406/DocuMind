import json

import httpx
import pytest
from PIL import Image, ImageDraw

from src.adapters.vlm.base import LayoutBlock
from src.models import UnifiedDocumentIR

from .capture import traced
from .prepare import WORK, digest
from .pull import receive, unpack
from .replay import replay
from .run import execute


def fake(profile, config):
    def reply(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Test OCR"}, "finish_reason": "stop"}
                ]
            },
        )

    return traced(
        profile,
        config,
        detector=lambda im: [LayoutBlock("text", (0.05, 0.05, 0.8, 0.5))],
        client=httpx.Client(transport=httpx.MockTransport(reply)),
    )


@pytest.mark.parametrize(
    ("count", "profile"), [(1, "medium"), (1, "high"), (1, "retry"), (2, "base")]
)
def test_pipeline(tmp_path, count, profile, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    jobs = {}
    image = Image.new("RGB", (750, 950), "white")
    ImageDraw.Draw(image).rectangle((50, 50, 500, 300), fill="black")
    for i, (kind, name) in enumerate(
        [("omni", "doc.png"), ("olm", "group/doc.pdf"), ("parse", "text/doc")]
    ):
        key = f"{i:05}"
        path = tmp_path / (key + ".pdf")
        image.save(path, save_all=True, append_images=[image] if i == 1 else [])
        jobs[key] = [kind, name, path.name, digest(path)]
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    out = tmp_path / "run"
    urls = [f"http://localhost:{8118 + i}/v1" for i in range(count)]
    execute(tmp_path, out, urls, 2, fake, False, profile)
    archives = list(out.glob("*.tar.gz"))
    assert len(archives) == 3
    for archive in archives:
        unpack(archive, tmp_path, jobs)
    for key in jobs:
        saved = tmp_path / "saved" / key
        UnifiedDocumentIR.model_validate_json((saved / "ir.json").read_bytes())
        for typ in ["raw", "layout", "blocks"]:
            rows = [
                json.loads(s)
                for s in (saved / (typ + ".jsonl")).read_text().splitlines()
            ]
            assert sorted(r["page"] for r in rows) == (
                [1, 2] if key == "00001" else [1]
            )
        assert "Test OCR" in (saved / "raw.jsonl").read_text()
    assert "Test OCR" in (tmp_path / "pred/omni/doc.md").read_text()
    assert (tmp_path / "pred/olm/group/doc_pg2_repeat1.md").exists()
    assert (
        sum(
            p.read_text().count("Test OCR")
            for p in (tmp_path / "pred/olm/group").glob("*.md")
        )
        == 2
    )
    assert (
        "Test OCR"
        in json.loads((tmp_path / "pred/parse/text/doc.result.json").read_bytes())[
            "output"
        ]["markdown"]
    )
    execute(tmp_path, out, urls, 2, fake, False, profile)
    with pytest.raises(ValueError, match="different run"):
        execute(
            tmp_path, out, urls, 2, fake, False, "high" if profile == "base" else "base"
        )
    assert len(list(out.glob("*.tar.gz"))) == 3
    if profile == "high":
        first = out / "batch-00000.tar.gz"
        before = (digest(first), first.stat().st_mtime_ns)
        (out / "batch-00001.tar.sha256").unlink()
        (out / "batch-00001.tar.gz").write_bytes(b"interrupted")
        (out / "summary.tar.sha256").unlink()
        execute(tmp_path, out, urls, 2, fake, False, profile)
        assert (digest(first), first.stat().st_mtime_ns) == before
        assert json.loads((out / "gpu-0.json").read_bytes())["documents"] == 1
        for name in ("batch-00001", "summary"):
            assert (out / f"{name}.tar.sha256").read_text().split()[0] == digest(
                out / f"{name}.tar.gz"
            )
    if count == 2:
        from . import pull

        attempts = []

        def listing(cmd, **kwargs):
            return "".join(p.read_text() for p in out.glob("*.sha256"))

        def download(cmd, stdout, **kwargs):
            offset = int(cmd[-1].split("+")[1].split()[0]) - 1
            data = (out / cmd[-1].split()[-1]).read_bytes()
            attempts.append((cmd[-2], offset))
            if len(attempts) == 1:
                stdout.write(data[:25])
                raise ConnectionError("dropped")
            stdout.write(data[offset:])

        with monkeypatch.context() as patch:
            patch.setattr(pull.subprocess, "check_output", listing)
            patch.setattr(pull.subprocess, "run", download)
            patch.setattr(pull.time, "sleep", lambda _: None)
            pull.sync(
                "primary",
                22,
                "remote",
                tmp_path / "local",
                tmp_path / "jobs.json",
                ("backup", 2222),
            )
        assert attempts[:2] == [("primary", 0), ("backup", 25)]
        assert (tmp_path / "local/verified.json").exists()
        local = tmp_path / "local"
        for mode in ("ir", "blocks", "raw"):
            report = replay(local, tmp_path / mode, mode, tmp_path)
            assert report["documents"] == 3 and not report["changed"]
            for original in (local / "pred").rglob("*"):
                if original.is_file():
                    assert (
                        original.read_bytes()
                        == (tmp_path / mode / original.relative_to(local)).read_bytes()
                    )
        raw = local / "saved/00000/raw.jsonl"
        raw.write_bytes(b"")
        with pytest.raises(ValueError, match="Checksum"):
            replay(local, tmp_path / "bad", "raw", tmp_path)
        assert not (tmp_path / "bad/verified.json").exists()
        assert replay(local, tmp_path / "only", "ir", kind="omni")["documents"] == 1
        with monkeypatch.context() as patch:
            from . import run

            patch.setattr(run, "bench_ir_to_markdown", lambda *a, **kw: "changed")
            with pytest.raises(ValueError, match="differences"):
                replay(local, tmp_path / "strict", "ir", kind="omni")
            assert not (tmp_path / "strict/verified.json").exists()
            result = replay(
                local, tmp_path / "experiment", "ir", kind="omni", allow_changes=True
            )
            assert list(result["changed"]) == ["00000"]
        assert "Test OCR" in (local / "pred/omni/doc.md").read_text()


def test_transfer(tmp_path):
    src = tmp_path / "original"
    src.write_bytes(b"abcdef")
    path = tmp_path / "download.gz"
    with pytest.raises(IOError):
        receive(path, digest(src), 6, lambda n, f: f.write(b"ab"))
    offsets = []

    def resume(n, f):
        offsets.append(n)
        f.write(src.read_bytes()[n:])

    receive(path, digest(src), 6, resume)
    receive(path, digest(src), 6, resume)
    assert offsets == [2]
    assert path.read_bytes() == src.read_bytes()
    with pytest.raises(IOError):
        receive(tmp_path / "bad.gz", digest(src), 6, lambda n, f: f.write(b"broken"))


def mixed_runner(profile, config):
    def reply(request):
        data = json.loads(request.content)
        prompt = next(
            p["text"] for p in data["messages"][-1]["content"] if p["type"] == "text"
        )
        text = {
            "Table Recognition:": "<fcel>A<fcel>B<nl>",
            "Formula Recognition:": "x^2+y^2",
        }.get(prompt, "Thử nghiệm 中文.")
        reason = "length" if prompt == "OCR:" and data["max_tokens"] < 1024 else "stop"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": text}, "finish_reason": reason}]},
        )

    def detect(image):
        return [
            LayoutBlock("text", (0.1, 0.1, 0.8, 0.2)),
            LayoutBlock("table", (0.1, 0.25, 0.8, 0.6)),
            LayoutBlock("display_formula", (0.15, 0.65, 0.75, 0.85)),
        ]

    return traced(
        profile,
        config,
        detector=detect,
        client=httpx.Client(transport=httpx.MockTransport(reply)),
    )


@pytest.mark.skipif(
    not (WORK / "input/jobs.json").exists(), reason="Local benchmark data unavailable"
)
def test_dataset_replay(tmp_path, monkeypatch):
    from shutil import copyfile

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    inputs = WORK / "input"
    manifest = json.loads((inputs / "jobs.json").read_bytes())
    groups = {}
    for key, job in manifest.items():
        groups.setdefault(job[1].split("/")[0] if job[0] == "parse" else job[0], key)
    assert len(groups) == 15
    jobs = {k: manifest[k] for k in groups.values()}
    for key in jobs:
        copyfile(inputs / (key + ".pdf"), tmp_path / (key + ".pdf"))
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    out = tmp_path / "run"
    execute(tmp_path, out, ["http://localhost:8118/v1"], 4, mixed_runner, False)
    for archive in out.glob("*.tar.gz"):
        unpack(archive, tmp_path, jobs)
    (tmp_path / "verified.json").write_text("{}")
    raw = [
        json.loads(line)
        for f in (tmp_path / "saved").glob("*/raw.jsonl")
        for line in f.read_bytes().splitlines()
    ]
    assert any(
        json.loads(r["response"])["choices"][0]["finish_reason"] == "length"
        for r in raw
    )
    assert {"table", "display_formula", "text"} <= {r["crop"]["label"] for r in raw}
    for mode in ("ir", "blocks", "raw"):
        assert replay(tmp_path, tmp_path / mode, mode, inputs)["changed"] == {}
