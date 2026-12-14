import argparse
import json
import os
import re
from collections import defaultdict, deque
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import TypeAdapter

from src.adapters import pdf
from src.adapters.vlm import VlmConfig, create_vlm_runner
from src.adapters.vlm.base import LayoutBlock, VlmBlock
from src.adapters.vlm.runners import _CropPool
from src.models import UnifiedDocumentIR

from . import capture
from .prepare import WORK, digest
from .run import render

layouts = TypeAdapter(list[LayoutBlock])
blocks = TypeAdapter(list[VlmBlock])


def read(folder, name, meta):
    path = folder / name
    if digest(path) != meta["hashes"][name]:
        raise ValueError(f"Checksum mismatch: {path}")
    return path.read_bytes()


def rows(folder, name, meta):
    return [
        json.loads(line) for line in read(folder, name + ".jsonl", meta).splitlines()
    ]


def index(records):
    result = {r["page"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate page in trace")
    return result


class Playback:
    def __init__(self, mode):
        self.mode = mode

    def load(self, folder, meta):
        self.layout = index(rows(folder, "layout", meta))
        self.saved = index(rows(folder, "blocks", meta))
        self.raw = defaultdict(deque)
        self.errors = []
        self.differences = []
        if self.mode == "raw":
            for r in rows(folder, "raw", meta):
                if "response" not in r:
                    raise ValueError(f"Unsuccessful VLM request on page {r['page']}")
                self.raw[r["page"], r["task"]].append(r)

    def fail(self, message):
        self.errors.append(message)
        raise ValueError(message)

    def detect(self, images):
        results = []
        for image in images:
            n = image.replay_page
            row = self.layout.pop(n, None)
            if row is None or list(image.size) != row["size"]:
                self.fail(f"Missing layout or raster size mismatch on page {n}")
            results.append((layouts.validate_python(row["blocks"]), row["warp"]))
        return results

    def recognize(self, image, *args, **kwargs):
        n = image.replay_page
        row = self.saved.pop(n, None)
        if row is None:
            self.fail(f"Missing blocks on page {n}")
        expected = blocks.validate_python(row["blocks"])
        if self.mode == "blocks":
            return expected
        capture.page.set(n)
        capture.sequence.set(count())
        actual = self.original(image, *args, **kwargs)
        if actual != expected:
            self.differences.append(n)
        return actual

    def post(self, payload, *args, **kwargs):
        n = capture.page.get()
        info = json.loads(json.dumps(capture.request_info(payload)))
        key = n, info["task"]
        queue = self.raw[key]
        if not queue:
            self.fail(f"Missing VLM response for {key}")
        row = queue.popleft()
        if any(row[k] != v for k, v in info.items()):
            self.fail(f"VLM request mismatch for {key}")
        return httpx.Response(200, content=row["response"].encode())

    def validate(self):
        if self.errors or self.layout or self.saved or any(self.raw.values()):
            raise ValueError(self.errors or "Unconsumed trace records")


@contextmanager
def offline(mode):
    if mode == "ir":
        yield None, None
        return
    playback = Playback(mode)
    prepare = pdf._PreparedPage

    def prepared(*args, **kwargs):
        item = prepare(*args, **kwargs)
        if item.image is not None:
            item.image.replay_page = item.unit.number
        return item

    def blocked(_):
        playback.fail("Unexpected network call")

    cfg = VlmConfig(
        "http://offline.invalid/v1",
        crop_batch_size=8,
        step2_crop_timeout_sec=120,
        page_timeout_sec=300,
    )
    with (
        httpx.Client(transport=httpx.MockTransport(blocked)) as client,
        create_vlm_runner("paddleocr_vl_18", cfg, client=client) as runner,
        patch.object(pdf, "_PreparedPage", prepared),
        patch.object(_CropPool, "submit", capture.enqueue_with_trace(_CropPool.submit)),
    ):
        playback.original = runner._recognize_all
        runner._detect = playback.detect
        runner._recognize_all = playback.recognize
        runner._http._post = playback.post
        with runner.open_stream(batch_wait_ms=0) as stream:
            yield (
                playback,
                pdf.PdfAdapter(
                    runner,
                    extract_diagrams=False,
                    workers=pdf.PdfWorkers(stream, None, 16),
                ),
            )


def replay(root, out, mode, inputs=WORK / "input", kind=None, allow_changes=False):
    if mode not in {"ir", "blocks", "raw"}:
        raise ValueError(mode)
    if not (root / "verified.json").is_file():
        raise ValueError("Missing verified transfer")
    if json.loads((root / "saved/config.json").read_bytes())[0] != digest(
        root / "jobs.json"
    ):
        raise ValueError("Input manifest mismatch")
    jobs = json.loads((root / "jobs.json").read_bytes())
    selected = {k: v for k, v in jobs.items() if not kind or v[0] == kind}
    if not selected:
        raise ValueError("No jobs selected")
    out.mkdir(parents=True, exist_ok=False)
    changed = {}
    with offline(mode) as (playback, adapter):
        for key, job in selected.items():
            if (
                not re.fullmatch(r"\d{5}", key)
                or job[0] not in {"olm", "omni", "parse"}
                or Path(job[1]).anchor
                or ".." in Path(job[1]).parts
            ):
                raise ValueError(key)
            folder = root / "saved" / key
            meta = json.loads((folder / "meta.json").read_bytes())
            if meta["source"] != job:
                raise ValueError(f"Source mismatch: {key}")
            baseline = json.loads(read(folder, "prediction.json", meta))
            if mode == "ir":
                ir = UnifiedDocumentIR.model_validate_json(
                    read(folder, "ir.json", meta)
                )
            else:
                source = inputs / (key + ".pdf")
                if digest(source) != job[-1]:
                    raise ValueError(f"PDF mismatch: {key}")
                playback.load(folder, meta)
                ir = adapter.parse(source)
                playback.validate()
                dest = out / "ir" / (key + ".json")
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(ir.model_dump_json().encode())
            pred = render(ir, job, meta["started"], meta["timings"], meta["completed"])
            if not pred or set(pred) != set(baseline):
                raise ValueError(f"Prediction file set changed: {key}")
            diff = [name for name in pred if pred[name] != baseline[name]]
            pages = playback.differences if playback else []
            if diff or pages:
                changed[key] = {"prediction": diff, "blocks": pages}
            for name, text in pred.items():
                path = out / "pred" / job[0] / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(text.encode())
    report = {
        "mode": mode,
        "documents": len(selected),
        "benchmarks": sorted({j[0] for j in selected.values()}),
        "changed": changed,
    }
    (out / "replay.json").write_text(json.dumps(report, indent=2))
    print(mode, len(selected), "documents,", len(changed), "changed")
    if changed and not allow_changes:
        raise ValueError("Output differences, see replay.json")
    (out / "verified.json").write_text(json.dumps(report))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=["ir", "blocks", "raw"], required=True)
    p.add_argument("--kind", choices=["omni", "olm", "parse"])
    p.add_argument("--inputs", type=Path, default=WORK / "input")
    p.add_argument("--allow-changes", action="store_true")
    a = p.parse_args()
    dest = a.output.absolute()
    if os.name == "nt":
        dest = Path("\\\\?\\" + str(dest))
    replay(a.root, dest, a.mode, a.inputs, a.kind, a.allow_changes)
