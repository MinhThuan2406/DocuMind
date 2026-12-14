import json
import os
import threading
from contextvars import ContextVar, copy_context
from dataclasses import asdict
from itertools import count
from pathlib import Path

from src.adapters import pdf
from src.adapters.vlm import create_vlm_runner
from src.adapters.vlm.runners import _CropPool

document = ContextVar("document")
page = ContextVar("page")
crop = ContextVar("crop")
sequence = ContextVar("sequence")
lock = threading.Lock()


def enqueue_with_trace(submit):
    def enqueue(pool, fn, *args, **kwargs):
        block = args[0] if len(args) == 1 else args[1]
        crop.set((next(sequence.get()), asdict(block)))
        return submit(pool, copy_context().run, fn, *args, **kwargs)

    return enqueue


def request_info(payload):
    task, block = crop.get()
    info = {k: v for k, v in payload.items() if k != "messages"}
    info["prompt"] = [
        m["content"]
        if isinstance(m["content"], str)
        else [part["text"] for part in m["content"] if part["type"] == "text"]
        for m in payload["messages"]
    ]
    return {"task": task, "crop": block, "request": info}


def append(target, event):
    line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
    with lock, target.open("a", encoding="utf8") as f:
        f.write(line)


def traced(profile, config, **options):
    runner = create_vlm_runner(profile, config, **options)
    root = Path(os.environ["BENCH_TRACE"])
    parse = pdf.PdfAdapter.parse
    prepare = pdf._PreparedPage
    detect = runner._detect
    recognize = runner._recognize_all
    submit = _CropPool.submit
    post = runner._http._post

    def start(adapter, file_path):
        folder = root / Path(file_path).stem
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("layout.jsonl", "raw.jsonl", "blocks.jsonl"):
            (folder / filename).write_bytes(b"")
        document.set(folder)
        return parse(adapter, file_path)

    def prepared(*args, **kwargs):
        item = prepare(*args, **kwargs)
        if item.image is not None:
            item.image.bench_ref = (document.get(), item.unit.number)
        return item

    def layout(images):
        results = detect(images)
        for image, (blocks, warp) in zip(images, results, strict=True):
            folder, num = image.bench_ref
            append(
                folder / "layout.jsonl",
                {
                    "page": num,
                    "size": image.size,
                    "warp": None if warp is None else [float(x) for x in warp],
                    "blocks": [asdict(b) for b in blocks],
                },
            )
        return results

    def recognize_page(image, *args, **kwargs):
        page.set(image.bench_ref)
        sequence.set(count())
        blocks = recognize(image, *args, **kwargs)
        folder, num = page.get()
        append(
            folder / "blocks.jsonl",
            {"page": num, "blocks": [asdict(b) for b in blocks]},
        )
        return blocks

    def response(payload, *args, **kwargs):
        folder, num = page.get()
        event = {
            "page": num,
            **request_info(payload),
        }
        try:
            result = post(payload, *args, **kwargs)
        except Exception as exc:
            append(folder / "raw.jsonl", dict(**event, error=type(exc).__name__))
            raise
        append(folder / "raw.jsonl", dict(**event, response=result.text))
        return result

    # Installed only inside the spawned benchmark worker.
    pdf.PdfAdapter.parse = start
    pdf._PreparedPage = prepared
    runner._detect = layout
    runner._recognize_all = recognize_page
    _CropPool.submit = enqueue_with_trace(submit)
    runner._http._post = response
    return runner
