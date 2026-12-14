import argparse
import json
import os
import tarfile
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from src.adapters.vlm import VlmConfig
from src.gpu_pipeline import GpuEndpoint, GpuPipeline, gpu_devices, monitor_gpus

from .capture import traced
from .formats import (
    _build_parsebench_result,
    _ir_page_markdowns,
    _now_iso,
    bench_ir_to_markdown,
)
from .prepare import digest


def render(ir, job, started, timing, completed=None):
    kind, name, filename, _ = job
    if kind == "omni":
        return {Path(name).stem + ".md": bench_ir_to_markdown(ir, html_tables=True)}
    if kind == "olm":
        return {
            f"{name[:-4]}_pg{i}_repeat1.md": md
            for i, md in _ir_page_markdowns(ir).items()
        }
    result = _build_parsebench_result(
        ir,
        example_id=name,
        source_file_path=filename,
        started_at=started,
        completed_at=completed or _now_iso(),
        latency_ms=int(timing["total_s"] * 1000),
    )
    return {name + ".result.json": json.dumps(result, ensure_ascii=False)}


def publish(out, name, paths):
    archive = out / (name + ".tar.gz")
    tmp = archive.with_suffix(".part")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for path in paths:
            tar.add(path, arcname=path.name)
    sha = digest(tmp)
    tmp.replace(archive)
    marker = archive.with_suffix(".sha256")
    tmp.write_text(f"{sha} {archive.stat().st_size} {archive.name}\n")
    tmp.replace(marker)


PROFILES = {
    "base": (8, 2, 4, 32, 128, 20),
    "medium": (14, 3, 6, 48, 192, 12),
    "high": (20, 4, 8, 64, 256, 10),
    "retry": (1, 1, 1, 4, 8, 0),
}


def execute(folder, out, urls, batch=32, factory=traced, monitor=True, profile="base"):
    workers, renders, layout, crops, pending_limit, wait_ms = PROFILES[profile]
    jobs = json.loads((folder / "jobs.json").read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    signature = [digest(folder / "jobs.json"), batch, urls]
    if profile != "base":
        signature.extend([profile, list(PROFILES[profile])])
    config = out / "config.json"
    if config.exists() and json.loads(config.read_bytes()) != signature:
        raise ValueError("Choose a new output directory for a different run")
    config.write_text(json.dumps(signature))
    trace = out / "documents"
    os.environ["BENCH_TRACE"] = str(trace.absolute())
    endpoints = [
        GpuEndpoint(
            dev,
            VlmConfig(
                url,
                crop_batch_size=crops,
                layout_batch_size=layout,
                max_pending_crops=pending_limit,
                step2_crop_timeout_sec=240 if profile == "retry" else 120,
                page_timeout_sec=600 if profile == "retry" else 300,
            ),
        )
        for dev, url in zip(gpu_devices(len(urls)), urls)
    ]
    pipeline = GpuPipeline(
        endpoints,
        "paddleocr_vl_18",
        runner_factory=factory,
        workers=workers,
        render_workers=renders,
        max_inflight_pages=workers * 2,
        batch_wait_ms=wait_ms,
        extract_diagrams=False,
        device="cpu",
    )
    chunks = {}
    sources = []
    verified = set()
    for marker in out.glob("batch-*.tar.sha256"):
        sha, size, name = marker.read_text().split()
        archive = out / name
        if (
            archive.is_file()
            and archive.stat().st_size == int(size)
            and digest(archive) == sha
        ):
            verified.add(marker.name)
        else:
            marker.unlink()
    for i, key in enumerate(jobs):
        label = f"batch-{i // batch:05}"
        if label + ".tar.sha256" in verified:
            continue
        chunks.setdefault(label, []).append(key)
        path = folder / (key + ".pdf")
        if digest(path) != jobs[key][-1]:
            raise ValueError(path)
        sources.append(path)
    if not sources:
        if not (out / "summary.tar.sha256").exists():
            publish(out, "summary", [config, *out.glob("gpu-*.*")])
        return
    (out / "summary.tar.sha256").unlink(missing_ok=True)
    labels = {k: l for l, keys in chunks.items() for k in keys}
    pending = {k: set(v) for k, v in chunks.items()}
    start = perf_counter()
    started = _now_iso()
    failed = []
    log = out / ("gpu-" + str(len(list(out.glob("gpu-*.csv")))) + ".csv")
    with monitor_gpus(log, [e.device for e in endpoints]) if monitor else nullcontext():
        for result in pipeline.parse_many(sources):
            key = result.source.stem
            if result.error:
                print(key, result.error, flush=True)
                failed.append(key)
                continue
            target = trace / key
            completed = _now_iso()
            predictions = render(
                result.ir, jobs[key], started, result.timings, completed
            )
            (target / "ir.json").write_text(
                result.ir.model_dump_json(), encoding="utf8"
            )
            (target / "prediction.json").write_text(
                json.dumps(predictions, ensure_ascii=False), encoding="utf8"
            )
            meta = {
                "started": started,
                "completed": completed,
                "hashes": {
                    p: digest(target / p)
                    for p in (
                        "ir.json",
                        "blocks.jsonl",
                        "layout.jsonl",
                        "raw.jsonl",
                        "prediction.json",
                    )
                },
                "source": jobs[key],
                "timings": result.timings,
                "pages": result.ir.metadata.pages_or_slides,
                "empty": [p for p, v in predictions.items() if not v.strip()],
            }
            (target / "meta.json").write_text(json.dumps(meta), encoding="utf8")
            label = labels[key]
            pending[label].remove(key)
            if not pending[label]:
                publish(out, label, [trace / k for k in chunks[label]])
                print(label, "ready", flush=True)
    if failed:
        raise RuntimeError(f"Retry failed documents {failed}")
    stats = out / (log.stem + ".json")
    stats.write_text(
        json.dumps(
            {
                "elapsed": perf_counter() - start,
                "metrics": pipeline.metrics,
                "documents": len(sources),
            }
        )
    )
    publish(out, "summary", [config, *out.glob("gpu-*.*")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--profile", choices=PROFILES, default="base")
    args = parser.parse_args()
    if min(args.gpus, args.batch) < 1:
        parser.error("positive counts required")
    execute(
        args.input,
        args.output,
        [f"http://127.0.0.1:{8118 + i}/v1" for i in range(args.gpus)],
        args.batch,
        profile=args.profile,
    )
