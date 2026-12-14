from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from contextlib import ExitStack, closing
from pathlib import Path

from src.adapters.vlm import (
    DEFAULT_VLM_PROFILE,
    VlmConfig,
    create_vlm_runner,
    list_profiles,
)
from src.gpu_pipeline import GpuEndpoint, GpuPipeline, gpu_devices, monitor_gpus
from src.markdown import ir_to_markdown
from src.pipeline import DocumentPipeline


def _collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file: {target}")
        return [target]
    if target.is_dir():
        files = sorted(
            path
            for path in target.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not files:
            raise ValueError(f"No .pdf files found in {target}")
        return files
    raise ValueError(f"Input path does not exist: {target}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="documind-pdf",
        description="Parse PDF documents into UnifiedDocumentIR JSON, Markdown, and media assets.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a .pdf file or a directory of .pdf files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output directory for IR JSON, Markdown, and assets.",
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        help="Repeat once per GPU. Defaults to $VLM_BASE_URL or native text-layer mode.",
    )
    parser.add_argument(
        "--p2",
        action="store_true",
        help="Use the GPU benchmark preset (automatic for multiple endpoints).",
    )
    parser.add_argument(
        "--gpu-log",
        type=Path,
        help="Record nvidia-smi samples every second to a new CSV file.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLM_API_KEY"),
        help="Optional VLM API key (defaults to $VLM_API_KEY).",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_VLM_PROFILE,
        help=f"Built-in VLM profile ({', '.join(list_profiles())}) or YAML path.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name override for the VLM server.",
    )
    parser.add_argument(
        "--layout-batch",
        type=int,
        default=4,
        help="Layout detection batch size (default: 4).",
    )
    parser.add_argument(
        "--crop-batch",
        "--crop-batch-size",
        type=int,
        help="Concurrent crop requests per GPU (16, P2: 32).",
    )
    parser.add_argument(
        "--image-format",
        choices=("png", "jpeg"),
        default=None,
        help="Override VLM image encoding format (default: profile setting).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Device for optional diagram extraction (default: cpu).",
    )
    parser.add_argument(
        "--no-diagrams",
        action="store_true",
        help="Disable vector/visual diagram graph extraction.",
    )
    parser.add_argument(
        "--no-assets",
        action="store_true",
        help="Do not write cropped figure and table PNG assets.",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="Only write UnifiedDocumentIR JSON; skip Markdown rendering.",
    )
    parser.add_argument(
        "--no-meta",
        action="store_true",
        help="Omit HTML provenance comments in Markdown output.",
    )
    parser.add_argument(
        "--include-furniture",
        action="store_true",
        help="Include running headers and footers in Markdown output.",
    )
    parser.add_argument(
        "--workers", type=int, help="Documents per pipeline (1, P2: 8)."
    )
    parser.add_argument(
        "--render-workers",
        type=int,
        help="Render processes per pipeline (0, P2: 2).",
    )
    parser.add_argument(
        "--max-inflight-pages",
        type=int,
        default=16,
        help="Total page budget shared by document workers.",
    )
    parser.add_argument(
        "--batch-wait-ms",
        type=int,
        help="Layout batch wait in milliseconds (15, P2: 20).",
    )
    parser.add_argument(
        "--max-pending-crops",
        type=int,
        default=128,
        help="Limit on queued and running crops.",
    )
    parser.add_argument(
        "--max-connections", type=int, help="VLM HTTP connection pool size."
    )
    parser.add_argument(
        "--stats", action="store_true", help="Print pipeline timings as JSON to stderr."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        sources = _collect_inputs(args.input)
    except ValueError as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    fallback = os.getenv("VLM_BASE_URL")
    endpoints = args.endpoint or ([fallback] if fallback else [])
    p2 = args.p2 or len(endpoints) > 1
    if (p2 or args.gpu_log) and not endpoints:
        parser.error("--p2 and --gpu-log require a VLM endpoint")
    if any(not url.strip() for url in endpoints):
        parser.error("Empty VLM endpoint")
    if args.workers is None:
        args.workers = 8 if p2 else 1
    if args.crop_batch is None:
        args.crop_batch = 32 if p2 else 16
    if args.render_workers is None:
        args.render_workers = 2 if p2 else 0
    if args.batch_wait_ms is None:
        args.batch_wait_ms = 20 if p2 else 15
    if (
        min(
            args.workers,
            args.max_inflight_pages,
            args.layout_batch,
            args.crop_batch,
            args.max_pending_crops,
        )
        < 1
        or min(args.render_workers, args.batch_wait_ms) < 0
        or (args.max_connections is not None and args.max_connections < 1)
    ):
        parser.error("Invalid concurrency or batch limits")
    if len({p.stem.strip().casefold() for p in sources}) != len(sources):
        parser.error("PDF file names would share an output directory")
    is_batch = args.input.is_dir()
    args.output.mkdir(parents=True, exist_ok=True)

    def config(url: str) -> VlmConfig:
        return VlmConfig(
            url.strip(),
            model=args.model,
            api_key=args.api_key,
            layout_batch_size=args.layout_batch,
            crop_batch_size=args.crop_batch,
            image_format=args.image_format,
            max_pending_crops=args.max_pending_crops,
            max_connections=args.max_connections,
            **({"step2_crop_timeout_sec": 120, "page_timeout_sec": 300} if p2 else {}),
        )

    def output_dir(source: Path) -> Path:
        return args.output / source.stem.strip() if is_batch else args.output

    def assets(source: Path) -> Path | None:
        return None if args.no_assets else output_dir(source) / "assets"

    failures = 0
    with ExitStack() as stack:
        options = {
            "workers": min(args.workers, len(sources)),
            "render_workers": args.render_workers,
            "max_inflight_pages": args.max_inflight_pages,
            "batch_wait_ms": args.batch_wait_ms,
            "extract_diagrams": not args.no_diagrams,
            "device": args.device,
        }
        try:
            if p2 or args.gpu_log:
                devices = gpu_devices(len(endpoints))
            if p2:
                pipeline = GpuPipeline(
                    [
                        GpuEndpoint(device, config(url))
                        for device, url in zip(devices, endpoints)
                    ],
                    args.profile,
                    **options,
                )
            else:
                runner = (
                    stack.enter_context(
                        create_vlm_runner(args.profile, config(endpoints[0]))
                    )
                    if endpoints
                    else None
                )
                pipeline = DocumentPipeline(runner, **options)
            if args.gpu_log:
                stack.enter_context(monitor_gpus(args.gpu_log, devices))
        except (ValueError, OSError) as error:
            parser.error(str(error))
        results = stack.enter_context(
            closing(pipeline.parse_many(sources, assets=assets))
        )
        for result in results:
            source = result.source
            doc_out = output_dir(source)
            asset_dir = assets(source)
            if args.stats:
                print(
                    json.dumps({"file": source.name, **result.timings}), file=sys.stderr
                )
            if result.error is not None:
                failures += 1
                print(f"FAIL {source.name}: {result.error}", file=sys.stderr)
                continue
            ir = result.ir
            try:
                doc_out.mkdir(parents=True, exist_ok=True)
                ir_path = doc_out / f"{ir.doc_id}.ir.json"
                ir_path.write_text(
                    ir.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                if not args.no_markdown:
                    markdown = ir_to_markdown(
                        ir,
                        include_meta=not args.no_meta,
                        include_furniture=args.include_furniture,
                        asset_root=doc_out if asset_dir is not None else None,
                    )
                    (doc_out / f"{ir.doc_id}.md").write_text(
                        markdown, encoding="utf-8", newline="\n"
                    )
            except (OSError, ValueError, RuntimeError) as error:
                failures += 1
                print(f"FAIL {source.name}: {error}", file=sys.stderr)
                continue
            elapsed = result.timings["total_s"]
            pages = ir.metadata.pages_or_slides or 0
            print(
                f"OK {source.name}: {pages} pages, {len(ir.elements)} elements, "
                f"{len(ir.tables)} tables, {elapsed:.2f}s -> {doc_out}"
            )

    if args.stats:
        print(json.dumps(pipeline.metrics), file=sys.stderr)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
