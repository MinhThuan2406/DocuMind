from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from src.adapters.pdf import PdfAdapter
from src.adapters.vlm import (
    DEFAULT_VLM_PROFILE,
    VlmConfig,
    create_vlm_runner,
    list_profiles,
)
from src.markdown import ir_to_markdown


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
        default=os.getenv("VLM_BASE_URL"),
        help="OpenAI-compatible VLM base URL (defaults to $VLM_BASE_URL; omit for native text-layer mode).",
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
        type=int,
        default=16,
        help="Concurrent VLM crop requests (default: 16).",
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
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        sources = _collect_inputs(args.input)
    except ValueError as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    is_batch = args.input.is_dir()
    args.output.mkdir(parents=True, exist_ok=True)

    runner_cm = (
        create_vlm_runner(
            args.profile,
            VlmConfig(
                args.endpoint,
                model=args.model,
                api_key=args.api_key,
                layout_batch_size=args.layout_batch,
                crop_batch_size=args.crop_batch,
                image_format=args.image_format,
            ),
        )
        if args.endpoint
        else nullcontext(None)
    )

    failures = 0
    with runner_cm as runner:
        for source in sources:
            doc_out = args.output / source.stem.strip() if is_batch else args.output
            doc_out.mkdir(parents=True, exist_ok=True)
            asset_dir = None if args.no_assets else doc_out / "assets"
            adapter = PdfAdapter(
                runner,
                asset_dir=asset_dir,
                extract_diagrams=not args.no_diagrams,
                device=args.device,
            )
            started = perf_counter()
            try:
                ir = adapter.parse(source)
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
            elapsed = perf_counter() - started
            pages = ir.metadata.pages_or_slides or 0
            print(
                f"OK {source.name}: {pages} pages, {len(ir.elements)} elements, "
                f"{len(ir.tables)} tables, {elapsed:.2f}s -> {doc_out}"
            )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
