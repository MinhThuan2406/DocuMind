from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from itertools import batched, islice
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from pdf.eval.metrics import iou, prf
from pdf.eval.reading_order import kendall_tau_matched
from pdf.eval.tables import _norm_levenshtein, teds_score
from pdf.models import BBox
from src.adapters.vlm import (
    CONTAINER_LABELS,
    DEFAULT_VLM_PROFILE,
    VlmBlock,
    VlmConfig,
    VlmError,
    create_vlm_runner,
    list_profiles,
)
from src.adapters.vlm_content import parse_latex, parse_table

_FORMULAS = {
    "equation",
    "equation_block",
    "interline_equation",
    "formula",
    "equation_isolated",
}
_MEDIA = {"image", "image_block", "picture", "figure", "chart", "unknown"}
_HEADINGS = {"title", "doc_title", "paragraph_title", "section_header"}
_FURNITURE = {"header", "footer", "page_header", "page_footer", "page_number"}
_LAYOUT_IOUS = tuple(np.linspace(0.50, 0.95, 10))
_LAYOUT_BASE = {"section_header", "text", "figure", "table", "formula"}
_LAYOUT_EN = _LAYOUT_BASE | {"caption", "footnote", "page_header", "page_footer"}
type Batch = Callable[
    [Sequence[tuple[Image.Image, tuple[float, float]]]], list[list[VlmBlock] | VlmError]
]


@dataclass(frozen=True)
class BenchmarkPage:
    image: Path
    page_size_pt: tuple[float, float]
    blocks: tuple[VlmBlock, ...]
    language: str = "unknown"
    layout: str = ""
    ordered_blocks: int | None = None


def load_pages(
    annotations: Path,
    images: Path,
    *,
    language: str | None,
    vertical: bool,
) -> Iterable[BenchmarkPage]:
    records = json.loads(annotations.read_text(encoding="utf-8"))
    for record in records:
        info = record["page_info"]
        attrs = info.get("page_attribute") or {}
        if language and attrs.get("language") != language:
            continue
        if (
            vertical
            and "vertical"
            not in " ".join(str(value) for value in attrs.values()).lower()
        ):
            continue
        width, height = float(info["width"]), float(info["height"])
        scale = 72 / 150
        blocks = []
        ordered = 0
        # Blocks without a ground-truth order go last and are left out of reading order.
        for block in sorted(
            record["layout_dets"],
            key=lambda value: (value.get("order") is None, value.get("order") or 0),
        ):
            poly = block.get("poly")
            label = block["category_type"]
            if (
                block.get("ignore")
                or label == "abandon"
                or label.endswith("_mask")
                or not poly
                or len(poly) < 4
            ):
                continue
            xs, ys = poly[::2], poly[1::2]
            box = (min(xs) * scale, min(ys) * scale, max(xs) * scale, max(ys) * scale)
            text = block.get("html") or block.get("latex") or block.get("text") or ""
            blocks.append(VlmBlock(label, box, text))
            ordered += block.get("order") is not None
        yield BenchmarkPage(
            images / info["image_path"],
            (width * scale, height * scale),
            tuple(blocks),
            attrs.get("language", "unknown"),
            attrs.get("layout") or attrs.get("subset", ""),
            ordered,
        )


def _category(label: str) -> str:
    if label == "table":
        return label
    if label in _FORMULAS or label == "equation_semantic":
        return "formula"
    if label in _MEDIA:
        return "figure"
    return "text"


def _layout_category(label: str) -> str:
    if label in _HEADINGS:
        return "section_header"
    if label in ("header", "page_header"):
        return "page_header"
    if label in _FURNITURE:
        return "page_footer"
    if label == "caption" or label.endswith("_caption"):
        return "caption"
    if label == "footnote" or label.endswith("_footnote"):
        return "footnote"
    return _category(label)


def _match(
    truth: Sequence[VlmBlock],
    prediction: Sequence[VlmBlock],
) -> dict[int, int]:
    candidates = sorted(
        (-overlap, row, col)
        for row, gt in enumerate(truth)
        for col, pred in enumerate(prediction)
        if _category(gt.label) == _category(pred.label)
        and (overlap := iou(gt.bbox, pred.bbox)) >= 0.10
    )
    matches = {}
    used = set()
    for _, row, col in candidates:
        if row not in matches and col not in used:
            matches[row] = col
            used.add(col)
    return matches


def _ocr_blocks(blocks: Sequence[VlmBlock], *, japanese: bool) -> list[VlmBlock]:
    return [
        block
        for block in blocks
        if block.text.strip()
        and _category(block.label) == "text"
        and (japanese or block.label not in _FURNITURE)
    ]


def _ocr_text(blocks: Sequence[VlmBlock], *, japanese: bool) -> str:
    text = unicodedata.normalize("NFKC", " ".join(block.text for block in blocks))
    return re.sub(r"\s+", "", text) if japanese else " ".join(text.split())


def edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    if not right:
        return len(left)
    matches: dict[str, int] = defaultdict(int)
    for index, char in enumerate(right):
        matches[char] |= 1 << index
    positive, negative = -1, 0
    end = 1 << (len(right) - 1)
    distance = len(right)
    # Each bit tracks the score difference for one position of the shorter string.
    for char in left:
        equal = matches.get(char, 0)
        cells = equal | negative
        diagonal = (((equal & positive) + positive) ^ positive) | equal
        grow = negative | ~(diagonal | positive)
        shrink = positive & diagonal
        distance += bool(grow & end) - bool(shrink & end)
        grow, shrink = (grow << 1) | 1, shrink << 1
        positive = shrink | ~(cells | grow)
        negative = grow & cells
    return distance


@dataclass
class LayoutMetrics:
    expected: Counter[str] = field(default_factory=Counter)
    detections: dict[str, list[list[bool]]] = field(default_factory=dict)

    def score(self, page: BenchmarkPage, prediction: Sequence[VlmBlock]) -> None:
        classes = _LAYOUT_BASE if page.language == "japanese" else _LAYOUT_EN
        expected: dict[str, list[BBox]] = defaultdict(list)
        predicted: dict[str, list[BBox]] = defaultdict(list)
        for bucket, blocks in ((expected, page.blocks), (predicted, prediction)):
            for block in blocks:
                label = _layout_category(block.label)
                if label in classes:
                    bucket[label].append(block.bbox)
        for label in classes:
            truth = expected[label]
            boxes = predicted[label][:100]
            self.expected[label] += len(truth)
            flags = self.detections.setdefault(label, [[] for _ in _LAYOUT_IOUS])
            similarities = [[iou(pred, gt) for gt in truth] for pred in boxes]
            for threshold, matches in zip(_LAYOUT_IOUS, flags, strict=True):
                used: set[int] = set()
                for overlaps in similarities:
                    index = max(
                        (
                            pos
                            for pos, score in enumerate(overlaps)
                            if pos not in used and score >= threshold
                        ),
                        key=overlaps.__getitem__,
                        default=-1,
                    )
                    matches.append(index != -1)
                    if index != -1:
                        used.add(index)

    def metrics(self) -> dict[str, float]:
        true = sum(sum(flags[0]) for flags in self.detections.values())
        total = sum(len(flags[0]) for flags in self.detections.values())
        precision, recall, f1 = prf(
            true, total - true, sum(self.expected.values()) - true
        )
        aps = [
            _average_precision(flags, self.expected[label])
            for label, thresholds in self.detections.items()
            if self.expected[label]
            for flags in thresholds
        ]
        return {
            "layout_precision_50": precision,
            "layout_recall_50": recall,
            "layout_f1_50": f1,
            "layout_map_50_95": mean(aps) if aps else 0.0,
        }


def _average_precision(detections: Sequence[bool], total: int) -> float:
    if not detections:
        return 0.0
    matched = np.cumsum(detections)
    recall = matched / total
    precision = matched / np.arange(1, len(matched) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0.0, 1.0, 101), side="left")
    return float(np.append(envelope, 0.0)[indices].mean())


@dataclass
class BenchmarkResult:
    pages: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
    matched_blocks: int = 0
    target_blocks: int = 0
    text_edits: int = 0
    text_chars: int = 0
    tables: int = 0
    matched_tables: int = 0
    formulas: int = 0
    matched_formulas: int = 0
    repetition_truncated: int = 0
    reading_order_target_blocks: int = 0
    reading_order_matched_blocks: int = 0
    _layout: LayoutMetrics = field(default_factory=LayoutMetrics)
    _similarities: list[float] = field(default_factory=list)
    _formula_ned: list[float] = field(default_factory=list)
    _teds: list[float] = field(default_factory=list)
    _teds_structure: list[float] = field(default_factory=list)
    _reading_order: list[float] = field(default_factory=list)

    def score(self, page: BenchmarkPage, prediction: Sequence[VlmBlock]) -> None:
        self._layout.score(page, prediction)
        # Empty containers are layout regions only; their children carry the content.
        prediction = [
            block
            for block in prediction
            if block.text.strip() or block.label not in CONTAINER_LABELS
        ]
        self.target_blocks += len(page.blocks)
        matches = _match(page.blocks, prediction)
        self.matched_blocks += len(matches)
        japanese = page.language == "japanese"
        gt_text = _ocr_blocks(page.blocks, japanese=japanese)
        predicted_text = _ocr_blocks(prediction, japanese=japanese)
        text_matches = _match(gt_text, predicted_text)
        ordered = len(
            _ocr_blocks(page.blocks[: page.ordered_blocks], japanese=japanese)
        )
        reading_order = {
            index: text_matches[index]
            for index in range(ordered)
            if index in text_matches
        }
        if ordered >= 2:
            self.reading_order_target_blocks += ordered
            self.reading_order_matched_blocks += len(reading_order)
        if len(reading_order) >= 2:
            sequence = [reading_order[index] for index in sorted(reading_order)]
            self._reading_order.append(kendall_tau_matched(sequence, sorted(sequence)))
        expected_text = _ocr_text(gt_text, japanese=japanese)
        actual_text = _ocr_text(predicted_text, japanese=japanese)
        if expected_text:
            distance = edit_distance(expected_text, actual_text)
            self.text_edits += distance
            self.text_chars += len(expected_text)
            self._similarities.append(
                1 - distance / max(len(expected_text), len(actual_text))
            )
        self.repetition_truncated += sum(
            "vlm_repetition_truncated" in block.warnings for block in prediction
        )
        for index, block in enumerate(page.blocks):
            match = prediction[matches[index]] if index in matches else None
            category = _category(block.label)
            if category == "table" and block.text:
                self.tables += 1
                parsed = parse_table(match.text) if match else None
                self.matched_tables += bool(parsed)
                self._teds.append(
                    teds_score(parsed.html, block.text) if parsed else 0.0
                )
                self._teds_structure.append(
                    teds_score(parsed.html, block.text, structure_only=True)
                    if parsed
                    else 0.0
                )
            elif category == "formula" and block.text:
                self.formulas += 1
                expected = parse_latex(block.text) or block.text
                recognized = parse_latex(match.text) if match else None
                self.matched_formulas += bool(recognized)
                self._formula_ned.append(_norm_levenshtein(expected, recognized or ""))

    def metrics(self) -> dict[str, Any]:
        counts = {
            key: value for key, value in vars(self).items() if not key.startswith("_")
        }
        return (
            counts
            | self._layout.metrics()
            | {
                "failed_pages": len(self.errors),
                "micro_cer": self.text_edits / self.text_chars
                if self.text_chars
                else None,
                "text_similarity": mean(self._similarities)
                if self._similarities
                else None,
                "reading_order_block_match": self.reading_order_matched_blocks
                / self.reading_order_target_blocks
                if self.reading_order_target_blocks
                else None,
                "table_match": self.matched_tables / self.tables
                if self.tables
                else None,
                "formula_match": self.matched_formulas / self.formulas
                if self.formulas
                else None,
                "formula_ned": mean(self._formula_ned) if self._formula_ned else None,
                "teds_all": mean(self._teds) if self._teds else None,
                "teds_structure_all": mean(self._teds_structure)
                if self._teds_structure
                else None,
                "kendall_tau_matched": mean(self._reading_order)
                if self._reading_order
                else None,
            }
        )


class ImageBenchmarkHarness:
    def __init__(
        self,
        infer: Batch,
        *,
        batch_size: int = 12,
        predictions_dir: Path | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self.infer = infer
        self.batch_size = batch_size
        self.predictions_dir = predictions_dir
        self.progress = progress

    def _path(self, page: BenchmarkPage) -> Path | None:
        if self.predictions_dir is None:
            return None
        return self.predictions_dir / (page.image.name + ".json")

    def run(self, pages: Iterable[BenchmarkPage]) -> dict[str, Any]:
        result = BenchmarkResult()
        subsets: dict[str, BenchmarkResult] = defaultdict(BenchmarkResult)
        inference_time = 0.0
        fresh_pages = 0
        start = perf_counter()
        if self.predictions_dir is not None:
            self.predictions_dir.mkdir(parents=True, exist_ok=True)

        def score(page: BenchmarkPage, output: list[VlmBlock] | VlmError) -> None:
            reports = [result]
            if page.language == "japanese":
                reports.append(
                    subsets["vertical" if "vertical" in page.layout else "horizontal"]
                )
            for report in reports:
                report.pages += 1
                if isinstance(output, VlmError):
                    report.errors.append(
                        {"file": page.image.name, "error": str(output)}
                    )
                report.score(page, [] if isinstance(output, VlmError) else output)

        for batch in batched(pages, self.batch_size):
            with ExitStack() as stack:
                readable, images = [], []
                completed: dict[Path, list[VlmBlock] | VlmError] = {}
                for page in batch:
                    checkpoint = self._path(page)
                    if checkpoint is not None and checkpoint.is_file():
                        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
                        completed[page.image] = [
                            VlmBlock(**block) for block in cached["blocks"]
                        ]
                        inference_time += cached["seconds"]
                        continue
                    try:
                        image = stack.enter_context(Image.open(page.image))
                        image.load()
                    except OSError as error:
                        completed[page.image] = VlmError(
                            f"Image read failed: {type(error).__name__}"
                        )
                        continue
                    readable.append(page)
                    images.append((image, page.page_size_pt))
                if images:
                    inference_started = perf_counter()
                    outputs = self.infer(images)
                    elapsed = perf_counter() - inference_started
                    inference_time += elapsed
                    fresh_pages += len(images)
                    for page, output in zip(readable, outputs, strict=True):
                        completed[page.image] = output
                        checkpoint = self._path(page)
                        if checkpoint is not None and not isinstance(output, VlmError):
                            temp = checkpoint.with_suffix(".tmp")
                            temp.write_text(
                                json.dumps(
                                    {
                                        "blocks": [asdict(block) for block in output],
                                        "seconds": elapsed / len(images),
                                    },
                                    ensure_ascii=False,
                                ),
                                encoding="utf-8",
                            )
                            temp.replace(checkpoint)
                for page in batch:
                    score(page, completed[page.image])
                if self.progress is not None:
                    self.progress(result.pages, len(result.errors))
        return result.metrics() | {
            "seconds": perf_counter() - start,
            "inference_wall_seconds": inference_time,
            "inference_wall_seconds_per_page": inference_time / result.pages
            if result.pages
            else None,
            "fresh_pages": fresh_pages,
            "subsets": {name: report.metrics() for name, report in subsets.items()},
        }


def _reference(config: VlmConfig) -> Batch:
    from mineru_vl_utils import MinerUClient

    endpoint = config.base_url.rstrip("/").removesuffix("/v1") + "/v1"
    client = MinerUClient(
        "http-client",
        model_name=config.model,
        server_url=endpoint,
        server_headers={"Authorization": f"Bearer {config.api_key}"}
        if config.api_key
        else None,
        max_concurrency=config.crop_batch_size,
        http_timeout=config.page_timeout_sec,
        use_tqdm=False,
    )

    def infer(
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
    ) -> list[list[VlmBlock] | VlmError]:
        results = client.batch_two_step_extract([image for image, _ in pages])
        return [
            [
                VlmBlock(
                    block.type,
                    tuple(
                        value * edge
                        for value, edge in zip(block.bbox, size * 2, strict=True)
                    ),
                    block.content or "",
                )
                for block in blocks
            ]
            for blocks, (_, size) in zip(results, pages, strict=True)
        ]

    return infer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a VLM profile on annotated page images."
    )
    parser.add_argument("annotations", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--endpoint", default=os.getenv("VLM_BASE_URL"))
    parser.add_argument(
        "--profile",
        default=DEFAULT_VLM_PROFILE,
        help=f"Built-in profile ({', '.join(list_profiles())}) or a YAML path.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("VLM_MODEL"),
        help="Served model name; defaults to the profile's model.",
    )
    parser.add_argument("--language")
    parser.add_argument("--vertical", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--engine", choices=("profile", "mineru"), default="profile")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    args = parser.parse_args()
    if not args.endpoint:
        parser.error("Set VLM_BASE_URL or provide --endpoint.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    pages = load_pages(
        args.annotations, args.images, language=args.language, vertical=args.vertical
    )
    config = VlmConfig(args.endpoint, args.model, os.getenv("VLM_API_KEY"))
    with create_vlm_runner(args.profile, config) as runner:
        infer = (
            runner.parse_page_images
            if args.engine == "profile"
            else _reference(replace(config, model=runner.model_name))
        )
        metrics = ImageBenchmarkHarness(
            infer,
            batch_size=args.batch_size,
            predictions_dir=args.predictions_dir,
        ).run(islice(pages, args.limit))
    report = json.dumps(
        {
            "engine": args.engine,
            "profile": runner.parser_name,
            "model": runner.model_name,
            **metrics,
        },
        ensure_ascii=False,
        indent=2,
    )
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    if not metrics["pages"] or metrics["failed_pages"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
