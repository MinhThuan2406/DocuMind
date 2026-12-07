from __future__ import annotations

import math
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Self

from PIL import Image

from pdf.text import xy_cut_order
from src.adapters.routing import PdfPreflightProfile, crop_is_vertical
from src.adapters.vlm.base import (
    CONTAINER_LABELS,
    FORMULA_LABELS,
    IMAGE_LABELS,
    Completion,
    LayoutBlock,
    LayoutDetector,
    OpenAIVlmClient,
    PageCorrection,
    SleepFn,
    VerticalOcr,
    VlmBlock,
    VlmConfig,
    VlmError,
    VlmPageRunner,
    clip_layout,
    crop_margin,
    ensure_rgb,
    is_uniform_image,
    pixel_crop,
    plan_page_correction,
    repeat_start,
    repetition_detected,
    to_points,
)
from src.adapters.vlm.parsers import parse_layout, parse_page_output
from src.adapters.vlm.profile import DEFAULT_VLM_PROFILE, VlmProfile, load_profile
from src.adapters.vlm_content import normalize_text

if TYPE_CHECKING:
    import httpx


def _resolve_prompts(profile: VlmProfile) -> tuple[str | None, dict[str, str]]:
    prompts = profile.prompts
    system = prompts.system
    resolved: dict[str, str] = {}
    if prompts.preset == "mineru_default":
        from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS
        from mineru_vl_utils.vlm_client import DEFAULT_SYSTEM_PROMPT

        if system is None:
            system = DEFAULT_SYSTEM_PROMPT
        resolved.update(
            {
                "layout": DEFAULT_PROMPTS["[layout]"],
                "text": DEFAULT_PROMPTS["[default]"],
                "table": DEFAULT_PROMPTS["table"],
                "formula": DEFAULT_PROMPTS["equation"],
                "chart": DEFAULT_PROMPTS["chart"],
            }
        )
    for key in ("page", "layout", "text", "table", "formula", "chart", "seal"):
        value = getattr(prompts, key)
        if value is not None:
            resolved[key] = value
    return system, resolved


def _map_label(label: str, profile: VlmProfile) -> str:
    key = label.strip().lower().replace("-", "_").replace(" ", "_")
    return profile.output.label_map.get(label, profile.output.label_map.get(key, key))


_NON_TEXT = (
    IMAGE_LABELS | CONTAINER_LABELS | FORMULA_LABELS | {"table", "chart", "seal"}
)
_MARKUP = re.compile(r"<[^>]*>|[|\-\s]")


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _covered(inner: Sequence[float], outer: Sequence[float]) -> float:
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    size = _area(inner)
    return width * height / size if width > 0 and height > 0 and size > 0 else 0.0


def _visible_chars(text: str) -> int:
    return len(_MARKUP.sub("", text))


# Detectors box circled numbers and badges inside text lines as images; drop those.
def _drop_inline_glyphs(
    blocks: Sequence[LayoutBlock], profile: VlmProfile
) -> list[LayoutBlock]:
    labels = [_map_label(block.label, profile) for block in blocks]
    hosts = [b.bbox for b, label in zip(blocks, labels) if label not in _NON_TEXT]
    return [
        block
        for block, label in zip(blocks, labels)
        if label not in IMAGE_LABELS
        or not any(
            _covered(block.bbox, host) >= 0.8
            and _area(block.bbox) <= 0.15 * _area(host)
            for host in hosts
        )
    ]


class BaseVlmRunner(ABC):
    def __init__(
        self,
        profile: VlmProfile,
        config: VlmConfig,
        *,
        client: httpx.Client | None = None,
        vertical_ocr: VerticalOcr | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        self.profile = profile
        self.config = config if config.model else replace(config, model=profile.model)
        self._http = OpenAIVlmClient(self.config, client=client, sleep_fn=sleep_fn)
        self._vertical_ocr = vertical_ocr

    @property
    def parser_name(self) -> str:
        return self.profile.name

    @property
    def model_name(self) -> str:
        return self.config.model or self.profile.model

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _complete(
        self,
        image: Image.Image,
        prompt: str,
        *,
        system_prompt: str | None,
        deadline: float,
        limit: float,
        penalty: float | None,
        max_tokens: int,
    ) -> Completion:
        decoding = self.profile.decoding
        return self._http.complete_image(
            image,
            prompt,
            system_prompt=system_prompt,
            image_first=self.profile.prompts.image_first,
            temperature=decoding.temperature,
            top_p=decoding.top_p,
            repetition_penalty=penalty,
            max_tokens=max_tokens,
            extra_body=decoding.extra_body,
            image_format=self.profile.media.image_format,
            limit=limit,
            deadline=deadline,
        )

    def _strip_columns(
        self,
        image: Image.Image,
        text_prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        penalty: float | None,
        deadline: float,
    ) -> str:
        width, height = image.size
        strip_width = max(1.0, height / 2.5)
        count = max(2, math.ceil(width / strip_width))
        texts = []
        for index in range(count - 1, -1, -1):
            crop = pixel_crop(image, (index / count, 0.0, (index + 1) / count, 1.0))
            result = self._complete(
                crop,
                text_prompt,
                system_prompt=system_prompt,
                deadline=deadline,
                limit=self.config.step2_crop_timeout_sec,
                penalty=penalty,
                max_tokens=max_tokens,
            )
            if not result.text.strip() or repetition_detected(
                result.text, result.finish_reason
            ):
                return ""
            texts.append(result.text)
        return normalize_text("\n".join(texts))

    def _recognize_crop(
        self,
        image: Image.Image,
        layout: LayoutBlock,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        system_prompt: str | None,
        prompts: dict[str, str],
        deadline: float,
        correction: PageCorrection | None = None,
        page_has_ink: bool = False,
    ) -> VlmBlock:
        label = _map_label(layout.label, self.profile)
        box = layout.bbox
        points = to_points(box, page_size)
        if label in IMAGE_LABELS or label in CONTAINER_LABELS:
            return VlmBlock(label, points)
        if label == "chart" and not self.profile.media.recognize_charts:
            return VlmBlock(label, points)
        if label == "seal" and "seal" not in prompts:
            return VlmBlock(label, points)

        crop = pixel_crop(image, box, layout.angle, layout.polygon, correction)
        if (
            self.profile.media.skip_uniform_crops
            and page_has_ink
            and is_uniform_image(crop)
        ):
            return VlmBlock(label, points, "")
        if label in FORMULA_LABELS:
            crop = crop_margin(crop)
        area = (box[2] - box[0]) * (box[3] - box[1])
        decoding = self.profile.decoding
        default_penalty = decoding.repetition_penalty
        formula_penalty = (
            decoding.formula_repetition_penalty
            if decoding.formula_repetition_penalty is not None
            else default_penalty
        )

        max_tokens = min(2048, max(256, math.ceil(area * 4096)))
        token_cap = decoding.text_max_tokens
        initial = default_penalty
        if label == "table":
            prompt_key = "table"
            max_tokens = token_cap = decoding.table_max_tokens
        elif label in FORMULA_LABELS:
            prompt_key = "formula"
            max_tokens = token_cap = decoding.formula_max_tokens
            initial = formula_penalty
        elif label == "chart":
            prompt_key = "chart"
        elif label == "seal":
            prompt_key = "seal"
        else:
            prompt_key = "text"

        prompt = prompts.get(prompt_key) or prompts.get("text")
        if prompt is None:
            raise VlmError(
                f"Profile '{self.profile.name}' has no prompt for '{prompt_key}'"
            )

        penalties: tuple[float | None, ...] = (initial, *decoding.retry_penalties)
        completed = Completion("")
        index = 0
        while index < len(penalties):
            completed = self._complete(
                crop,
                prompt,
                system_prompt=system_prompt,
                deadline=deadline,
                limit=self.config.step2_crop_timeout_sec,
                penalty=penalties[index],
                max_tokens=max_tokens,
            )
            if (
                prompt_key == "formula"
                and completed.finish_reason != "length"
                and repeat_start(completed.text) is None
            ):
                return VlmBlock(
                    label,
                    points,
                    completed.text,
                    0.95 if index == 0 else 0.80,
                )
            if not repetition_detected(
                completed.text, completed.finish_reason, table=label == "table"
            ):
                return VlmBlock(
                    label,
                    points,
                    completed.text,
                    0.95 if index == 0 else 0.80,
                    merge_prev=layout.merge_prev,
                )
            # A length stop without a loop means the area-based budget was too small.
            if (
                completed.finish_reason == "length"
                and max_tokens < token_cap
                and repeat_start(completed.text, table=label == "table") is None
            ):
                max_tokens = token_cap
                continue
            index += 1

        warnings: list[str] = []
        vertical = (preflight is not None and preflight.vertical_text_risk) or (
            layout.angle % 180 == 0
            and crop_is_vertical(
                completed.text, points[2] - points[0], points[3] - points[1]
            )
        )
        if vertical and prompt_key == "text":
            warnings.append("vertical_text_risk")
            for fallback in (self._vertical_ocr, text_layer):
                if fallback is None:
                    continue
                text = fallback(crop, points)
                if text and not repetition_detected(text):
                    return VlmBlock(
                        label,
                        points,
                        text,
                        0.50,
                        "ocr_fallback",
                        (*warnings, "vlm_fallback_used"),
                    )
            strip_penalty = penalties[-1]
            if text := self._strip_columns(
                crop, prompt, system_prompt, max_tokens, strip_penalty, deadline
            ):
                return VlmBlock(
                    label,
                    points,
                    text,
                    0.80,
                    warnings=tuple(warnings),
                    merge_prev=layout.merge_prev,
                )

        start = repeat_start(completed.text, table=label == "table")
        text = (
            completed.text[:start].strip()
            if start is not None
            else completed.text.strip()
        )
        return VlmBlock(
            label,
            points,
            text,
            0.45,
            warnings=(*warnings, "vlm_repetition_truncated"),
            merge_prev=layout.merge_prev,
        )

    def _recognize_all(
        self,
        image: Image.Image,
        blocks: Sequence[LayoutBlock],
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        system_prompt: str | None,
        prompts: dict[str, str],
        deadline: float,
        executor: ThreadPoolExecutor,
        correction: PageCorrection | None = None,
    ) -> list[VlmBlock]:
        if self.profile.media.drop_inline_glyphs:
            blocks = _drop_inline_glyphs(blocks, self.profile)
        page_has_ink = not is_uniform_image(image)
        futures = [
            executor.submit(
                self._recognize_crop,
                image,
                block,
                page_size,
                preflight,
                text_layer,
                system_prompt,
                prompts,
                deadline,
                correction,
                page_has_ink,
            )
            for block in blocks
        ]
        try:
            results = [
                replace(future.result(), angle=block.angle)
                for future, block in zip(futures, blocks, strict=True)
            ]
        finally:
            for future in futures:
                future.cancel()
        if not self.profile.media.recover_table_text:
            return results
        return self._recover_table_text(
            image, blocks, results, system_prompt, prompts, deadline, executor, correction
        )

    # Re-read tables far sparser than the page's body text; a text-dense reading replaces the table.
    def _recover_table_text(
        self,
        image: Image.Image,
        layouts: Sequence[LayoutBlock],
        blocks: list[VlmBlock],
        system_prompt: str | None,
        prompts: dict[str, str],
        deadline: float,
        executor: ThreadPoolExecutor,
        correction: PageCorrection | None = None,
    ) -> list[VlmBlock]:
        body = [b for b in blocks if b.label not in _NON_TEXT]
        body_area = sum(_area(b.bbox) for b in body)
        if not body_area:
            return blocks
        limit = (
            self.profile.media.text_density
            * sum(_visible_chars(b.text) for b in body)
            / body_area
        )

        def read(layout: LayoutBlock) -> str:
            result = self._complete(
                pixel_crop(image, layout.bbox, layout.angle, layout.polygon, correction),
                prompts["text"],
                system_prompt=system_prompt,
                deadline=deadline,
                limit=self.config.step2_crop_timeout_sec,
                penalty=self.profile.decoding.repetition_penalty,
                max_tokens=self.profile.decoding.text_max_tokens,
            )
            if repetition_detected(result.text, result.finish_reason):
                return ""
            return result.text

        pending = {
            index: executor.submit(read, layouts[index])
            for index, block in enumerate(blocks)
            if block.label == "table"
            and _visible_chars(block.text) < limit * _area(block.bbox)
        }
        recovered = {}
        for index, future in pending.items():
            table, text = blocks[index], future.result()
            chars = _visible_chars(text)
            if chars >= limit * _area(table.bbox) and chars >= 2 * _visible_chars(
                table.text
            ):
                recovered[index] = VlmBlock(
                    "text", table.bbox, text, 0.80, angle=table.angle
                )
        regions = [blocks[index].bbox for index in recovered]
        return [
            recovered.get(index, block)
            for index, block in enumerate(blocks)
            if index in recovered
            or block.label in _NON_TEXT
            or not any(_covered(block.bbox, region) >= 0.9 for region in regions)
        ]

    @abstractmethod
    def _parse_page(
        self,
        image: Image.Image,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        executor: ThreadPoolExecutor,
    ) -> list[VlmBlock]: ...

    def parse_page_image(
        self,
        image: Image.Image,
        page_size_pt: tuple[float, float],
        preflight: PdfPreflightProfile | None = None,
        *,
        text_layer: VerticalOcr | None = None,
    ) -> list[VlmBlock]:
        with ThreadPoolExecutor(max_workers=self.config.crop_batch_size) as crops:
            return self._parse_page(image, page_size_pt, preflight, text_layer, crops)

    def parse_page_images(
        self,
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
        *,
        preflights: Sequence[PdfPreflightProfile | None] | None = None,
        text_layers: Sequence[VerticalOcr | None] | None = None,
    ) -> list[list[VlmBlock] | VlmError]:
        preflight_list = preflights or [None] * len(pages)
        layer_list = text_layers or [None] * len(pages)

        def parse(
            item: tuple[
                tuple[Image.Image, tuple[float, float]],
                PdfPreflightProfile | None,
                VerticalOcr | None,
            ],
        ) -> list[VlmBlock] | VlmError:
            page, preflight, text_layer = item
            try:
                return self._parse_page(*page, preflight, text_layer, crops)
            except VlmError as error:
                return error

        with (
            ThreadPoolExecutor(max_workers=self.config.crop_batch_size) as crops,
            ThreadPoolExecutor(max_workers=self.config.layout_batch_size) as layouts,
        ):
            return list(
                layouts.map(
                    parse,
                    zip(pages, preflight_list, layer_list, strict=True),
                )
            )


class TwoStepVlmRunner(BaseVlmRunner):
    def _parse_page(
        self,
        image: Image.Image,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        executor: ThreadPoolExecutor,
    ) -> list[VlmBlock]:
        if any(not math.isfinite(edge) or edge <= 0 for edge in page_size):
            raise ValueError("Page dimensions must be finite and positive")
        system_prompt, prompts = _resolve_prompts(self.profile)
        layout_prompt = prompts.get("layout")
        if layout_prompt is None:
            raise VlmError(f"Profile '{self.profile.name}' has no layout prompt")

        deadline = monotonic() + self.config.page_timeout_sec
        image = ensure_rgb(image)
        layout_cfg = self.profile.layout
        layout_image = (
            image.resize(layout_cfg.size, Image.Resampling.BICUBIC)
            if layout_cfg.size
            else image
        )
        layout_penalty = (
            1.0 if self.profile.decoding.repetition_penalty is not None else None
        )
        layout = self._complete(
            layout_image,
            layout_prompt,
            system_prompt=system_prompt,
            deadline=deadline,
            limit=self.config.step1_timeout_sec,
            penalty=layout_penalty,
            max_tokens=layout_cfg.max_tokens,
        )
        if layout.finish_reason == "length" and layout_cfg.retry_max_tokens:
            layout = self._complete(
                layout_image,
                layout_prompt,
                system_prompt=system_prompt,
                deadline=deadline,
                limit=self.config.page_timeout_sec,
                penalty=layout_penalty,
                max_tokens=layout_cfg.retry_max_tokens,
            )
        blocks = parse_layout(layout_cfg.parser, layout.text)
        if not blocks and (
            layout.finish_reason == "length"
            or layout.text.strip()
            or preflight is not None
        ):
            raise VlmError(
                "VLM layout exceeded its token budget"
                if layout.finish_reason == "length"
                else "VLM returned no valid layout blocks"
            )
        return self._recognize_all(
            image,
            blocks,
            page_size,
            preflight,
            text_layer,
            system_prompt,
            prompts,
            deadline,
            executor,
        )


class SinglePassVlmRunner(BaseVlmRunner):
    def _parse_page(
        self,
        image: Image.Image,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        executor: ThreadPoolExecutor,
    ) -> list[VlmBlock]:
        del text_layer, executor
        if any(not math.isfinite(edge) or edge <= 0 for edge in page_size):
            raise ValueError("Page dimensions must be finite and positive")
        system_prompt, prompts = _resolve_prompts(self.profile)
        page_prompt = prompts.get("page")
        if page_prompt is None:
            raise VlmError(f"Profile '{self.profile.name}' has no page prompt")

        deadline = monotonic() + self.config.page_timeout_sec
        image = ensure_rgb(image)
        layout_cfg = self.profile.layout
        page_image = (
            image.resize(layout_cfg.size, Image.Resampling.BICUBIC)
            if layout_cfg.size
            else image
        )
        decoding = self.profile.decoding
        penalties: tuple[float | None, ...] = (
            decoding.repetition_penalty,
            *decoding.retry_penalties,
        )
        completed = Completion("")
        truncated = False
        for index, penalty in enumerate(penalties):
            budget = (
                layout_cfg.retry_max_tokens
                if index > 0 and layout_cfg.retry_max_tokens
                else layout_cfg.max_tokens
            )
            completed = self._complete(
                page_image,
                page_prompt,
                system_prompt=system_prompt,
                deadline=deadline,
                limit=self.config.page_timeout_sec,
                penalty=penalty,
                max_tokens=budget,
            )
            if not repetition_detected(
                completed.text, completed.finish_reason, table=True
            ):
                truncated = False
                break
            truncated = True

        text = completed.text
        if truncated and (start := repeat_start(text, table=True)) is not None:
            text = text[:start]
        blocks = parse_page_output(
            layout_cfg.parser, text, page_size, self.profile.output.label_map
        )
        if not blocks and (
            completed.finish_reason == "length" or text.strip() or preflight is not None
        ):
            raise VlmError(
                "VLM single-pass output exceeded its token budget"
                if completed.finish_reason == "length"
                else "VLM returned no valid page blocks"
            )
        if not truncated:
            return blocks
        return [
            replace(
                block,
                confidence=min(block.confidence, 0.45),
                warnings=(*block.warnings, "vlm_repetition_truncated"),
            )
            for block in blocks
        ]


def _normalized(
    boxes: Iterable[tuple[str, Sequence[float]] | tuple[str, Sequence[float], Sequence[Sequence[float]] | None]],
    width: int,
    height: int,
) -> list[LayoutBlock]:
    blocks = []
    for item in boxes:
        label, (x0, y0, x1, y1) = item[0], item[1]
        raw_poly = item[2] if len(item) > 2 else None
        polygon = (
            [(float(px) / width, float(py) / height) for px, py in raw_poly]
            if raw_poly is not None and len(raw_poly) >= 3
            else None
        )
        block = clip_layout(
            label,
            (x0 / width, y0 / height, x1 / width, y1 / height),
            polygon=polygon,
        )
        if block:
            blocks.append(block)
    return blocks


def _contains(outer: Sequence[float], inner: Sequence[float]) -> bool:
    x, y = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def _heron_detector(name: str, threshold: float) -> LayoutDetector:
    from pdf.backends.registry import get

    backend = get("detector", name)

    def detect(image: Image.Image) -> list[LayoutBlock]:
        width, height = image.size
        items = [item for item in backend.detect(image) if item.score >= threshold]
        ordered = xy_cut_order(
            items, lambda item: item.bbox, page_rect=(0, 0, width, height)
        )
        return _normalized(
            ((str(item.label), item.bbox) for item in ordered), width, height
        )

    return detect


class _PaddleLayoutDetector:
    def __init__(self, name: str, threshold: float, options: dict[str, Any]) -> None:
        import numpy as np
        from paddleocr import LayoutDetection

        self._np = np
        self._model = LayoutDetection(model_name=name)
        self._threshold = threshold
        self._options = options

    def _unpack(
        self, result: Any, width: int, height: int
    ) -> tuple[list[LayoutBlock], Sequence[float] | None]:
        data = result.json.get("res", result.json)
        blocks = _order_paddle_boxes(data["boxes"], width, height, self._threshold)
        return blocks, data.get("warp_params")

    def detect_with_meta(
        self, image: Image.Image
    ) -> tuple[list[LayoutBlock], Sequence[float] | None]:
        bgr = self._np.asarray(image)[:, :, ::-1]
        result = next(
            iter(self._model.predict(bgr, threshold=self._threshold, **self._options))
        )
        return self._unpack(result, image.width, image.height)

    def __call__(self, image: Image.Image) -> list[LayoutBlock]:
        return self.detect_with_meta(image)[0]

    def detect_batch_with_meta(
        self, images: Sequence[Image.Image], batch_size: int
    ) -> list[tuple[list[LayoutBlock], Sequence[float] | None]]:
        if len(images) <= 1:
            return [self.detect_with_meta(image) for image in images]
        bgrs = [self._np.asarray(image)[:, :, ::-1] for image in images]
        results = list(
            self._model.predict(
                bgrs,
                batch_size=max(1, batch_size),
                threshold=self._threshold,
                **self._options,
            )
        )
        return [
            self._unpack(result, image.width, image.height)
            for image, result in zip(images, results, strict=True)
        ]

    def detect_batch(
        self, images: Sequence[Image.Image], batch_size: int
    ) -> list[list[LayoutBlock]]:
        return [blocks for blocks, _ in self.detect_batch_with_meta(images, batch_size)]


def _paddle_detector(
    name: str, threshold: float, options: dict[str, Any]
) -> LayoutDetector:
    return _PaddleLayoutDetector(name, threshold, options)


def _order_paddle_boxes(
    boxes: Sequence[dict], width: int, height: int, threshold: float
) -> list[LayoutBlock]:
    boxes = [box for box in boxes if box["score"] >= threshold]
    regions = [box["coordinate"] for box in boxes if box["label"] != "inline_formula"]
    boxes = [
        box
        for box in boxes
        if box["label"] != "inline_formula"
        or not any(_contains(region, box["coordinate"]) for region in regions)
    ]
    # Unordered boxes already sit at their reading position in Paddle's list.
    ranked = iter(
        sorted(
            (box for box in boxes if box.get("order") is not None),
            key=lambda box: box["order"],
        )
    )
    ordered = [next(ranked) if box.get("order") is not None else box for box in boxes]
    return _normalized(
        (
            (
                box["label"],
                box["coordinate"],
                box.get("polygon_points") or box.get("quad"),
            )
            for box in ordered
        ),
        width,
        height,
    )


class _DetectorStream:
    def __init__(self, runner: DetectorVlmRunner) -> None:
        self._runner = runner
        self._system_prompt, self._prompts = _resolve_prompts(runner.profile)
        self._detector_pool = ThreadPoolExecutor(max_workers=1)
        self._recognizers = ThreadPoolExecutor(
            max_workers=max(1, runner.config.layout_batch_size * 2)
        )
        self._crops = ThreadPoolExecutor(max_workers=runner.config.crop_batch_size)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._detector_pool.shutdown(wait=True)
        self._recognizers.shutdown(wait=True)
        self._crops.shutdown(wait=True)

    def submit_batch(
        self,
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
        *,
        preflights: Sequence[PdfPreflightProfile | None] | None = None,
        text_layers: Sequence[VerticalOcr | None] | None = None,
    ) -> list[Future[list[VlmBlock]]]:
        if not pages:
            return []
        preflight_list = list(preflights or [None] * len(pages))
        layer_list = list(text_layers or [None] * len(pages))
        rgb_images: list[Image.Image] = []
        sizes: list[tuple[float, float]] = []
        for image, size in pages:
            if any(not math.isfinite(edge) or edge <= 0 for edge in size):
                raise ValueError("Page dimensions must be finite and positive")
            rgb_images.append(ensure_rgb(image))
            sizes.append(size)

        page_futures: list[Future[list[VlmBlock]]] = [Future() for _ in pages]

        def finish_page(
            target: Future[list[VlmBlock]],
            rgb: Image.Image,
            blocks: list[LayoutBlock],
            size: tuple[float, float],
            preflight: PdfPreflightProfile | None,
            text_layer: VerticalOcr | None,
            correction: PageCorrection | None,
        ) -> None:
            if not target.set_running_or_notify_cancel():
                return
            try:
                deadline = monotonic() + self._runner.config.page_timeout_sec
                result = self._runner._recognize_all(
                    rgb,
                    blocks,
                    size,
                    preflight,
                    text_layer,
                    self._system_prompt,
                    self._prompts,
                    deadline,
                    self._crops,
                    correction,
                )
            except BaseException as error:  # noqa: BLE001
                target.set_exception(error)
            else:
                target.set_result(result)

        def run_detect() -> None:
            try:
                detected = self._runner._detect_batch_with_meta(
                    rgb_images, len(rgb_images)
                )
            except BaseException as error:  # noqa: BLE001
                for target in page_futures:
                    if target.set_running_or_notify_cancel():
                        target.set_exception(error)
                return
            for target, rgb, size, preflight, layer, (blocks, warp_params) in zip(
                page_futures,
                rgb_images,
                sizes,
                preflight_list,
                layer_list,
                detected,
                strict=True,
            ):
                if not blocks and preflight is not None:
                    if target.set_running_or_notify_cancel():
                        target.set_exception(
                            VlmError("Layout detector returned no valid blocks")
                        )
                    continue
                correction = self._runner._page_correction(rgb, warp_params, preflight)
                self._recognizers.submit(
                    finish_page,
                    target,
                    rgb,
                    blocks,
                    size,
                    preflight,
                    layer,
                    correction,
                )

        self._detector_pool.submit(run_detect)
        return page_futures


class DetectorVlmRunner(BaseVlmRunner):
    def __init__(
        self,
        profile: VlmProfile,
        config: VlmConfig,
        *,
        detector: LayoutDetector | None = None,
        client: httpx.Client | None = None,
        vertical_ocr: VerticalOcr | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        super().__init__(
            profile,
            config,
            client=client,
            vertical_ocr=vertical_ocr,
            sleep_fn=sleep_fn,
        )
        self._detector = detector
        self._detector_lock = threading.Lock()

    def _ensure_detector(self) -> LayoutDetector:
        if self._detector is None:
            name = self.profile.layout.detector or ""
            threshold = self.profile.layout.threshold
            if name in {"heron", "heron-onnx"}:
                self._detector = _heron_detector(name, threshold)
            elif name.startswith("PP-DocLayout"):
                self._detector = _paddle_detector(
                    name, threshold, self.profile.layout.detector_options
                )
            else:
                raise VlmError(
                    f"Detector '{name}' requires passing a LayoutDetector to create_vlm_runner()"
                )
        return self._detector

    def _detect_with_meta(
        self, image: Image.Image
    ) -> tuple[list[LayoutBlock], Sequence[float] | None]:
        with self._detector_lock:
            detector = self._ensure_detector()
            if hasattr(detector, "detect_with_meta"):
                return detector.detect_with_meta(image)
            return list(detector(image)), None

    def _detect(self, image: Image.Image) -> list[LayoutBlock]:
        return self._detect_with_meta(image)[0]

    def _detect_batch_with_meta(
        self, images: Sequence[Image.Image], batch_size: int
    ) -> list[tuple[list[LayoutBlock], Sequence[float] | None]]:
        with self._detector_lock:
            detector = self._ensure_detector()
            if hasattr(detector, "detect_batch_with_meta"):
                return detector.detect_batch_with_meta(images, batch_size)
            if hasattr(detector, "detect_batch"):
                return [(blocks, None) for blocks in detector.detect_batch(images, batch_size)]
            return [(list(detector(image)), None) for image in images]

    def _detect_batch(
        self, images: Sequence[Image.Image], batch_size: int
    ) -> list[list[LayoutBlock]]:
        return [blocks for blocks, _ in self._detect_batch_with_meta(images, batch_size)]

    def _page_correction(
        self,
        image: Image.Image,
        warp_params: Sequence[float] | None,
        preflight: PdfPreflightProfile | None,
    ) -> PageCorrection | None:
        if not self.profile.media.rectify_pages or not warp_params:
            return None
        if preflight is not None and preflight.kind != "raster":
            return None
        return plan_page_correction(image.width, image.height, warp_params)

    def _parse_page(
        self,
        image: Image.Image,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        executor: ThreadPoolExecutor,
    ) -> list[VlmBlock]:
        if any(not math.isfinite(edge) or edge <= 0 for edge in page_size):
            raise ValueError("Page dimensions must be finite and positive")
        system_prompt, prompts = _resolve_prompts(self.profile)
        deadline = monotonic() + self.config.page_timeout_sec
        image = ensure_rgb(image)
        blocks, warp_params = self._detect_with_meta(image)
        if not blocks and preflight is not None:
            raise VlmError("Layout detector returned no valid blocks")
        correction = self._page_correction(image, warp_params, preflight)
        return self._recognize_all(
            image,
            blocks,
            page_size,
            preflight,
            text_layer,
            system_prompt,
            prompts,
            deadline,
            executor,
            correction,
        )

    def open_stream(self) -> _DetectorStream:
        return _DetectorStream(self)

    # Stream batched layout detection into concurrent VLM crop recognition without batch barriers.
    def parse_page_images(
        self,
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
        *,
        preflights: Sequence[PdfPreflightProfile | None] | None = None,
        text_layers: Sequence[VerticalOcr | None] | None = None,
    ) -> list[list[VlmBlock] | VlmError]:
        if not pages:
            return []
        detect_batch = max(1, min(self.config.layout_batch_size, 8))
        preflight_list = preflights or [None] * len(pages)
        layer_list = text_layers or [None] * len(pages)
        futures: list[Future[list[VlmBlock]]] = []
        with self.open_stream() as stream:
            for start in range(0, len(pages), detect_batch):
                end = start + detect_batch
                futures.extend(
                    stream.submit_batch(
                        pages[start:end],
                        preflights=preflight_list[start:end],
                        text_layers=layer_list[start:end],
                    )
                )
            results: list[list[VlmBlock] | VlmError] = []
            for future in futures:
                try:
                    results.append(future.result())
                except VlmError as error:
                    results.append(error)
            return results


def create_vlm_runner(
    profile: str | Path | VlmProfile | VlmConfig | None = DEFAULT_VLM_PROFILE,
    config: VlmConfig | str | None = None,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
    vertical_ocr: VerticalOcr | None = None,
    detector: LayoutDetector | None = None,
    sleep_fn: SleepFn | None = None,
) -> VlmPageRunner:
    if config is None:
        if isinstance(profile, VlmConfig):
            config, profile = profile, DEFAULT_VLM_PROFILE
        else:
            raise TypeError("create_vlm_runner() requires a VlmConfig or base URL")
    loaded = load_profile(DEFAULT_VLM_PROFILE if profile is None else profile)
    if isinstance(config, str):
        resolved_config = VlmConfig(config, model=loaded.model, api_key=api_key)
    else:
        resolved_config = config

    if loaded.driver == "vlm_two_step":
        return TwoStepVlmRunner(
            loaded,
            resolved_config,
            client=client,
            vertical_ocr=vertical_ocr,
            sleep_fn=sleep_fn,
        )
    if loaded.driver == "single_pass":
        return SinglePassVlmRunner(
            loaded,
            resolved_config,
            client=client,
            vertical_ocr=vertical_ocr,
            sleep_fn=sleep_fn,
        )
    if loaded.driver == "detector_then_vlm":
        return DetectorVlmRunner(
            loaded,
            resolved_config,
            detector=detector,
            client=client,
            vertical_ocr=vertical_ocr,
            sleep_fn=sleep_fn,
        )
    raise ValueError(f"Unsupported VLM driver: {loaded.driver}")
