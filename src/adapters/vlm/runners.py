from __future__ import annotations

import math
import re
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, perf_counter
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
    LayoutEmptyError,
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
    formula_repeat_start,
    is_uniform_image,
    pixel_crop,
    plan_page_correction,
    recover_separator_text,
    repeat_start,
    repetition_detected,
    to_points,
)
from src.adapters.vlm.parsers import parse_layout, parse_page_output
from src.adapters.vlm.profile import DEFAULT_VLM_PROFILE, VlmProfile, load_profile
from src.adapters.vlm.refinements import refine_page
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


def _check_page_size(size: tuple[float, float]) -> None:
    if any(not math.isfinite(edge) or edge <= 0 for edge in size):
        raise ValueError("Page dimensions must be finite and positive")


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
        first = None
        formula_loop = None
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
            if prompt_key == "formula":
                formula_loop = formula_repeat_start(completed.text)
                if completed.finish_reason == "length" or formula_loop is not None:
                    index += 1
                    continue
                return VlmBlock(
                    label, points, completed.text, 0.95 if index == 0 else 0.80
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
            if first is None:
                first = completed
            index += 1

        if self.profile.media.recover_separators and index >= 2 and first is not None:
            recovered = recover_separator_text(label, first, completed)
            if recovered:
                return VlmBlock(
                    label,
                    points,
                    recovered,
                    0.80,
                    warnings=("vlm_separator_recovered",),
                    merge_prev=layout.merge_prev,
                )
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

        if prompt_key == "formula":
            start = formula_loop
            if start is not None:
                prefix = completed.text[:start]
                if (
                    prefix.count(r"\begin{") != prefix.count(r"\end{")
                    or prefix.count(r"\[") != prefix.count(r"\]")
                    or prefix.count("{") != prefix.count("}")
                ):
                    start = None
        else:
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
        results = []
        failure = None
        try:
            for future, block in zip(futures, blocks, strict=True):
                try:
                    result = future.result()
                except VlmError as error:
                    failure = failure or error
                    result = VlmBlock(
                        _map_label(block.label, self.profile),
                        to_points(block.bbox, page_size),
                        confidence=0.0,
                        warnings=(error.code,),
                    )
                results.append(replace(result, angle=block.angle))
        finally:
            for future in futures:
                future.cancel()
            wait(futures)
        if failure and not any(b.text.strip() for b in results):
            raise failure
        media = self.profile.media
        auxiliary = {}
        if media.recover_table_text:
            results = self._recover_table_text(
                image,
                blocks,
                results,
                system_prompt,
                prompts,
                deadline,
                executor,
                correction,
                auxiliary if media.reconcile_table_ocr else None,
            )
        if (
            media.recover_table_grid
            or auxiliary
            or media.inline_math
            or media.refine_order
        ):
            inline = {
                to_points(b.bbox, page_size)
                for b in blocks
                if b.label == "inline_formula"
            }
            return refine_page(results, inline, image, page_size, auxiliary, media)
        return results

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
        auxiliary: dict[tuple[float, ...], str] | None = None,
    ) -> list[VlmBlock]:
        body = [b for b in blocks if b.label not in _NON_TEXT and b.confidence > 0]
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
                pixel_crop(
                    image, layout.bbox, layout.angle, layout.polygon, correction
                ),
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
            and block.confidence > 0
            and _visible_chars(block.text) < limit * _area(block.bbox)
        }
        recovered = {}
        wait(pending.values())
        for index, future in pending.items():
            table = blocks[index]
            try:
                text = future.result()
            except VlmError as error:
                recovered[index] = replace(
                    table, warnings=(*table.warnings, error.code)
                )
                continue
            if auxiliary is not None and text:
                auxiliary[table.bbox] = text
            chars = _visible_chars(text)
            if chars >= limit * _area(table.bbox) and chars >= 2 * _visible_chars(
                table.text
            ):
                recovered[index] = VlmBlock(
                    "text", table.bbox, text, 0.80, angle=table.angle
                )
        regions = [b.bbox for b in recovered.values() if b.label == "text"]
        return [
            recovered.get(index, block)
            for index, block in enumerate(blocks)
            if index in recovered
            or block.confidence == 0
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
        _check_page_size(page_size)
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
            if layout.finish_reason == "length":
                raise VlmError("VLM layout exceeded its token budget")
            raise LayoutEmptyError("VLM returned no valid layout blocks")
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
        _check_page_size(page_size)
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
            if completed.finish_reason == "length":
                raise VlmError("VLM single-pass output exceeded its token budget")
            raise LayoutEmptyError("VLM returned no valid page blocks")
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
    boxes: Iterable[
        tuple[str, Sequence[float]]
        | tuple[str, Sequence[float], Sequence[Sequence[float]] | None]
    ],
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


type DetectedPage = tuple[list[LayoutBlock], Sequence[float] | None]


class _PaddleLayoutDetector:
    def __init__(self, name: str, threshold: float, options: dict[str, Any]) -> None:
        import numpy as np
        from paddleocr import LayoutDetection

        self._np = np
        self._model = LayoutDetection(model_name=name)
        self._threshold = threshold
        self._options = options

    def __call__(self, image: Image.Image) -> list[LayoutBlock]:
        return self.detect_pages([image])[0][0]

    def detect_pages(self, images: Sequence[Image.Image]) -> list[DetectedPage]:
        pages = self._predict(images)
        self._split_figures(images, pages)
        return [
            (
                _order_paddle_boxes(
                    data["boxes"], image.width, image.height, self._threshold
                ),
                data.get("warp_params"),
            )
            for image, data in zip(images, pages, strict=True)
        ]

    def _predict(self, images: Sequence[Image.Image]) -> list[dict]:
        bgrs = [self._np.asarray(image)[:, :, ::-1] for image in images]
        batch = {"batch_size": len(bgrs)} if len(bgrs) > 1 else {}
        results = self._model.predict(
            bgrs if len(bgrs) > 1 else bgrs[0],
            threshold=self._threshold,
            **batch,
            **self._options,
        )
        pages = [result.json.get("res", result.json) for result in results]
        for data in pages:
            data["boxes"] = _absorb_into_charts(data["boxes"])
        return pages

    # Detectors merge a table into a neighbouring figure; a confident table in a re-detected crop splits it.
    def _split_figures(
        self, images: Sequence[Image.Image], pages: Sequence[dict]
    ) -> None:
        jobs = []
        for image, data in zip(images, pages, strict=True):
            for box in data["boxes"]:
                x0, y0, x1, y1 = box["coordinate"]
                region = (
                    max(0, round(x0)),
                    max(0, round(y0)),
                    min(image.width, round(x1)),
                    min(image.height, round(y1)),
                )
                if (
                    box["label"] in _FIGURES
                    and _area(region) >= _FIGURE_SCAN_AREA * image.width * image.height
                ):
                    jobs.append((box, region, image.crop(region)))
        if not jobs:
            return
        crops = [crop for *_, crop in jobs]
        found = [
            inner
            for start in range(0, len(crops), len(images))
            for inner in self._predict(crops[start : start + len(images)])
        ]
        splits = {}
        for (box, region, _crop), inner in zip(jobs, found, strict=True):
            if any(
                item["label"] == "table"
                and item["score"] >= _NESTED_TABLE_SCORE
                and _area(item["coordinate"]) <= _NESTED_TABLE_SHARE * _area(region)
                for item in inner["boxes"]
            ):
                splits[id(box)] = _placed(inner["boxes"], region[:2], box.get("order"))
        for data in pages:
            data["boxes"] = [
                item for box in data["boxes"] for item in splits.get(id(box), [box])
            ]


_FIGURES = frozenset({"chart", "image"})
_FIGURE_SCAN_AREA = 0.1
_NESTED_TABLE_SCORE = 0.5
_NESTED_TABLE_SHARE = 0.8


# Charts absorb the boxes they contain, except a table detected more confidently, which is cut out.
def _absorb_into_charts(boxes: Sequence[dict]) -> list[dict]:
    charts = [box for box in boxes if box["label"] == "chart"]
    kept, cuts = [], []
    for box in boxes:
        hosts = [
            chart
            for chart in charts
            if chart is not box
            and _covered(box["coordinate"], chart["coordinate"]) >= 0.9
        ]
        if not hosts:
            kept.append(box)
        elif box["label"] == "table" and all(
            box["score"] > chart["score"] for chart in hosts
        ):
            kept.append(box)
            cuts.extend((chart, box["coordinate"]) for chart in hosts)
    for chart, (rx0, ry0, rx1, ry1) in cuts:
        x0, y0, x1, y1 = chart["coordinate"]
        if rx1 - rx0 >= 0.9 * (x1 - x0):
            y0, y1 = (ry1, y1) if ry0 + ry1 < y0 + y1 else (y0, ry0)
        elif ry1 - ry0 >= 0.9 * (y1 - y0):
            x0, x1 = (rx1, x1) if rx0 + rx1 < x0 + x1 else (x0, rx0)
        else:
            continue
        chart.update(coordinate=[x0, y0, x1, y1], polygon_points=None, quad=None)
    return kept


def _placed(
    boxes: Sequence[dict], origin: Sequence[int], order: float | None
) -> list[dict]:
    dx, dy = origin
    ranked = sorted(
        boxes, key=lambda box: (box.get("order") is None, box.get("order") or 0)
    )
    placed = []
    for rank, box in enumerate(ranked, 1):
        x0, y0, x1, y1 = box["coordinate"]
        moved = {
            **box,
            "coordinate": [x0 + dx, y0 + dy, x1 + dx, y1 + dy],
            "order": None if order is None else order + rank / (len(ranked) + 1),
        }
        for key in ("polygon_points", "quad"):
            if box.get(key) is not None:
                moved[key] = [[px + dx, py + dy] for px, py in box[key]]
        placed.append(moved)
    return placed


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


class _CropPool(ThreadPoolExecutor):
    def __init__(self, config: VlmConfig) -> None:
        super().__init__(max_workers=config.crop_batch_size, thread_name_prefix="crop")
        self._slots = threading.BoundedSemaphore(config.max_pending_crops)
        self._stats_lock = threading.Lock()
        self.pending = self.peak_pending = self.submitted = 0
        self.backpressure_seconds = 0.0

    def _release(self, _future=None):
        with self._stats_lock:
            self.pending -= 1
        self._slots.release()

    def submit(self, fn, /, *args, **kwargs):
        start = perf_counter()
        self._slots.acquire()
        with self._stats_lock:
            self.backpressure_seconds += perf_counter() - start
            self.pending += 1
            self.submitted += 1
            self.peak_pending = max(self.peak_pending, self.pending)
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._release()
            raise
        future.add_done_callback(self._release)
        return future


@dataclass
class _LayoutJob:
    image: Image.Image
    size: tuple[float, float]
    preflight: PdfPreflightProfile | None
    layer: VerticalOcr | None
    future: Future[list[VlmBlock]]
    queued_at: float
    owner: int


class DetectorStream:
    def __init__(
        self, runner: DetectorVlmRunner, *, batch_wait_ms: int | None = None
    ) -> None:
        self._runner = runner
        self._system_prompt, self._prompts = _resolve_prompts(runner.profile)
        self._detector_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="layout"
        )
        self._recognizers = ThreadPoolExecutor(
            max_workers=runner.config.layout_batch_size * 2
        )
        self._crops = _CropPool(runner.config)
        self._condition = threading.Condition()
        self._queues: OrderedDict[int, deque[_LayoutJob]] = OrderedDict()
        self._closed = False
        self._dispatching = False
        self._batch_wait = None if batch_wait_ms is None else batch_wait_ms / 1000
        self.batches = 0
        self.pages = 0
        self.detect_seconds = 0.0
        self.queue_seconds = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for pool in (self._detector_pool, self._recognizers, self._crops):
            pool.shutdown(wait=True)

    def submit_batch(
        self,
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
        *,
        preflights: Sequence[PdfPreflightProfile | None] | None = None,
        text_layers: Sequence[VerticalOcr | None] | None = None,
    ) -> list[Future[list[VlmBlock]]]:
        if not pages:
            return []
        jobs = []
        for (image, size), profile, layer in zip(
            pages,
            preflights or [None] * len(pages),
            text_layers or [None] * len(pages),
            strict=True,
        ):
            _check_page_size(size)
            jobs.append(
                _LayoutJob(
                    ensure_rgb(image),
                    size,
                    profile,
                    layer,
                    Future(),
                    perf_counter(),
                    threading.get_ident(),
                )
            )
        with self._condition:
            if self._closed:
                raise RuntimeError("Stream is closed")
            if self._batch_wait is None:
                self._detector_pool.submit(self._detect, jobs)
            else:
                if not self._dispatching:
                    self._detector_pool.submit(self._dispatch)
                    self._dispatching = True
                self._queues.setdefault(jobs[0].owner, deque()).extend(jobs)
                self._condition.notify()
        return [job.future for job in jobs]

    def _dispatch(self) -> None:
        limit = min(self._runner.config.layout_batch_size, 8)
        while True:
            with self._condition:
                if not self._queues:
                    self._dispatching = False
                    return
                oldest = min(q[0].queued_at for q in self._queues.values())
                self._condition.wait_for(
                    lambda: (
                        self._closed or sum(map(len, self._queues.values())) >= limit
                    ),
                    timeout=max(0, oldest + self._batch_wait - perf_counter()),
                )
                batch = []
                while self._queues and len(batch) < limit:
                    owner, queue = self._queues.popitem(last=False)
                    batch.append(queue.popleft())
                    if queue:
                        self._queues[owner] = queue
            self._detect(batch)

    def metrics(self) -> dict[str, int | float]:
        return {
            "layout_batches": self.batches,
            "layout_pages": self.pages,
            "layout_seconds": self.detect_seconds,
            "mean_layout_wait_s": self.queue_seconds / max(self.pages, 1),
            "crop_jobs": self._crops.submitted,
            "peak_pending_crops": self._crops.peak_pending,
            "crop_backpressure_s": self._crops.backpressure_seconds,
        }

    def _detect(self, jobs: list[_LayoutJob]) -> None:
        start = perf_counter()
        self.pages += len(jobs)
        self.queue_seconds += sum(start - job.queued_at for job in jobs)
        self._run_batch(jobs)

    def _run_batch(self, jobs: list[_LayoutJob]) -> None:
        self.batches += 1
        try:
            start = perf_counter()
            try:
                detected = self._runner._detect([job.image for job in jobs])
            finally:
                self.detect_seconds += perf_counter() - start
            if len(detected) != len(jobs):
                raise VlmError("Layout detector returned the wrong number of pages")
        except BaseException as error:  # noqa: BLE001
            groups = {}
            for job in jobs:
                groups.setdefault(job.owner, []).append(job)
            if len(groups) > 1 and isinstance(error, Exception):
                for group in groups.values():
                    self._run_batch(group)
            else:
                for job in jobs:
                    if job.future.set_running_or_notify_cancel():
                        job.future.set_exception(error)
            return
        for job, result in zip(jobs, detected, strict=True):
            if not job.future.set_running_or_notify_cancel():
                continue
            try:
                blocks, warp_params = result
                if not blocks and job.preflight is not None:
                    raise LayoutEmptyError("Layout detector returned no valid blocks")
                correction = self._runner._page_correction(
                    job.image, warp_params, job.preflight
                )
                self._recognizers.submit(self._finish, job, blocks, correction)
            except BaseException as error:  # noqa: BLE001
                job.future.set_exception(error)

    def _finish(
        self,
        job: _LayoutJob,
        blocks: list[LayoutBlock],
        correction: PageCorrection | None,
    ) -> None:
        try:
            result = self._runner._recognize_all(
                job.image,
                blocks,
                job.size,
                job.preflight,
                job.layer,
                self._system_prompt,
                self._prompts,
                monotonic() + self._runner.config.page_timeout_sec,
                self._crops,
                correction,
            )
        except BaseException as error:  # noqa: BLE001
            job.future.set_exception(error)
        else:
            job.future.set_result(result)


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
                self._detector = _PaddleLayoutDetector(
                    name, threshold, self.profile.layout.detector_options
                )
            else:
                raise VlmError(
                    f"Detector '{name}' requires passing a LayoutDetector to create_vlm_runner()"
                )
        return self._detector

    def _detect(self, images: Sequence[Image.Image]) -> list[DetectedPage]:
        with self._detector_lock:
            detector = self._ensure_detector()
            if isinstance(detector, _PaddleLayoutDetector):
                return detector.detect_pages(images)
            return [(list(detector(image)), None) for image in images]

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
        _check_page_size(page_size)
        system_prompt, prompts = _resolve_prompts(self.profile)
        deadline = monotonic() + self.config.page_timeout_sec
        image = ensure_rgb(image)
        [(blocks, warp_params)] = self._detect([image])
        if not blocks and preflight is not None:
            raise LayoutEmptyError("Layout detector returned no valid blocks")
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

    def open_stream(self, *, batch_wait_ms: int | None = None) -> DetectorStream:
        return DetectorStream(self, batch_wait_ms=batch_wait_ms)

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
