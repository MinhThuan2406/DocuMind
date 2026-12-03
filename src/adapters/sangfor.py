from __future__ import annotations

import base64
import io
import json
import math
import re
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic, sleep
from typing import TYPE_CHECKING, Self

from PIL import Image

from pdf.models import BBox
from src.adapters.routing import PdfPreflightProfile, crop_is_vertical
from src.adapters.vlm_content import normalize_text

if TYPE_CHECKING:
    import httpx

_HTML_TAG = re.compile(r"<[^>]*>")
_REPEATED_TEXT = re.compile(r"(.{6,}?)\1{3,}")
_ROWS = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.IGNORECASE | re.DOTALL)
_OTSL_ROWS = re.compile(r".*?<nl>", re.DOTALL)
_BOX_TOKEN = re.compile(r"(?<=<\|box_start\|>)([^<]+)(?=<\|box_end\|>)")
_CONTAINER_LABELS = {"list", "equation_block", "image_block"}
_FORMULA_LABELS = {"equation", "interline_equation", "formula"}
_IMAGE_LABELS = {"image", "picture", "figure", "unknown"}
_LAYOUT_SIZE = (1036, 1036)


class VlmError(RuntimeError):
    pass


@dataclass(frozen=True)
class VlmConfig:
    base_url: str
    model: str = "Sangfor-OCR"
    api_key: str | None = None
    layout_batch_size: int = 4
    crop_batch_size: int = 8
    step1_timeout_sec: float = 30
    step2_crop_timeout_sec: float = 45
    page_timeout_sec: float = 120

    def __post_init__(self) -> None:
        if min(self.layout_batch_size, self.crop_batch_size) < 1:
            raise ValueError("VLM batch sizes must be positive")
        for timeout in (
            self.step1_timeout_sec,
            self.step2_crop_timeout_sec,
            self.page_timeout_sec,
        ):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("VLM timeouts must be finite and positive")


@dataclass(frozen=True)
class VlmBlock:
    label: str
    bbox: BBox
    text: str = ""
    confidence: float = 0.95
    source: str = "vlm_sangfor"
    warnings: tuple[str, ...] = ()
    merge_prev: bool = False


@dataclass(frozen=True)
class _LayoutBlock:
    label: str
    bbox: BBox
    angle: int = 0
    merge_prev: bool = False


@dataclass(frozen=True)
class _Completion:
    text: str
    finish_reason: str | None = None


type VerticalOcr = Callable[[Image.Image, BBox], str | None]


def _repeat_start(text: str, *, table: bool) -> int | None:
    lines = (
        (list(_ROWS.finditer(text)) or list(_OTSL_ROWS.finditer(text)))
        if table
        else list(re.finditer(r"[^\n]+", text))
    )
    previous = ""
    count = 0
    second = 0
    for line in lines:
        value = " ".join(line[0].split())
        if value and value == previous:
            count += 1
            if count == 2:
                second = line.start()
            if count == 5 and (not table or _HTML_TAG.sub("", value).strip()):
                return second
        else:
            previous, count = value, 1

    if table:
        regions = (m.span(1) for m in re.finditer(r">([^<>]+)<", text))
    else:
        regions = ((0, len(text)),)
    for start, end in regions:
        positions = [index for index in range(start, end) if not text[index].isspace()]
        compact = "".join(text[index] for index in positions)
        if match := _REPEATED_TEXT.search(compact):
            return positions[match.start() + len(match[1])]
    return None


def repetition_detected(
    text: str, finish_reason: str | None = None, *, table: bool = False
) -> bool:
    if finish_reason == "length" or _repeat_start(text, table=table) is not None:
        return True
    visible = _HTML_TAG.sub("", text) if table else text
    data = visible.encode()
    return len(visible) >= 160 and len(zlib.compress(data)) / len(data) < 0.22


def _clip_layout(
    label: str, bbox: Sequence[float], angle: int, merge_prev: bool = False
) -> _LayoutBlock | None:
    if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
        return None
    edges = [max(0.0, min(value, 1.0)) for value in bbox]
    x0, x1 = sorted(edges[::2])
    y0, y1 = sorted(edges[1::2])
    return (
        _LayoutBlock(label, (x0, y0, x1, y1), angle, merge_prev)
        if x0 < x1 and y0 < y1
        else None
    )


def _parse_layout(text: str) -> list[_LayoutBlock]:
    from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS, MinerUClientHelper

    if text.lstrip().startswith("["):
        try:
            records = json.loads(text)
            blocks = []
            for item in records:
                bbox = [float(value) for value in item["bbox"]]
                scale = 1000.0 if max(bbox) > 1.0 else 1.0
                block = _clip_layout(
                    item["type"].lower(),
                    [value / scale for value in bbox],
                    int(item.get("angle") or 0),
                    bool(item.get("merge_prev")),
                )
                if block:
                    blocks.append(block)
            return blocks
        except (TypeError, KeyError, ValueError, AttributeError) as error:
            raise VlmError("VLM returned malformed layout records") from error

    helper = MinerUClientHelper(
        backend="http-client",
        prompts=DEFAULT_PROMPTS,
        sampling_params={},
        layout_image_size=_LAYOUT_SIZE,
        min_image_edge=64,
        max_image_edge_ratio=50,
        simple_post_process=False,
        handle_equation_block=False,
        abandon_list=False,
        abandon_paratext=False,
        image_analysis=False,
        debug=False,
    )

    def clamp_box(match: re.Match[str]) -> str:
        raw = match[1].split()
        try:
            coords = [float(value) for value in raw]
        except ValueError:
            return match[1]
        if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
            return match[1]
        normalized = max(map(abs, coords)) <= 2 and any("." in value for value in raw)
        scale = 1000 if normalized else 1
        return " ".join(
            str(round(max(0, min(1000, value * scale)))) for value in coords
        )

    text = re.sub(
        r"(?<=<\|ref_start\|>)(?:interline_equation|isolated_equation|display_formula)(?=<\|ref_end\|>)",
        "equation",
        text,
    )
    blocks = []
    for item in helper.parse_layout_output(_BOX_TOKEN.sub(clamp_box, text)):
        block = _clip_layout(
            item.type, item.bbox, item.angle or 0, item.get("merge_prev", False)
        )
        if block:
            blocks.append(block)
    return blocks


def _pixel_crop(image: Image.Image, box: BBox, angle: int = 0) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = image.crop(
        (
            max(0, math.floor(x0 * image.width) - 4),
            max(0, math.floor(y0 * image.height) - 4),
            min(image.width, math.ceil(x1 * image.width) + 4),
            min(image.height, math.ceil(y1 * image.height) + 4),
        )
    )
    if angle:
        crop = crop.rotate(angle, expand=True)
    short = min(crop.size)
    if short < 48:
        crop = crop.resize(
            tuple(round(edge * 64 / short) for edge in crop.size),
            Image.Resampling.BICUBIC,
        )
    return crop


def _points(box: BBox, page_size: tuple[float, float]) -> BBox:
    width, height = page_size
    return tuple(
        min(round(value * edge, 2), edge)
        for value, edge in zip(box, (width, height) * 2, strict=True)
    )


def _rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGB", image.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


class SangforVlmRunner:
    def __init__(
        self,
        config: VlmConfig,
        *,
        client: httpx.Client | None = None,
        vertical_ocr: VerticalOcr | None = None,
    ) -> None:
        import httpx

        self.config = config
        self._client = client or httpx.Client(
            limits=httpx.Limits(
                max_connections=config.layout_batch_size + config.crop_batch_size
            )
        )
        self._owns_client = client is None
        self._vertical_ocr = vertical_ocr

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(
        self,
        endpoint: str,
        headers: dict[str, str],
        payload: dict,
        limit: float,
        deadline: float,
    ) -> httpx.Response:
        import httpx

        for delay in (0, 2, 5):
            if deadline - monotonic() <= delay:
                raise VlmError("VLM page timeout")
            if delay:
                sleep(delay)
            try:
                response = self._client.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=min(limit, max(0.001, deadline - monotonic())),
                )
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500 or delay == 5:
                    raise VlmError(
                        f"VLM returned HTTP {error.response.status_code}"
                    ) from error
            except httpx.TimeoutException as error:
                if delay == 5:
                    raise VlmError("VLM request timed out") from error
            except httpx.RequestError as error:
                if delay == 5:
                    raise VlmError("Could not connect to VLM") from error
        raise VlmError("VLM request failed")

    def _complete(
        self,
        image: Image.Image,
        prompt_key: str,
        *,
        deadline: float,
        penalty: float,
        max_tokens: int,
    ) -> _Completion:
        from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS
        from mineru_vl_utils.vlm_client import DEFAULT_SYSTEM_PROMPT

        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        limit = (
            self.config.page_timeout_sec
            if prompt_key == "[layout]" and max_tokens > 2048
            else self.config.step1_timeout_sec
            if prompt_key == "[layout]"
            else self.config.step2_crop_timeout_sec
        )
        base = self.config.base_url.rstrip("/")
        endpoint = (
            f"{base}/chat/completions"
            if base.endswith("/v1")
            else f"{base}/v1/chat/completions"
        )
        headers = (
            {"Authorization": f"Bearer {self.config.api_key}"}
            if self.config.api_key
            else {}
        )
        try:
            response = self._request(
                endpoint,
                headers,
                {
                    "model": self.config.model,
                    "messages": [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{encoded}"
                                    },
                                },
                                {"type": "text", "text": DEFAULT_PROMPTS[prompt_key]},
                            ],
                        },
                    ],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "repetition_penalty": penalty,
                    "max_tokens": max_tokens,
                    "skip_special_tokens": False,
                },
                limit,
                deadline,
            )
            choice = response.json()["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("completion content must be text")
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise VlmError(
                "VLM request failed or returned an invalid response"
            ) from error
        if monotonic() > deadline:
            raise VlmError("VLM page timeout")
        return _Completion(text, choice.get("finish_reason"))

    def _strip_columns(
        self, image: Image.Image, max_tokens: int, deadline: float
    ) -> str:
        width, height = image.size
        strip_width = max(1.0, height / 2.5)
        count = max(2, math.ceil(width / strip_width))
        texts = []
        for index in range(count - 1, -1, -1):
            crop = _pixel_crop(image, (index / count, 0.0, (index + 1) / count, 1.0))
            result = self._complete(
                crop,
                "[default]",
                deadline=deadline,
                penalty=1.15,
                max_tokens=max_tokens,
            )
            if not result.text.strip() or repetition_detected(
                result.text, result.finish_reason
            ):
                return ""
            texts.append(result.text)
        return normalize_text("\n".join(texts))

    def _recognize(
        self,
        image: Image.Image,
        layout: _LayoutBlock,
        page_size: tuple[float, float],
        preflight: PdfPreflightProfile | None,
        text_layer: VerticalOcr | None,
        deadline: float,
    ) -> VlmBlock:
        label, box = layout.label, layout.bbox
        points = _points(box, page_size)
        if label in _IMAGE_LABELS or label in _CONTAINER_LABELS:
            return VlmBlock(label, points)
        crop = _pixel_crop(image, box, layout.angle)
        area = (box[2] - box[0]) * (box[3] - box[1])
        if label == "table":
            prompt, max_tokens, initial = "table", 4096, 1.02
        elif label in _FORMULA_LABELS:
            prompt, max_tokens, initial = "equation", 1024, 1.0
        elif label == "chart":
            prompt, max_tokens, initial = (
                "chart",
                min(2048, max(256, math.ceil(area * 4096))),
                1.02,
            )
        else:
            prompt, max_tokens, initial = (
                "[default]",
                min(2048, max(256, math.ceil(area * 4096))),
                1.02,
            )

        completed = _Completion("")
        for index, penalty in enumerate((initial, 1.08, 1.15)):
            completed = self._complete(
                crop, prompt, deadline=deadline, penalty=penalty, max_tokens=max_tokens
            )
            if prompt == "equation" and completed.finish_reason != "length":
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

        warnings = []
        vertical = (
            preflight is not None and preflight.vertical_text_risk
        ) or crop_is_vertical(
            completed.text, points[2] - points[0], points[3] - points[1]
        )
        if vertical and prompt == "[default]":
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
            if text := self._strip_columns(crop, max_tokens, deadline):
                return VlmBlock(
                    label,
                    points,
                    text,
                    0.80,
                    warnings=tuple(warnings),
                    merge_prev=layout.merge_prev,
                )

        start = _repeat_start(completed.text, table=label == "table")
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
        deadline = monotonic() + self.config.page_timeout_sec
        image = _rgb(image)
        layout_image = image.resize(_LAYOUT_SIZE, Image.Resampling.BICUBIC)
        layout = self._complete(
            layout_image,
            "[layout]",
            deadline=deadline,
            penalty=1.0,
            max_tokens=2048,
        )
        if layout.finish_reason == "length":
            layout = self._complete(
                layout_image,
                "[layout]",
                deadline=deadline,
                penalty=1.0,
                max_tokens=6144,
            )
        blocks = _parse_layout(layout.text)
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
        futures = [
            executor.submit(
                self._recognize,
                image,
                block,
                page_size,
                preflight,
                text_layer,
                deadline,
            )
            for block in blocks
        ]
        try:
            return [future.result() for future in futures]
        finally:
            for future in futures:
                future.cancel()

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
    ) -> list[list[VlmBlock] | VlmError]:
        def parse(
            page: tuple[Image.Image, tuple[float, float]],
        ) -> list[VlmBlock] | VlmError:
            try:
                return self._parse_page(*page, None, None, crops)
            except VlmError as error:
                return error

        with (
            ThreadPoolExecutor(max_workers=self.config.crop_batch_size) as crops,
            ThreadPoolExecutor(max_workers=self.config.layout_batch_size) as layouts,
        ):
            return list(layouts.map(parse, pages))
