from __future__ import annotations

import base64
import io
import math
import re
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from time import sleep as _default_sleep
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, runtime_checkable

from PIL import Image, ImageDraw

from pdf.models import BBox
from src.adapters.routing import PdfPreflightProfile

if TYPE_CHECKING:
    import httpx

_HTML_TAG = re.compile(r"<[^>]*>")
_REPEATED_TEXT = re.compile(r"(.{6,}?)\1{3,}")
_ROWS = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.IGNORECASE | re.DOTALL)
_OTSL_ROWS = re.compile(r".*?<nl\s*/?>", re.DOTALL)

CONTAINER_LABELS = {"list", "equation_block", "image_block"}
FORMULA_LABELS = {"equation", "interline_equation", "formula"}
IMAGE_LABELS = {"image", "picture", "figure", "unknown"}


class VlmError(RuntimeError):
    code = "vlm_error"


class LayoutEmptyError(VlmError):
    code = "layout_empty"


class VlmTimeoutError(VlmError):
    code = "vlm_timeout"


@dataclass(frozen=True)
class VlmConfig:
    base_url: str
    model: str | None = None
    api_key: str | None = None
    layout_batch_size: int = 4
    crop_batch_size: int = 16
    step1_timeout_sec: float = 30
    step2_crop_timeout_sec: float = 45
    page_timeout_sec: float = 120
    image_format: Literal["png", "jpeg"] | None = None
    jpeg_quality: int = 95
    max_pending_crops: int = 128
    max_connections: int | None = None

    def __post_init__(self) -> None:
        if self.max_pending_crops < 1 or (
            self.max_connections is not None and self.max_connections < 1
        ):
            raise ValueError("VLM concurrency limits must be positive")
        if min(self.layout_batch_size, self.crop_batch_size) < 1:
            raise ValueError("VLM batch sizes must be positive")
        if self.image_format not in (None, "png", "jpeg"):
            raise ValueError("VLM image_format must be 'png' or 'jpeg'")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError("VLM jpeg_quality must be between 1 and 100")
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
    source: str = "vlm"
    warnings: tuple[str, ...] = ()
    merge_prev: bool = False
    angle: int = 0


@dataclass(frozen=True)
class LayoutBlock:
    label: str
    bbox: BBox
    angle: int = 0
    merge_prev: bool = False
    polygon: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None = None


type VerticalOcr = Callable[[Image.Image, BBox], str | None]
# Returns normalized blocks already in reading order.
type LayoutDetector = Callable[[Image.Image], Sequence[LayoutBlock]]
type SleepFn = Callable[[float], None]


@runtime_checkable
class VlmPageRunner(Protocol):
    @property
    def parser_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def parse_page_image(
        self,
        image: Image.Image,
        page_size_pt: tuple[float, float],
        preflight: PdfPreflightProfile | None = None,
        *,
        text_layer: VerticalOcr | None = None,
    ) -> list[VlmBlock]: ...

    def parse_page_images(
        self,
        pages: Sequence[tuple[Image.Image, tuple[float, float]]],
    ) -> list[list[VlmBlock] | VlmError]: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *_exc: object) -> None: ...


def formula_repeat_start(text: str) -> int | None:
    positions = [i for i, char in enumerate(text) if not char.isspace()]
    compact = "".join(text[i] for i in positions)
    for match in _REPEATED_TEXT.finditer(compact):
        unit = match[1]
        if re.fullmatch(r"(?:\\q{1,2}uad)+", unit):
            continue
        if "&" in unit or r"\\" in unit:
            continue
        if re.fullmatch(r"[()[\]{}|.]*\\(?:left|right)[()[\]{}|.]*", unit):
            continue
        return positions[match.start() + len(unit)]
    return None


def repeat_start(text: str, *, table: bool = False) -> int | None:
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


def recover_separator_text(
    label: str, first: Completion, last: Completion
) -> str | None:
    if (
        label not in {"algorithm", "content"}
        or first.finish_reason != "stop"
        or last.finish_reason != "stop"
    ):
        return None
    start = repeat_start(last.text)
    if start is None:
        return None
    if label == "algorithm":
        if first.text != last.text:
            return None
        rule = r"(?m)^[ \t]*\*{12,}[ \t]*$"
        restored = last.text
    else:
        rule = r"\.{4,}"
        restored = re.sub(rule, " ... ", last.text)
        if restored.count(" ... ") < 3:
            return None
        if (
            re.sub(rule, " ", first.text).split()
            != re.sub(rule, " ", last.text).split()
        ):
            return None
    if not any(m.start() <= start < m.end() for m in re.finditer(rule, last.text)):
        return None
    remainder = re.sub(rule, " ", last.text[start:])
    if not re.search(r"\w{3}", remainder) or repetition_detected(
        re.sub(rule, " ", last.text)
    ):
        return None
    return restored.strip()


def repetition_detected(
    text: str, finish_reason: str | None = None, *, table: bool = False
) -> bool:
    if finish_reason == "length" or repeat_start(text, table=table) is not None:
        return True
    visible = _HTML_TAG.sub("", text) if table else text
    data = visible.encode()
    return len(visible) >= 160 and len(zlib.compress(data)) / len(data) < 0.22


def _unit(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


def clip_layout(
    label: str,
    bbox: Sequence[float],
    angle: int = 0,
    merge_prev: bool = False,
    polygon: Sequence[Sequence[float]] | None = None,
) -> LayoutBlock | None:
    if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
        return None
    edges = [_unit(value) for value in bbox]
    x0, x1 = sorted(edges[::2])
    y0, y1 = sorted(edges[1::2])
    valid_polygon = (
        polygon is not None
        and len(polygon) >= 3
        and all(
            len(point) == 2 and all(math.isfinite(coord) for coord in point)
            for point in polygon
        )
    )
    clipped = tuple((_unit(x), _unit(y)) for x, y in polygon) if valid_polygon else None
    return (
        LayoutBlock(label, (x0, y0, x1, y1), angle, merge_prev, clipped)
        if x0 < x1 and y0 < y1
        else None
    )


type Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


@dataclass(frozen=True)
class PageCorrection:
    homography: Matrix3 | None = None
    rot90_k: int = 0


def _mat3_mul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )


def _mat3_inv(m: Matrix3) -> Matrix3 | None:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    return (
        (
            (e * i - f * h) * inv_det,
            (c * h - b * i) * inv_det,
            (b * f - c * e) * inv_det,
        ),
        (
            (f * g - d * i) * inv_det,
            (a * i - c * g) * inv_det,
            (c * d - a * f) * inv_det,
        ),
        (
            (d * h - e * g) * inv_det,
            (b * g - a * h) * inv_det,
            (a * e - b * d) * inv_det,
        ),
    )


def _project_point(h: Matrix3, x: float, y: float) -> tuple[float, float] | None:
    denom = h[2][0] * x + h[2][1] * y + h[2][2]
    if not math.isfinite(denom) or denom <= 1e-6:
        return None
    return (
        (h[0][0] * x + h[0][1] * y + h[0][2]) / denom,
        (h[1][0] * x + h[1][1] * y + h[1][2]) / denom,
    )


def plan_page_correction(
    width: int,
    height: int,
    warp_params: Sequence[float] | None,
    *,
    conf_thresh: float = 0.9,
    min_roll: float = 2.0,
    min_shear: float = 2.0,
    min_keystone: float = 2.0,
) -> PageCorrection | None:
    if not warp_params or len(warp_params) < 2 or width <= 0 or height <= 0:
        return None
    padded = [float(value) for value in list(warp_params)[:5]]
    padded.extend([0.0] * (5 - len(padded)))
    roll, conf, shear, kx, ky = padded
    if not all(math.isfinite(value) for value in (roll, conf, shear, kx, ky)):
        return None
    if conf < conf_thresh:
        return None

    turns = round(roll / 90.0)
    quadrant = turns % 4
    residual = roll - 90.0 * turns
    keystone = math.degrees(
        max(
            math.atan(abs(kx) * height / (2.0 * width)),
            math.atan(abs(ky) * width / (2.0 * height)),
        )
    )
    if abs(residual) >= min_roll or abs(shear) >= min_shear or keystone >= min_keystone:
        side = float(max(width, height))
        matrix: Matrix3 = (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
        if 0.0 < max(abs(kx), abs(ky)) <= 1.5:
            half = 0.5 * (abs(kx) + abs(ky))
            pkx, pky = kx, ky
            if 1.0 - half < 0.15 and half > 1e-12:
                scale = (1.0 - 0.15) / half
                pkx, pky = pkx * scale, pky * scale
            matrix = (
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (pkx / side, pky / side, 1.0),
            )
        if abs(roll) > 0.0:
            rad = math.radians(roll)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            rot: Matrix3 = (
                (cos_r, -sin_r, 0.0),
                (sin_r, cos_r, 0.0),
                (0.0, 0.0, 1.0),
            )
            matrix = _mat3_mul(rot, matrix)
        if abs(shear) > 0.0:
            tan_s = math.tan(math.radians(shear))
            sh: Matrix3 = (
                (1.0, tan_s, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            )
            matrix = _mat3_mul(sh, matrix)
        out_w, out_h = (height, width) if quadrant % 2 == 1 else (width, height)
        sq_in: Matrix3 = (
            (side / width, 0.0, 0.0),
            (0.0, side / height, 0.0),
            (0.0, 0.0, 1.0),
        )
        sq_out_inv: Matrix3 = (
            (out_w / side, 0.0, 0.0),
            (0.0, out_h / side, 0.0),
            (0.0, 0.0, 1.0),
        )
        ctr: Matrix3 = (
            (1.0, 0.0, -side / 2.0),
            (0.0, 1.0, -side / 2.0),
            (0.0, 0.0, 1.0),
        )
        ctr_inv: Matrix3 = (
            (1.0, 0.0, side / 2.0),
            (0.0, 1.0, side / 2.0),
            (0.0, 0.0, 1.0),
        )
        homography = _mat3_mul(
            sq_out_inv, _mat3_mul(ctr_inv, _mat3_mul(matrix, _mat3_mul(ctr, sq_in)))
        )
        return PageCorrection(homography=homography)
    if quadrant:
        return PageCorrection(rot90_k=(-quadrant) % 4)
    return None


def _mask_outside(
    crop: Image.Image, points: Sequence[tuple[float, float]]
) -> Image.Image:
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255, outline=255)
    if mask.getbbox() is None:
        return crop
    canvas = Image.new(crop.mode, crop.size, "white")
    canvas.paste(crop, mask=mask)
    return canvas


def _upscale_small(crop: Image.Image) -> Image.Image:
    short = min(crop.size)
    if short >= 48:
        return crop
    return crop.resize(
        tuple(round(edge * 64 / short) for edge in crop.size),
        Image.Resampling.BICUBIC,
    )


def _rectified_crop(
    image: Image.Image,
    box: BBox,
    polygon: Sequence[tuple[float, float]] | None,
    homography: Matrix3,
) -> Image.Image | None:
    x0, y0, x1, y1 = box
    width, height = image.size
    if polygon and len(polygon) >= 3:
        source_pts = [(px * width, py * height) for px, py in polygon]
    else:
        source_pts = [
            (x0 * width, y0 * height),
            (x1 * width, y0 * height),
            (x1 * width, y1 * height),
            (x0 * width, y1 * height),
        ]
    projected: list[tuple[float, float]] = []
    for px, py in source_pts:
        mapped = _project_point(homography, px, py)
        if mapped is None:
            return None
        projected.append(mapped)
    rx0 = math.floor(min(pt[0] for pt in projected))
    ry0 = math.floor(min(pt[1] for pt in projected))
    rx1 = math.ceil(max(pt[0] for pt in projected))
    ry1 = math.ceil(max(pt[1] for pt in projected))
    out_w, out_h = rx1 - rx0, ry1 - ry0
    if out_w < 1 or out_h < 1 or out_w > 4 * width or out_h > 4 * height:
        return None
    shift: Matrix3 = (
        (1.0, 0.0, float(-rx0)),
        (0.0, 1.0, float(-ry0)),
        (0.0, 0.0, 1.0),
    )
    inv = _mat3_inv(_mat3_mul(shift, homography))
    if inv is None or abs(inv[2][2]) < 1e-12:
        return None
    scale = inv[2][2]
    coeffs = tuple(value / scale for row in inv for value in row)[:8]
    crop = image.transform(
        (out_w, out_h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor="white",
    )
    if polygon and len(polygon) >= 3:
        crop = _mask_outside(crop, [(rx - rx0, ry - ry0) for rx, ry in projected])
    return crop


def pixel_crop(
    image: Image.Image,
    box: BBox,
    angle: int = 0,
    polygon: Sequence[tuple[float, float]] | None = None,
    correction: PageCorrection | None = None,
) -> Image.Image:
    crop: Image.Image | None = None
    if correction is not None and correction.homography is not None:
        crop = _rectified_crop(image, box, polygon, correction.homography)
    if crop is None:
        x0, y0, x1, y1 = box
        if polygon and len(polygon) >= 3:
            left = max(0, math.floor(x0 * image.width))
            top = max(0, math.floor(y0 * image.height))
            right = min(image.width, math.ceil(x1 * image.width))
            bottom = min(image.height, math.ceil(y1 * image.height))
            if right <= left:
                right = min(image.width, left + 1)
                left = max(0, right - 1)
            if bottom <= top:
                bottom = min(image.height, top + 1)
                top = max(0, bottom - 1)
            crop = _mask_outside(
                image.crop((left, top, right, bottom)),
                [
                    (px * image.width - left, py * image.height - top)
                    for px, py in polygon
                ],
            )
        else:
            crop = image.crop(
                (
                    max(0, math.floor(x0 * image.width) - 4),
                    max(0, math.floor(y0 * image.height) - 4),
                    min(image.width, math.ceil(x1 * image.width) + 4),
                    min(image.height, math.ceil(y1 * image.height) + 4),
                )
            )
        if correction is not None and correction.rot90_k % 4:
            crop = crop.rotate((correction.rot90_k % 4) * 90, expand=True)
    if angle:
        crop = crop.rotate(angle, expand=True)
    return _upscale_small(crop)


def to_points(box: BBox, page_size: tuple[float, float]) -> BBox:
    width, height = page_size
    return tuple(
        min(round(value * edge, 2), edge)
        for value, edge in zip(box, (width, height) * 2, strict=True)
    )


def is_uniform_image(image: Image.Image) -> bool:
    extrema = image.getextrema()
    if not extrema:
        return True
    if isinstance(extrema[0], tuple):
        return all(lo == hi for lo, hi in extrema)
    return extrema[0] == extrema[1]


def crop_margin(
    image: Image.Image, *, threshold: int = 200, pad: int = 2
) -> Image.Image:
    gray = image.convert("L")
    min_val, max_val = gray.getextrema()
    if min_val == max_val:
        return image
    span = max_val - min_val
    lut = [
        255 if int((value - min_val) * 255 / span) < threshold else 0
        for value in range(256)
    ]
    bbox = gray.point(lut).getbbox()
    if bbox is None:
        return image
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(image.width, bbox[2] + pad)
    bottom = min(image.height, bbox[3] + pad)
    if right - left <= 2 or bottom - top <= 2:
        return image
    return _upscale_small(image.crop((left, top, right, bottom)))


def ensure_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGB", image.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def encode_image_data_url(
    image: Image.Image,
    *,
    image_format: Literal["png", "jpeg"] = "png",
    jpeg_quality: int = 95,
) -> str:
    with io.BytesIO() as buffer:
        if image_format == "jpeg":
            ensure_rgb(image).save(
                buffer, format="JPEG", quality=jpeg_quality, subsampling=0
            )
        else:
            image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{image_format};base64,{encoded}"


class OpenAIVlmClient:
    def __init__(
        self,
        config: VlmConfig,
        *,
        client: httpx.Client | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        import httpx

        self.config = config
        self._client = client or httpx.Client(
            limits=httpx.Limits(
                max_connections=config.max_connections
                or config.layout_batch_size + config.crop_batch_size
            )
        )
        self._owns_client = client is None
        self._sleep = sleep_fn

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        return (
            f"{base}/chat/completions"
            if base.endswith("/v1")
            else f"{base}/v1/chat/completions"
        )

    def _headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.config.api_key}"}
            if self.config.api_key
            else {}
        )

    def _post(
        self,
        payload: dict[str, Any],
        limit: float,
        deadline: float,
    ) -> httpx.Response:
        import httpx

        endpoint = self._endpoint()
        headers = self._headers()
        wait = self._sleep or _default_sleep
        for delay in (0, 2, 5):
            if deadline - monotonic() <= delay:
                raise VlmTimeoutError("VLM page timeout")
            if delay:
                wait(delay)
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
                    raise VlmTimeoutError("VLM request timed out") from error
            except httpx.RequestError as error:
                if delay == 5:
                    raise VlmError("Could not connect to VLM") from error
        raise VlmError("VLM request failed")

    def complete_image(
        self,
        image: Image.Image,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_first: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float | None = None,
        max_tokens: int = 2048,
        extra_body: dict[str, Any] | None = None,
        image_format: Literal["png", "jpeg"] | None = None,
        limit: float,
        deadline: float,
    ) -> Completion:
        resolved_format = self.config.image_format or image_format or "png"
        image_part = {
            "type": "image_url",
            "image_url": {
                "url": encode_image_data_url(
                    image,
                    image_format=resolved_format,
                    jpeg_quality=self.config.jpeg_quality,
                )
            },
        }
        text_part = {"type": "text", "text": prompt}
        content = [image_part, text_part] if image_first else [text_part, image_part]
        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if extra_body:
            payload.update(extra_body)

        try:
            response = self._post(payload, limit, deadline)
            choice = response.json()["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("completion content must be text")
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise VlmError(
                "VLM request failed or returned an invalid response"
            ) from error
        if monotonic() > deadline:
            raise VlmTimeoutError("VLM page timeout")
        return Completion(text, choice.get("finish_reason"))
