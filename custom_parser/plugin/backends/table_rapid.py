from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import nullcontext
from html.parser import HTMLParser
from typing import Any

import numpy as np
from PIL import Image

from ..core.models import BBox, ExtractedTable, TableCell
from ..core.rss import peak_rss_mb
from .base import RunStats
from .table_tatr import _sort_cell_tokens

_DEFAULT_RAPID_TABLE_CONF = 0.95


class _HtmlCellTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._depth = 0
        self._parts: list[str] = []
        self.cells: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"td", "th"}:
            if self._depth == 0:
                self._parts = []
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() not in {"td", "th"} or self._depth == 0:
            return
        self._depth -= 1
        if self._depth == 0:
            self.cells.append(" ".join("".join(self._parts).split()))
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._depth > 0:
            self._parts.append(data)


def _extract_html_cell_texts(raw_html: str | None) -> list[str]:
    if not raw_html:
        return []
    parser = _HtmlCellTextParser()
    parser.feed(raw_html)
    parser.close()
    return parser.cells


def _box_bounds(box: Sequence[float]) -> tuple[float, float, float, float]:
    vals = [float(v) for v in box]
    if len(vals) == 4:
        return vals[0], vals[1], vals[2], vals[3]
    if len(vals) == 8:
        return min(vals[0::2]), min(vals[1::2]), max(vals[0::2]), max(vals[1::2])
    raise ValueError("RapidTable cell bbox must contain 4 or 8 values")


def _patch_onnx_provider_gpu_id() -> None:
    try:
        from rapid_table.inference_engine.onnxruntime.provider_config import ProviderConfig
    except Exception:
        return
    if getattr(ProviderConfig, "_documind_gpu_id_patched", False):
        return
    orig_get_ep_list = ProviderConfig.get_ep_list

    def _patched_get_ep_list(cfg_self: Any) -> list[Any]:
        out: list[Any] = []
        for item in orig_get_ep_list(cfg_self):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
                opts = dict(item[1])
                if "gpu_id" in opts:
                    opts.setdefault("device_id", opts.pop("gpu_id"))
                out.append((item[0], opts))
            else:
                out.append(item)
        return out

    ProviderConfig.get_ep_list = _patched_get_ep_list  # type: ignore[method-assign]
    ProviderConfig._documind_gpu_id_patched = True  # type: ignore[attr-defined]


def _resolve_engine_cfg(model_type: str, device: str) -> dict[str, Any]:
    norm = device.strip().lower()
    use_gpu = norm in ("auto", "cuda", "gpu") or norm.startswith("cuda:")
    if norm == "auto":
        try:
            import torch

            use_gpu = bool(torch.cuda.is_available())
        except Exception:
            use_gpu = False
    if not use_gpu:
        return {"use_cuda": False}
    if model_type == "unitable":
        return {"use_cuda": True, "gpu_id": 0}
    return {
        "use_cuda": True,
        "cuda_ep_cfg": {
            "gpu_mem_limit": 8 * 1024 * 1024 * 1024,
            "arena_extend_strategy": "kSameAsRequested",
        },
    }


def rapid_output_to_table(
    cell_bboxes: Sequence[Sequence[float]],
    logic_points: Sequence[Sequence[int]],
    crop_size: tuple[int, int],
    table_bbox_pt: BBox,
    tokens: Sequence[tuple[str, BBox]] = (),
    fallback_texts: Sequence[str] | None = None,
    *,
    source: str = "unitable",
) -> ExtractedTable:
    cw, ch = crop_size
    if cw <= 0 or ch <= 0 or len(cell_bboxes) == 0 or len(cell_bboxes) != len(logic_points):
        return ExtractedTable(
            bbox=table_bbox_pt,
            num_rows=0,
            num_cols=0,
            cells=(),
            source=source,
            confidence=0.0,
        )

    sx = (table_bbox_pt[2] - table_bbox_pt[0]) / float(cw)
    sy = (table_bbox_pt[3] - table_bbox_pt[1]) / float(ch)
    fallbacks = list(fallback_texts or ())
    clean_tokens = [(txt.strip(), tb) for txt, tb in tokens if txt and txt.strip()]

    cells: list[TableCell] = []
    num_rows = 0
    num_cols = 0
    for idx, (raw_box, logic) in enumerate(zip(cell_bboxes, logic_points)):
        if len(logic) != 4:
            continue
        r0, r1, c0, c1 = (int(v) for v in logic)
        if r0 < 0 or c0 < 0 or r1 < r0 or c1 < c0:
            continue
        bl, bt, br, bb = _box_bounds(raw_box)
        if br <= bl or bb <= bt:
            cell_box: BBox | None = None
        else:
            cell_box = (
                round(table_bbox_pt[0] + bl * sx, 3),
                round(table_bbox_pt[1] + bt * sy, 3),
                round(table_bbox_pt[0] + br * sx, 3),
                round(table_bbox_pt[1] + bb * sy, 3),
            )

        matched: list[tuple[str, BBox]] = []
        if cell_box is not None and clean_tokens:
            for txt, tb in clean_tokens:
                cx = (tb[0] + tb[2]) * 0.5
                cy = (tb[1] + tb[3]) * 0.5
                if cell_box[0] <= cx <= cell_box[2] and cell_box[1] <= cy <= cell_box[3]:
                    matched.append((txt, tb))

        if matched:
            text = _sort_cell_tokens(matched)
        elif idx < len(fallbacks):
            text = str(fallbacks[idx]).strip()
        else:
            text = ""

        num_rows = max(num_rows, r1 + 1)
        num_cols = max(num_cols, c1 + 1)
        cells.append(
            TableCell(
                row=r0,
                col=c0,
                rowspan=r1 - r0 + 1,
                colspan=c1 - c0 + 1,
                text=text,
                bbox=cell_box,
                is_header=False,
                confidence=_DEFAULT_RAPID_TABLE_CONF,
            )
        )

    if num_rows == 0 or num_cols == 0 or not cells:
        return ExtractedTable(
            bbox=table_bbox_pt,
            num_rows=0,
            num_cols=0,
            cells=(),
            source=source,
            confidence=0.0,
        )

    cells.sort(key=lambda c: (c.row, c.col))
    return ExtractedTable(
        bbox=table_bbox_pt,
        num_rows=num_rows,
        num_cols=num_cols,
        cells=tuple(cells),
        source=source,
        confidence=_DEFAULT_RAPID_TABLE_CONF,
    )


class RapidTableExtractor:
    def __init__(
        self,
        *,
        model_type: str = "unitable",
        device: str = "auto",
        model_path: str | None = None,
        use_ocr: bool = False,
    ) -> None:
        self.model_type = model_type.strip().lower()
        self.device_name = device
        self.model_path = model_path
        self.use_ocr = bool(use_ocr)
        self.name = self.model_type
        self._engine: Any = None
        self.last_stats: RunStats | None = None

    def ensure_loaded(self) -> bool:
        if self._engine is not None:
            return False
        try:
            from rapid_table import EngineType, ModelType, RapidTable, RapidTableInput
        except ImportError as exc:
            raise ImportError("RapidTableExtractor requires the `rapid-table` package.") from exc

        _patch_onnx_provider_gpu_id()
        model_map = {
            "unitable": ModelType.UNITABLE,
            "slanet_plus": ModelType.SLANETPLUS,
        }
        if self.model_type not in model_map:
            raise ValueError(f"unsupported rapid-table model_type: {self.model_type!r}")
        engine_type = EngineType.TORCH if self.model_type == "unitable" else EngineType.ONNXRUNTIME
        cfg = RapidTableInput(
            model_type=model_map[self.model_type],
            engine_type=engine_type,
            model_dir_or_path=self.model_path,
            use_ocr=self.use_ocr,
            engine_cfg=_resolve_engine_cfg(self.model_type, self.device_name),
        )
        self._engine = RapidTable(cfg)
        return True

    def extract(
        self,
        image: Image.Image,
        table_bbox_pt: BBox,
        tokens: Sequence[tuple[str, BBox]] = (),
    ) -> ExtractedTable:
        t_load0 = time.perf_counter()
        loaded = self.ensure_loaded()
        load_sec = time.perf_counter() - t_load0 if loaded else 0.0

        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        try:
            import torch

            grad_ctx = torch.no_grad()
        except ImportError:
            grad_ctx = nullcontext()

        with grad_ctx:
            output = self._engine(np.asarray(rgb))

        raw_boxes = getattr(output, "cell_bboxes", None)
        raw_logic = getattr(output, "logic_points", None)
        raw_htmls = getattr(output, "pred_htmls", None)
        cell_bboxes = raw_boxes[0] if raw_boxes is not None and len(raw_boxes) > 0 else ()
        logic_points = raw_logic[0] if raw_logic is not None and len(raw_logic) > 0 else ()
        raw_html = raw_htmls[0] if raw_htmls is not None and len(raw_htmls) > 0 else None
        table = rapid_output_to_table(
            cell_bboxes,
            logic_points,
            rgb.size,
            table_bbox_pt,
            tokens,
            _extract_html_cell_texts(raw_html),
            source=self.model_type,
        )
        self.last_stats = RunStats(
            load_sec=round(load_sec, 4),
            infer_sec=round(time.perf_counter() - t0, 4),
            pages=1,
            peak_rss_mb=peak_rss_mb(),
            in_process=True,
        )
        return table
