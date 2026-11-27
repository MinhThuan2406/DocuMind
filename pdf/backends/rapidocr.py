from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from PIL import Image

from ..models import BBox
from ..ocr.types import OcrLine


_LANG_ALIASES = {
    "ja": "japan",
    "jp": "japan",
    "jpn": "japan",
    "japanese": "japan",
    "zh": "ch",
    "zh-cn": "ch",
    "zh_cn": "ch",
    "zh-tw": "chinese_cht",
    "zh_tw": "chinese_cht",
}


def _normalize_ocr_lang(lang: str | None) -> str | None:
    if lang is None:
        return None
    norm = str(lang).strip().lower()
    if not norm:
        return None
    return _LANG_ALIASES.get(norm, norm)


def _normalize_model_size(model_size: str | None) -> str | None:
    if model_size is None:
        return None
    norm = str(model_size).strip().lower()
    if not norm:
        return None
    if norm not in ("tiny", "small", "medium", "mobile", "server"):
        raise ValueError(f"unsupported RapidOCR model_size: {model_size!r}")
    return norm


class RapidOcrRecognizer:
    # Lazy wrapper around rapidocr.RapidOCR (ONNXRuntime CPU by default, optional Torch CUDA).
    def __init__(
        self,
        *,
        text_score: float = 0.5,
        engine: str = "onnxruntime",
        device: str = "cpu",
        lang: str | None = None,
        model_size: str | None = None,
    ) -> None:
        self.text_score = text_score
        self.engine = engine
        self.device = device
        self.lang = _normalize_ocr_lang(lang)
        self.model_size = _normalize_model_size(model_size)
        self._reader: Any = None

    def ensure_loaded(self) -> bool:
        if self._reader is not None:
            return False
        from rapidocr import EngineType, ModelType, RapidOCR

        params: dict[str, Any] = {
            "Global.text_score": self.text_score,
            "Global.log_level": "warning",
        }
        if self.lang is not None:
            params["Rec.lang_type"] = self.lang
        if self.model_size is not None:
            model_type = ModelType(self.model_size)
            params["Det.model_type"] = model_type
            params["Rec.model_type"] = model_type
        use_gpu = self.device in ("auto", "cuda", "gpu")
        if self.engine == "torch":
            params["Det.engine_type"] = EngineType.TORCH
            params["Cls.engine_type"] = EngineType.TORCH
            params["Rec.engine_type"] = EngineType.TORCH
            params["EngineConfig.torch.use_cuda"] = use_gpu
        elif self.engine == "onnxruntime":
            if use_gpu:
                import onnxruntime as ort

                try:
                    ort.preload_dlls()
                except Exception:
                    pass
                params["EngineConfig.onnxruntime.use_cuda"] = True
                params["EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search"] = "DEFAULT"
                params["EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy"] = "kSameAsRequested"
                params["Rec.rec_batch_num"] = 32
            raw_threads = os.environ.get("DOCUMIND_ORT_THREADS", "").strip()
            if raw_threads:
                try:
                    threads = int(raw_threads)
                except ValueError:
                    threads = 0
                if threads > 0:
                    params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
                    params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1

        self._reader = RapidOCR(params=params)
        return True

    def _run_array(self, image: Image.Image, offset: tuple[float, float] = (0.0, 0.0)) -> list[OcrLine]:
        import numpy as np

        self.ensure_loaded()
        rgb = image.convert("RGB")
        res = self._reader(np.asarray(rgb))
        if res is None or res.boxes is None or not res.txts:
            return []

        ox, oy = offset
        w, h = float(rgb.width), float(rgb.height)
        lines: list[OcrLine] = []
        for quad, txt, score in zip(res.boxes.tolist(), res.txts, res.scores):
            text = str(txt).strip()
            if not text:
                continue
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            x0 = min(max(min(xs), 0.0), w) + ox
            y0 = min(max(min(ys), 0.0), h) + oy
            x1 = min(max(max(xs), 0.0), w) + ox
            y1 = min(max(max(ys), 0.0), h) + oy
            if x1 > x0 and y1 > y0:
                lines.append(OcrLine(text=text, bbox=(x0, y0, x1, y1), confidence=round(float(score), 4)))
        return lines

    def recognize(self, image: Image.Image, regions: Sequence[BBox] | None = None) -> list[OcrLine]:
        if regions is None:
            return self._run_array(image)
        lines: list[OcrLine] = []
        iw, ih = image.size
        for region in regions:
            x0 = max(0, int(region[0]))
            y0 = max(0, int(region[1]))
            x1 = min(iw, int(round(region[2])))
            y1 = min(ih, int(round(region[3])))
            if x1 <= x0 or y1 <= y0:
                continue
            crop = image.crop((x0, y0, x1, y1))
            lines.extend(self._run_array(crop, offset=(float(x0), float(y0))))
        return lines
