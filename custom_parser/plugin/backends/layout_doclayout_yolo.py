from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from ..core.layout_postprocess import clamp_and_rescale
from ..core.layout_types import LayoutItem

DOCLAYOUT_YOLO_REPO_ID = "juliozhao/DocLayout-YOLO"
DOCLAYOUT_YOLO_FILENAME = "universal/DocLayout-YOLO-universal.pt"
DOCLAYOUT_YOLO_REVISION = "main"
DOCLAYOUT_YOLO_IMAGE_SIZE = 1024
DOCLAYOUT_YOLO_CONFIDENCE = 0.2

_LABEL_MAP: dict[str, str] = {
    "text": "text",
    "title": "title",
    "header": "page_header",
    "footer": "page_footer",
    "page_number": "page_footer",
    "image": "picture",
    "image_caption": "caption",
    "image_footnote": "footnote",
    "image_block": "picture",
    "table": "table",
    "table_caption": "caption",
    "table_footnote": "footnote",
    "equation": "formula",
    "equation_block": "formula",
    "list": "list_item",
    "ref_text": "text",
    "aside_text": "text",
    "page_footnote": "footnote",
    "code": "code",
    "code_caption": "caption",
    "algorithm": "code",
    "phonetic": "text",
    "plain_text": "text",
    "figure": "picture",
    "picture": "picture",
    "figure_caption": "caption",
    "isolate_formula": "formula",
    "formula": "formula",
    "formula_caption": "caption",
}

_IGNORED_LABELS = frozenset({"abandon"})


def _normalize_label(name: object) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _resolve_torch_device(device: str) -> str:
    norm = device.strip().lower()
    if norm == "cpu":
        return "cpu"
    if norm in ("cuda", "gpu"):
        return "cuda:0"
    if norm.startswith("cuda:"):
        return norm
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _resolve_model_file(model_path: str | Path | None, repo_id: str, filename: str) -> str:
    if model_path is not None:
        return str(model_path)
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename)


class DocLayoutYoloDetector:
    full_page_table_coverage = True

    def __init__(
        self,
        *,
        device: str = "auto",
        score_threshold: float = DOCLAYOUT_YOLO_CONFIDENCE,
        image_size: int = DOCLAYOUT_YOLO_IMAGE_SIZE,
        repo_id: str = DOCLAYOUT_YOLO_REPO_ID,
        filename: str = DOCLAYOUT_YOLO_FILENAME,
        model_path: str | Path | None = None,
    ) -> None:
        self.device_name = device
        self.score_threshold = float(score_threshold)
        self.image_size = int(image_size)
        self.repo_id = repo_id
        self.filename = filename
        self.model_path = model_path
        self._model: Any = None
        self._resolved_device: str = "cpu"

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return False
        try:
            from ultralytics import YOLO
        except ImportError:
            try:
                from doclayout_yolo import YOLOv10 as YOLO  # type: ignore[import-not-found,no-redef]
            except ImportError as exc:
                raise ImportError("DocLayoutYoloDetector requires the `doclayout-yolo` package.") from exc

        model_file = _resolve_model_file(self.model_path, self.repo_id, self.filename)
        self._model = YOLO(model_file)
        self._resolved_device = _resolve_torch_device(self.device_name)
        return True

    def detect(self, image: Image.Image) -> list[LayoutItem]:
        self.ensure_loaded()
        rgb = image.convert("RGB")
        result = self._model.predict(
            rgb,
            imgsz=self.image_size,
            conf=self.score_threshold,
            device=self._resolved_device,
            verbose=False,
        )[0]
        names = getattr(result, "names", None) or getattr(self._model, "names", {})
        boxes = result.boxes.xyxy.cpu().tolist()
        class_ids = [int(v) for v in result.boxes.cls.cpu().tolist()]
        scores = [float(v) for v in result.boxes.conf.cpu().tolist()]

        raw_items: list[tuple[str, tuple[float, float, float, float], float]] = []
        for box, cid, score in zip(boxes, class_ids, scores):
            if float(score) < self.score_threshold:
                continue
            norm_name = _normalize_label(names.get(cid, ""))
            if norm_name in _IGNORED_LABELS:
                continue
            mapped = _LABEL_MAP.get(norm_name)
            if mapped is None:
                continue
            raw_items.append((mapped, (float(box[0]), float(box[1]), float(box[2]), float(box[3])), float(score)))

        size = (float(rgb.width), float(rgb.height))
        return clamp_and_rescale(raw_items, size, size)
