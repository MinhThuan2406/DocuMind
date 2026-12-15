from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_VLM_PROFILE = "paddleocr_vl_18"


class LayoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size: tuple[int, int] | None = None
    parser: str = "json"
    detector: str | None = None
    threshold: float = 0.3
    detector_options: dict[str, Any] = Field(default_factory=dict)
    max_tokens: int = 2048
    retry_max_tokens: int | None = None


class PromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: str | None = None
    system: str | None = None
    page: str | None = None
    layout: str | None = None
    text: str | None = None
    table: str | None = None
    formula: str | None = None
    chart: str | None = None
    seal: str | None = None
    image_first: bool = True


class DecodingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float | None = None
    formula_repetition_penalty: float | None = None
    retry_penalties: tuple[float, ...] = ()
    text_max_tokens: int = 4096
    table_max_tokens: int = 4096
    formula_max_tokens: int = 1024
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_format: Literal["html", "otsl", "latex", "auto"] = "auto"
    label_map: dict[str, str] = Field(default_factory=dict)


class MediaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drop_inline_glyphs: bool = False
    recover_table_text: bool = False
    recover_table_grid: bool = False
    reconcile_table_ocr: bool = False
    inline_math: bool = False
    refine_order: bool = False
    preserve_math_steps: bool = False
    detect_table_borders: bool = False
    recover_separators: bool = False
    recover_margin_text: bool = False
    order_numbered_pairs: bool = False
    recognize_charts: bool = True
    rectify_pages: bool = False
    skip_uniform_crops: bool = False
    image_format: Literal["png", "jpeg"] = "png"
    text_density: float = Field(default=0.5, gt=0)


class VlmProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    driver: Literal["vlm_two_step", "single_pass", "detector_then_vlm"]
    model: str
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    prompts: PromptConfig = Field(default_factory=PromptConfig)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_profile_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    if isinstance(name_or_path, str):
        stem = name_or_path.removesuffix(".yaml").removesuffix(".yml")
        for key in (stem, stem.replace("-", "_")):
            for ext in (".yaml", ".yml"):
                builtin = CONFIGS_DIR / f"{key}{ext}"
                if builtin.is_file():
                    return builtin
    raise FileNotFoundError(f"Unknown VLM profile: {name_or_path}")


def _load_raw(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Cyclic VLM profile extends: {resolved.name}")
    seen.add(resolved)
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"VLM profile must be a YAML mapping: {resolved.name}")
    parent_ref = data.pop("extends", None)
    if parent_ref is None:
        return data
    parent_path = resolved.parent / parent_ref
    if not parent_path.is_file():
        parent_path = _resolve_profile_path(parent_ref)
    return _deep_merge(_load_raw(parent_path, seen), data)


def list_profiles() -> list[str]:
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(path.stem for path in CONFIGS_DIR.glob("*.yaml"))


def load_profile(
    name_or_path: str | Path | VlmProfile = DEFAULT_VLM_PROFILE,
) -> VlmProfile:
    if isinstance(name_or_path, VlmProfile):
        return name_or_path
    path = _resolve_profile_path(name_or_path)
    return VlmProfile.model_validate(_load_raw(path, set()))
