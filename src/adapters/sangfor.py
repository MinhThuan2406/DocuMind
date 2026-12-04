from __future__ import annotations

from time import sleep
from typing import TYPE_CHECKING

from src.adapters.vlm.base import (
    CONTAINER_LABELS,
    VerticalOcr,
    VlmBlock,
    VlmConfig,
    VlmError,
    repetition_detected,
)
from src.adapters.vlm.profile import load_profile
from src.adapters.vlm.runners import TwoStepVlmRunner

if TYPE_CHECKING:
    import httpx


class SangforVlmRunner(TwoStepVlmRunner):
    def __init__(
        self,
        config: VlmConfig,
        *,
        client: httpx.Client | None = None,
        vertical_ocr: VerticalOcr | None = None,
    ) -> None:
        super().__init__(
            load_profile("sangfor_ocr"),
            config,
            client=client,
            vertical_ocr=vertical_ocr,
            sleep_fn=lambda delay: sleep(delay),
        )


__all__ = [
    "CONTAINER_LABELS",
    "SangforVlmRunner",
    "VerticalOcr",
    "VlmBlock",
    "VlmConfig",
    "VlmError",
    "repetition_detected",
]
