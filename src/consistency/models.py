from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.models.ir import FindingEvidence, NormalizedValue


@dataclass
class ExtractedFact:
    """L1/L2 output: a single grounded fact normalized to canonical units."""

    fact_id: str
    file: str
    entity: str
    attribute: str
    kind: Literal["numeric", "label", "chart_ref"]
    raw_value: str
    normalized: NormalizedValue
    canonical_value: float | str
    canonical_unit: str | None
    evidence: FindingEvidence
    deprecated: bool = False

