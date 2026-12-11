"""Post-processing structure pass: overlap dedup, unique-header promotion, multi-page tables, footnotes."""

from __future__ import annotations

from typing import Any

from backend.parsing.post_processing.structure.footnote import promote_footnotes
from backend.parsing.post_processing.structure.header import promote_unique_headers
from backend.parsing.post_processing.structure.overlap import dedup_figure_overlaps
from backend.parsing.post_processing.structure.table import merge_multipage_tables


def normalize_structure(
    blocks: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]] | None = None,
    *,
    merge_tables: bool = True,
) -> list[dict[str, Any]]:
    """Run structural normalization passes on Unified Schema blocks and renumber sequentially."""
    blocks = dedup_figure_overlaps(blocks)
    blocks = promote_unique_headers(blocks)
    if merge_tables:
        blocks = merge_multipage_tables(blocks, pages_meta=pages_meta)
    for idx, blk in enumerate(blocks, start=1):
        blk["order"] = idx
        blk["id"] = f"b_{idx:04d}"
    blocks = promote_footnotes(blocks, pages_meta=pages_meta)
    return blocks
