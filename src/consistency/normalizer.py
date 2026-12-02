from __future__ import annotations

import re

from src.consistency.models import ExtractedFact
from src.models.ir import (
    FindingEvidence,
    NormalizedValue,
    Table,
    TableCell,
    UnifiedDocumentIR,
)

# Canonical unit conversion table -> (canonical_unit, multiplier)
_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "ms": ("ms", 1.0),
    "s": ("ms", 1000.0),
    "sec": ("ms", 1000.0),
    "secs": ("ms", 1000.0),
    "second": ("ms", 1000.0),
    "seconds": ("ms", 1000.0),
    "min": ("ms", 60_000.0),
    "mins": ("ms", 60_000.0),
    "minute": ("ms", 60_000.0),
    "minutes": ("ms", 60_000.0),
    "hr": ("ms", 3_600_000.0),
    "hrs": ("ms", 3_600_000.0),
    "hour": ("ms", 3_600_000.0),
    "hours": ("ms", 3_600_000.0),
    "mv": ("v", 0.001),
    "v": ("v", 1.0),
    "kv": ("v", 1000.0),
    "ma": ("a", 0.001),
    "a": ("a", 1.0),
    "w": ("w", 1.0),
    "kw": ("w", 1000.0),
    "mw": ("w", 1_000_000.0),
    "kb": ("mb", 1.0 / 1024.0),
    "mb": ("mb", 1.0),
    "gb": ("mb", 1024.0),
    "tb": ("mb", 1024.0 * 1024.0),
    "hz": ("hz", 1.0),
    "khz": ("hz", 1000.0),
    "mhz": ("hz", 1_000_000.0),
    "%": ("%", 1.0),
    "usd": ("usd", 1.0),
    "jpy": ("jpy", 1.0),
    "eur": ("eur", 1.0),
}

# Generic value column headers in 2-col or spec tables that map directly to the row entity
_GENERIC_VALUE_COLS = frozenset({
    "value",
    "val",
    "spec",
    "target",
    "threshold",
    "limit",
    "amount",
    "metric",
    "status",
    "rating",
    "setting",
    "col_1",
})

# Bilingual (EN/JP) & domain alias canonicalization
_BILINGUAL_ALIASES: dict[str, str] = {
    "発効日": "effective_date",
    "有効日": "effective_date",
    "稼働率": "uptime",
    "応答時間": "response_latency",
    "最大遅延": "max_latency",
    "供給電圧": "supply_voltage",
    "電源電圧": "supply_voltage",
    "リリース状態": "release_status",
    "承認状態": "release_status",
    "バッファメモリ": "buffer_memory",
}

_TOKEN_SYNONYMS: dict[str, str] = {
    "maximum": "max",
    "minimum": "min",
    "response": "latency",
    "delay": "latency",
    "volt": "voltage",
    "volts": "voltage",
    "mem": "memory",
    "ram": "memory",
    "state": "status",
}

_KV_LINE_RE = re.compile(
    r"^\s*([^\n:=]{2,48}?)\s*[:=：]\s*(.+?)\s*$"
)
_NUM_UNIT_RE = re.compile(
    r"(-?\d+(?:[.,]\d+)?)\s*(minutes?|mins?|min|ms|seconds?|secs?|s|hours?|hrs?|hr|mV|kV|V|mA|A|kW|MW|W|KB|MB|GB|TB|MHz|kHz|Hz|%|USD|JPY|EUR)(?![A-Za-z])",
    re.IGNORECASE,
)


def normalize_key(text: str) -> str:
    raw = text.strip()
    if raw in _BILINGUAL_ALIASES:
        return _BILINGUAL_ALIASES[raw]
    for jp, en in _BILINGUAL_ALIASES.items():
        if jp in raw:
            return en

    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if not cleaned:
        return ""
    tokens = [_TOKEN_SYNONYMS.get(t, t) for t in cleaned.split("_") if t]
    # Deduplicate adjacent identical tokens (e.g. latency_latency -> latency)
    deduped: list[str] = []
    for t in tokens:
        if not deduped or deduped[-1] != t:
            deduped.append(t)
    return "_".join(deduped)


def parse_numeric_unit(raw: str) -> tuple[float, str, float, str] | None:
    """Return (raw_val, raw_unit, canonical_val, canonical_unit) if matched."""
    m = _NUM_UNIT_RE.search(raw)
    if not m:
        return None
    try:
        raw_val = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    raw_unit = m.group(2).lower()
    canon_unit, scale = _UNIT_SCALE.get(raw_unit, (raw_unit, 1.0))
    return raw_val, raw_unit, raw_val * scale, canon_unit


def _col_letter(col_1based: int) -> str:
    n = max(1, col_1based)
    out = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def extract_facts(ir: UnifiedDocumentIR) -> list[ExtractedFact]:
    """L1 + L2: Extract and normalize grounded facts from a UnifiedDocumentIR."""
    facts: list[ExtractedFact] = []
    file_name = ir.source_file or ir.doc_id
    counter = 0

    for elem in ir.elements:
        if elem.metadata.get("deprecated"):
            continue
        if elem.table_id:
            continue

        text = (elem.text or "").strip()
        if not text:
            continue

        sr = elem.source_ref
        base_ev = FindingEvidence(
            file=file_name,
            page=sr.page if sr else elem.page,
            slide=sr.slide if sr else None,
            sheet=sr.sheet if sr else None,
            cell=sr.cell if sr else None,
            locator=f"elem:{elem.id}",
            text=text[:200],
            bbox=elem.bbox,
        )

        for line in text.splitlines():
            kv = _KV_LINE_RE.match(line)
            if not kv:
                continue
            key_raw, val_raw = kv.group(1).strip(), kv.group(2).strip()
            entity = normalize_key(key_raw)
            if not entity or len(val_raw) > 80:
                continue

            num_parsed = parse_numeric_unit(val_raw)
            counter += 1
            if num_parsed:
                raw_v, raw_u, canon_v, canon_u = num_parsed
                ev = base_ev.model_copy(
                    update={
                        "raw": val_raw,
                        "normalized": NormalizedValue(value=raw_v, unit=raw_u),
                    }
                )
                facts.append(
                    ExtractedFact(
                        fact_id=f"fact_{ir.doc_id}_{counter:04d}",
                        file=file_name,
                        entity=entity,
                        attribute=canon_u,
                        kind="numeric",
                        raw_value=val_raw,
                        normalized=NormalizedValue(value=raw_v, unit=raw_u),
                        canonical_value=canon_v,
                        canonical_unit=canon_u,
                        evidence=ev,
                    )
                )
            else:
                norm_lbl = val_raw.strip().lower()
                ev = base_ev.model_copy(
                    update={
                        "raw": val_raw,
                        "normalized": NormalizedValue(value=norm_lbl),
                    }
                )
                facts.append(
                    ExtractedFact(
                        fact_id=f"fact_{ir.doc_id}_{counter:04d}",
                        file=file_name,
                        entity=entity,
                        attribute="label",
                        kind="label",
                        raw_value=val_raw,
                        normalized=NormalizedValue(value=norm_lbl),
                        canonical_value=norm_lbl,
                        canonical_unit=None,
                        evidence=ev,
                    )
                )

    zero_based = ir.metadata.model_extra.get("ir_schema_version") == "1.0"
    for tbl in ir.tables:
        if not tbl.metadata.get("deprecated"):
            facts.extend(_extract_table_facts(tbl, ir.doc_id, file_name, zero_based))

    for diag in ir.diagrams:
        if diag.metadata.get("deprecated"):
            continue
        chart_series = diag.metadata.get("series")
        if not isinstance(chart_series, list):
            continue
        for s_idx, s_info in enumerate(chart_series, start=1):
            title = str(s_info.get("title") or f"series_{s_idx}")
            val_ref = str(s_info.get("val_ref") or "")
            if not val_ref:
                continue
            counter += 1
            facts.append(
                ExtractedFact(
                    fact_id=f"fact_{ir.doc_id}_chart_{counter:04d}",
                    file=file_name,
                    entity=normalize_key(title),
                    attribute="chart_series",
                    kind="chart_ref",
                    raw_value=val_ref,
                    normalized=NormalizedValue(value=val_ref),
                    canonical_value=val_ref,
                    canonical_unit=None,
                    evidence=FindingEvidence(
                        file=file_name,
                        sheet=diag.source_ref.sheet if diag.source_ref else None,
                        locator=f"diagram:{diag.id}",
                        text=f"Chart '{diag.metadata.get('title', diag.id)}' series '{title}': {val_ref}",
                        raw=val_ref,
                    ),
                )
            )

    return facts


def _extract_table_facts(
    tbl: Table, doc_id: str, file_name: str, zero_based: bool
) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    if tbl.num_rows < 2 or tbl.num_cols < 2:
        return facts

    min_r = 0 if zero_based else min((c.row for c in tbl.cells), default=0)
    min_c = 0 if zero_based else min((c.col for c in tbl.cells), default=0)
    grid: dict[tuple[int, int], TableCell] = {}
    for cell in tbl.cells:
        if cell.metadata.get("deprecated") or not (cell.text or "").strip():
            continue
        r = cell.row - min_r
        c = cell.col - min_c
        grid[(r, c)] = cell
        # A merged row key also labels every row it spans.
        if c == 0 and not cell.is_header:
            for dr in range(1, cell.rowspan):
                grid.setdefault((r + dr, 0), cell)

    col_headers: dict[int, str] = {}
    for c in range(tbl.num_cols):
        hdr_cell = grid.get((0, c))
        if hdr_cell and (hdr_cell.text or "").strip():
            col_headers[c] = normalize_key(hdr_cell.text)

    sheet_name = tbl.source_ref.sheet if tbl.source_ref else None
    origin_row = tbl.metadata.get("origin_row", 1)
    origin_col = tbl.metadata.get("origin_col", 1)
    repeated_headers = set(tbl.metadata.get("repeated_header_rows") or ())

    for r in range(1, tbl.num_rows):
        if r in repeated_headers:
            continue
        row_key_cell = grid.get((r, 0))
        if not row_key_cell:
            continue
        row_entity = normalize_key(row_key_cell.text)
        if not row_entity:
            continue

        for c in range(1, tbl.num_cols):
            val_cell = grid.get((r, c))
            if not val_cell:
                continue
            raw_text = val_cell.text.strip()
            col_attr = col_headers.get(c, f"col_{c}")
            # Map generic value columns directly to row_entity so table rows align with text KV
            entity_key = row_entity if col_attr in _GENERIC_VALUE_COLS else f"{row_entity}.{col_attr}"
            cell_coord = f"{_col_letter(c + origin_col)}{r + origin_row}" if sheet_name else None

            ev = FindingEvidence(
                file=file_name,
                page=tbl.page,
                slide=tbl.source_ref.slide if tbl.source_ref else None,
                sheet=sheet_name,
                cell=cell_coord,
                locator=f"table:{tbl.id}:r{r}c{c}",
                text=f"{row_key_cell.text.strip()} | {col_attr}: {raw_text}",
                raw=raw_text,
                bbox=val_cell.bbox or tbl.bbox,
            )

            num_parsed = parse_numeric_unit(raw_text)
            if num_parsed:
                raw_v, raw_u, canon_v, canon_u = num_parsed
                ev = ev.model_copy(
                    update={"normalized": NormalizedValue(value=raw_v, unit=raw_u)}
                )
                facts.append(
                    ExtractedFact(
                        fact_id=f"fact_{doc_id}_{tbl.id}_{r}_{c}",
                        file=file_name,
                        entity=entity_key,
                        attribute=canon_u,
                        kind="numeric",
                        raw_value=raw_text,
                        normalized=NormalizedValue(value=raw_v, unit=raw_u),
                        canonical_value=canon_v,
                        canonical_unit=canon_u,
                        evidence=ev,
                    )
                )
            elif len(raw_text) <= 60:
                norm_lbl = raw_text.lower()
                ev = ev.model_copy(
                    update={"normalized": NormalizedValue(value=norm_lbl)}
                )
                facts.append(
                    ExtractedFact(
                        fact_id=f"fact_{doc_id}_{tbl.id}_{r}_{c}",
                        file=file_name,
                        entity=entity_key,
                        attribute="label",
                        kind="label",
                        raw_value=raw_text,
                        normalized=NormalizedValue(value=norm_lbl),
                        canonical_value=norm_lbl,
                        canonical_unit=None,
                        evidence=ev,
                    )
                )

    return facts
