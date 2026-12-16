from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from .schema import Location, summarize
from .validate import validate_document


def run_quality(json_path: Path, preview_path: Path | None = None) -> dict:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    count = None
    if preview_path is not None:
        try:
            with pymupdf.open(preview_path) as preview:
                count = len(preview)
        except (OSError, RuntimeError, ValueError):
            count = None
    report = validate_document(doc, json_path.parent, preview_count=count)
    if preview_path is not None and count is None:
        Location(report["warnings"]).add(
            "unreadable_preview", "pages", "PDF preview could not be opened.", "warning"
        )
        report.update(summarize(report["warnings"]))
    doc["quality"] = report
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {key: value for key, value in report.items() if key != "warnings"}
