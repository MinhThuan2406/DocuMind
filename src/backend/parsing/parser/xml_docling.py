"""Docling XML / Native parser branch for clean non-PDF documents (CPU).

Handles: `.docx`, `.xlsx`, `.pptx`, `.md`, `.html`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# from backend.parsing.post_processing.annotate.strikethrough.xml import prepare_office_with_strike_markers


@dataclass
class DoclingParseResult:
    source_path: Path
    json_path: Path
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_with_docling(input_path: str | Path) -> DoclingParseResult:
    """Parse a clean `.docx`/`.xlsx`/`.pptx`/`.md`/`.html` file and save JSON in the same directory."""
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter

    src = Path(input_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    converter = DocumentConverter(
        allowed_formats=[
            InputFormat.DOCX,
            InputFormat.XLSX,
            InputFormat.PPTX,
            InputFormat.MD,
            InputFormat.HTML,
        ]
    )
    # with prepare_office_with_strike_markers(src) as docling_src:
    #     doc = converter.convert(str(docling_src)).document
    doc = converter.convert(str(src)).document
    data = doc.export_to_dict()

    json_path = src.parent / f"{src.stem}.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    return DoclingParseResult(
        source_path=src,
        json_path=json_path,
        data=data,
        metadata={"backend": "xml_docling"},
    )
