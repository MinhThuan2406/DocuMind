from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any, Literal
from zipfile import BadZipFile, ZipFile

from src.adapters.base import BaseDocumentAdapter
from src.adapters.ooxml import (
    DocumentCorruptedError,
    DocumentEncryptedError,
    office_format,
)

Route = Literal[
    "xml_native",
    "xml_docling",
    "vlm",
    "hybrid_xml_vlm",
    "native_fallback",
    "skipped",
]
UnitKind = Literal["page", "slide", "sheet", "document"]
ROUTES = (
    "xml_native",
    "xml_docling",
    "vlm",
    "hybrid_xml_vlm",
    "native_fallback",
    "skipped",
)
VERTICAL_TEXT_PAGE_THRESHOLD = 0.20
EMBEDDED_REGION_KINDS = frozenset({"picture"})


@dataclass(frozen=True)
class RoutingThresholds:
    pdf_vertical_text_ratio: float = VERTICAL_TEXT_PAGE_THRESHOLD
    pdf_vertical_crop_aspect: float = 2.5
    docx_image_min_width_pt: float = 120.0
    docx_image_min_height_pt: float = 80.0
    docx_image_min_area_ratio: float = 0.04
    docx_connected_shapes_min: int = 3
    docx_floating_textboxes_min: int = 15
    docx_textbox_char_ratio_min: float = 0.30
    xlsx_houganshi_max_col_width: float = 4.5
    xlsx_houganshi_min_merges: int = 25
    xlsx_merged_ratio_min: float = 0.50
    xlsx_merged_ratio_min_merges: int = 30
    xlsx_connectors_min: int = 3
    xlsx_dense_shapes_min: int = 10
    xlsx_shape_char_ratio_min: float = 0.25
    xlsx_image_min_width_pt: float = 100.0
    xlsx_image_min_height_pt: float = 80.0
    pptx_scan_picture_cover_min: float = 0.70
    pptx_scan_max_text_chars: int = 20
    pptx_delegated_picture_cover_min: float = 0.10
    pptx_vertical_text_shapes_min: int = 3
    pptx_flowchart_shapes_min: int = 40
    pptx_flowchart_connectors_min: int = 10


DEFAULT_THRESHOLDS = RoutingThresholds()
_NATIVE_PDF_WARNING_CODES = {
    "table_parse_empty": "table_parse_empty",
    "ocr_empty": "unreadable_page",
    "unreadable_page": "unreadable_page",
}


@dataclass(frozen=True)
class PdfPreflightProfile:
    kind: str
    word_count: int
    image_area_ratio: float
    suspect_ocr_layer: bool
    suspect_reasons: tuple[str, ...]
    has_rotation: bool
    drawing_count: int
    median_font_size: float | None
    vertical_text_ratio: float | None
    vertical_text_risk: bool = False

    @property
    def can_use_text_layer(self) -> bool:
        return (
            self.kind != "raster" and not self.suspect_ocr_layer and self.word_count > 0
        )


@dataclass(frozen=True)
class RoutingUnit:
    number: int
    route: Route
    route_reasons: tuple[str, ...]
    name: str | None = None
    width_pt: float | None = None
    height_pt: float | None = None
    hidden: bool = False
    delegated_region_ids: tuple[str, ...] = ()
    profile: PdfPreflightProfile | None = None
    signals: dict[str, Any] = field(default_factory=dict)

    @property
    def embedded_region_ids(self) -> tuple[str, ...]:
        return tuple(
            region
            for region in self.delegated_region_ids
            if region.partition(":")[0] in EMBEDDED_REGION_KINDS
        )

    @property
    def needs_render(self) -> bool:
        if self.route == "vlm":
            return True
        return self.route == "hybrid_xml_vlm" and len(self.embedded_region_ids) < len(
            self.delegated_region_ids
        )

    def select_content[T](
        self,
        native: Iterable[T],
        *,
        visual: Iterable[T] = (),
        regions: Mapping[str, Iterable[T]] | None = None,
    ) -> list[T]:
        if self.route == "skipped":
            return []
        if self.route == "vlm":
            return list(visual)
        if self.route == "hybrid_xml_vlm" and regions is not None:
            return [
                *native,
                *(
                    item
                    for region in self.delegated_region_ids
                    for item in regions.get(region, ())
                ),
            ]
        return list(native)

    def metadata(self) -> dict[str, Any]:
        fields = {
            "number": self.number,
            "name": self.name,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "hidden": self.hidden,
            "route": self.route,
            "route_reasons": list(self.route_reasons),
            "delegated_region_ids": list(self.delegated_region_ids),
            "blank": self.route == "skipped",
        }
        if formulas := self.signals.get("xml_formulas"):
            fields["xml_formulas"] = [formula.copy() for formula in formulas]
        return fields


@dataclass(frozen=True)
class RoutingPlan:
    doc_type: str
    unit_kind: UnitKind
    units: tuple[RoutingUnit, ...]
    warnings: tuple[dict[str, Any], ...] = ()

    def with_native_pdf_warnings(self, metadata: Mapping[str, Any]) -> RoutingPlan:
        if self.doc_type != "pdf":
            raise ValueError("Native PDF warnings require a PDF plan")
        normalized = []
        for warning in metadata.get("warnings") or ():
            code = warning.get("code", "low_confidence")
            reason = warning.get("reason") or code
            fallback = warning.get("fallback")
            if fallback:
                reason = f"{reason} (fallback: {fallback})"
            normalized.append(
                {
                    "code": _NATIVE_PDF_WARNING_CODES.get(code, "low_confidence"),
                    "severity": warning.get("severity") or "warning",
                    "unit": f"page:{warning['page']}"
                    if warning.get("page")
                    else "document:1",
                    "element_id": None,
                    "message": reason,
                }
            )
        for unreadable in metadata.get("unreadable_pages") or ():
            normalized.append(
                {
                    "code": "unreadable_page",
                    "severity": "warning",
                    "unit": f"page:{unreadable['page']}",
                    "element_id": None,
                    "message": unreadable.get("reason") or "Unreadable PDF page",
                }
            )
        return replace(self, warnings=(*self.warnings, *normalized))

    def metadata(self) -> dict[str, Any]:
        counts = Counter(unit.route for unit in self.units)
        result = {
            "routing_unit_kind": self.unit_kind,
            "routing_summary": {route: counts[route] for route in ROUTES},
            "warnings": [warning.copy() for warning in self.warnings],
        }
        if self.unit_kind == "document":
            result["document"] = self.units[0].metadata()
        else:
            result[f"{self.unit_kind}s"] = [unit.metadata() for unit in self.units]
        return result

    def fallback(
        self,
        number: int,
        cause: Literal[
            "office_render_unavailable",
            "vlm_timeout",
            "vlm_disabled",
            "layout_empty",
            "blank_page",
            "vlm_error",
        ],
        message: str,
        *,
        keep_region_ids: tuple[str, ...] = (),
        recovered: bool | None = None,
    ) -> RoutingPlan:
        unit = next((unit for unit in self.units if unit.number == number), None)
        if unit is None:
            raise ValueError(f"No {self.unit_kind} unit {number}")
        if unit.route not in {"vlm", "hybrid_xml_vlm"}:
            return self
        if cause == "blank_page":
            blank = replace(unit, route="skipped", route_reasons=("blank_page",))
            return replace(
                self,
                units=tuple(
                    blank if item.number == number else item for item in self.units
                ),
            )
        label = f"{self.unit_kind}:{unit.name or number}"
        codes = (
            ["vlm_fallback_used"]
            if cause == "vlm_disabled"
            else [cause, "vlm_fallback_used"]
        )
        if recovered is None and unit.profile:
            recovered = unit.profile.can_use_text_layer
        if cause in {"layout_empty", "vlm_timeout", "vlm_error"} and recovered is False:
            codes[-1] = "unreadable_page"
        warnings = tuple(
            {
                "code": code,
                "severity": "warning",
                "unit": label,
                "element_id": None,
                "message": message,
            }
            for code in codes
        )
        kept = (
            tuple(
                region
                for region in unit.delegated_region_ids
                if region in keep_region_ids
            )
            if unit.route == "hybrid_xml_vlm"
            else ()
        )
        fallback = replace(
            unit,
            route="hybrid_xml_vlm" if kept else "native_fallback",
            route_reasons=(*unit.route_reasons, cause),
            delegated_region_ids=kept,
        )
        return replace(
            self,
            units=tuple(
                fallback if item.number == number else item for item in self.units
            ),
            warnings=self.warnings + warnings,
        )


def select_adapter(
    path: str | Path, adapters: Iterable[BaseDocumentAdapter]
) -> BaseDocumentAdapter:
    source = Path(path)
    doc_type = office_format(source)
    candidates = [adapter for adapter in adapters if adapter.can_handle(source)]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one registered .{doc_type} adapter, found {len(candidates)}"
        )
    return candidates[0]


def _is_cjk(text: str) -> bool:
    return bool(text) and any(
        "\u3001" <= char <= "\u30ff"
        or "\u3400" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        or "\U00020000" <= char <= "\U000323af"
        for char in text
    )


def vertical_text_ratio(chars: Iterable[Mapping[str, Any]]) -> float:
    count = 0
    explicit = set()
    geometric = set()
    run: list[int] = []
    first_x, previous_top = 0.0, 0.0
    for index, char in enumerate(chars):
        if not _is_cjk(char.get("text", "")):
            run.clear()
            continue
        count += 1
        if char.get("upright") is False or char.get("writing_mode") in (1, "vertical"):
            explicit.add(index)
        x, top, size = char.get("x0"), char.get("top"), char.get("size") or 0
        if x is None or top is None or size <= 0:
            run.clear()
            continue
        if not run or abs(x - first_x) > 0.3 * size or top <= previous_top:
            run = []
            first_x = x
        run.append(index)
        previous_top = top
        if len(run) == 4:
            geometric.update(run)
        elif len(run) > 4:
            geometric.add(index)
    return len(explicit | geometric) / count if count else 0.0


def crop_is_vertical(
    text: str,
    width: float,
    height: float,
    *,
    min_aspect: float = DEFAULT_THRESHOLDS.pdf_vertical_crop_aspect,
) -> bool:
    return width > 0 and height / width >= min_aspect and _is_cjk(text)


# Share of text characters in tall CJK blocks, for pages without a usable text layer.
def vertical_block_ratio(
    blocks: Iterable[tuple[str, float, float]],
    *,
    min_aspect: float = DEFAULT_THRESHOLDS.pdf_vertical_crop_aspect,
) -> float:
    total = vertical = 0
    for text, width, height in blocks:
        count = len("".join(text.split()))
        total += count
        if count >= 4 and crop_is_vertical(text, width, height, min_aspect=min_aspect):
            vertical += count
    return vertical / total if total else 0.0


def _route_pdf(path: Path, thresholds: RoutingThresholds) -> RoutingPlan:
    import pdfplumber
    from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect
    from pdfminer.pdfexceptions import PDFException
    from pdfplumber.utils.exceptions import PdfminerException

    from pdf._pdf_io import clip_box, extract_words_raw, page_bbox, page_rotation
    from pdf.router import classify_page

    units = []
    try:
        with pdfplumber.open(path) as document:
            for page in document.pages:
                try:
                    bounds = page_bbox(page)
                    try:
                        words = extract_words_raw(page, with_style=True)
                        profile = classify_page(page, raw_words=words)
                        sizes = [
                            word["size"]
                            for word in words
                            if (word.get("size") or 0) > 0
                        ]
                        drawings = sum(
                            len(getattr(page, key))
                            for key in ("lines", "rects", "curves")
                        )
                        visible_chars = (
                            char
                            for char in page.chars
                            if clip_box(
                                (char["x0"], char["top"], char["x1"], char["bottom"]),
                                bounds,
                            )
                            is not None
                        )
                        vertical = (
                            None
                            if profile.kind == "raster" or profile.suspect_ocr_layer
                            else vertical_text_ratio(visible_chars)
                        )
                        preflight = PdfPreflightProfile(
                            profile.kind,
                            profile.word_count,
                            profile.image_area_ratio,
                            profile.suspect_ocr_layer,
                            profile.suspect_reasons,
                            bool(page_rotation(page)),
                            drawings,
                            median(sizes) if sizes else None,
                            vertical,
                            vertical is not None
                            and vertical >= thresholds.pdf_vertical_text_ratio,
                        )
                        blank = (
                            profile.word_count == 0
                            and profile.image_area_ratio == 0.0
                            and drawings == 0
                        )
                        reasons = (
                            ("blank_page",)
                            if blank
                            else ("pdf_vlm_default", *profile.suspect_reasons)
                        )
                        if preflight.vertical_text_risk:
                            reasons += ("vertical_text_risk",)
                        units.append(
                            RoutingUnit(
                                page.page_number,
                                "skipped" if blank else "vlm",
                                reasons,
                                width_pt=bounds[2] - bounds[0],
                                height_pt=bounds[3] - bounds[1],
                                profile=preflight,
                            )
                        )
                    except (PDFException, PdfminerException) as page_error:
                        if isinstance(
                            page_error, (PDFPasswordIncorrect, PDFEncryptionError)
                        ) or isinstance(
                            getattr(page_error, "__cause__", None),
                            (PDFPasswordIncorrect, PDFEncryptionError),
                        ):
                            raise
                        preflight = PdfPreflightProfile(
                            "raster",
                            0,
                            1.0,
                            False,
                            (),
                            bool(page_rotation(page)),
                            0,
                            None,
                            None,
                            False,
                        )
                        units.append(
                            RoutingUnit(
                                page.page_number,
                                "vlm",
                                ("pdf_vlm_default", "pdfminer_fallback"),
                                width_pt=bounds[2] - bounds[0],
                                height_pt=bounds[3] - bounds[1],
                                profile=preflight,
                            )
                        )
                finally:
                    page.close()
    except (PDFException, PdfminerException) as error:
        if isinstance(error, (PDFPasswordIncorrect, PDFEncryptionError)) or isinstance(
            getattr(error, "__cause__", None),
            (PDFPasswordIncorrect, PDFEncryptionError),
        ):
            raise DocumentEncryptedError(f"Encrypted PDF: {path.name}") from error
        raise DocumentCorruptedError(f"Invalid PDF: {path.name}") from error
    return RoutingPlan("pdf", "page", tuple(units))


def plan_routes(
    path: str | Path,
    *,
    vlm_enabled: bool = True,
    thresholds: RoutingThresholds | None = None,
) -> RoutingPlan:
    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    source = Path(path)
    doc_type = office_format(source)
    if doc_type == "pdf":
        plan = _route_pdf(source, active_thresholds)
    else:
        from src.adapters.office import route_office

        try:
            with ZipFile(source) as package:
                plan = route_office(source, package, doc_type, active_thresholds)
        except (DocumentEncryptedError, DocumentCorruptedError):
            raise
        except (BadZipFile, IndexError, KeyError, ValueError) as error:
            raise DocumentCorruptedError(
                f"Invalid Office package: {source.name}"
            ) from error
    if not vlm_enabled:
        for unit in plan.units:
            plan = plan.fallback(
                unit.number, "vlm_disabled", "VLM is disabled in routing configuration."
            )
    return plan
