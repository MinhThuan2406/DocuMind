from __future__ import annotations

import math
import re
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Any

from PIL import Image
from pydantic_core import to_jsonable_python

from pdf._pdf_io import (
    PdfContext,
    bbox_area,
    bbox_inter_area,
    crop_page_rgb_with_bbox,
    normalize_point_or_box,
)
from pdf.diagrams import extract_diagrams_on_page
from pdf.models import BBox, ExtractedDiagram, Word
from pdf.text import extract_raw_line_segments, extract_text, extract_words
from src.adapters.base import BaseDocumentAdapter
from src.adapters.pdf_postprocess import (
    FORMULA_LAYOUTS,
    absorb_table_figures,
    classify_text,
    filter_figure_noise,
    link_footnotes,
    link_media,
    link_tables,
    merge_formula_numbers,
    merge_paragraphs,
    nearby_labels,
    order_elements,
    order_numbered_pairs,
    recover_margin_text,
    tag_furniture,
)
from src.adapters.routing import (
    DEFAULT_THRESHOLDS,
    PdfPreflightProfile,
    RoutingUnit,
    plan_routes,
    vertical_block_ratio,
)
from src.adapters.vlm import (
    CONTAINER_LABELS,
    DEFAULT_VLM_PROFILE,
    BaseVlmRunner,
    DetectorVlmRunner,
    LayoutEmptyError,
    VerticalOcr,
    VlmBlock,
    VlmError,
    VlmPageRunner,
    load_profile,
)
from src.adapters.vlm.runners import DetectorStream
from src.adapters.vlm_content import (
    _MATH,
    format_chart_table,
    has_unmapped_glyph,
    math_steps,
    normalize_text,
    parse_latex,
    parse_table,
    recover_latex,
)
from src.models import (
    Diagram,
    DiagramEdge,
    DiagramNode,
    DocumentMetadata,
    Element,
    SourceRef,
    Table,
    UnifiedDocumentIR,
    validate_ir_contract,
)

_LABELS = {
    "algorithm": "code",
    "aside_text": "text",
    "callout": "text",
    "code_caption": "caption",
    "doc_title": "title",
    "equation": "formula",
    "equation_block": "formula",
    "footer": "page_footer",
    "formula_number": "footnote",
    "header": "page_header",
    "image": "figure",
    "image_block": "figure",
    "image_caption": "caption",
    "image_footnote": "footnote",
    "index": "text",
    "interline_equation": "formula",
    "list": "list_item",
    "page_footnote": "footnote",
    "page_number": "page_footer",
    "paragraph_title": "section_header",
    "phonetic": "footnote",
    "picture": "figure",
    "page_image": "figure",
    "ref_text": "text",
    "seal": "figure",
    "table_caption": "caption",
    "table_footnote": "footnote",
    "title": "section_header",
    "unknown": "figure",
}
_DIRECT = {
    "text",
    "list_item",
    "footnote",
    "caption",
    "figure",
    "chart",
    "table",
    "formula",
    "code",
    "section_header",
    "page_header",
    "page_footer",
}
_CROSSCHECK_TYPES = {"text", "section_header", "title", "list_item", "caption"}
_WARNING_MESSAGES = {
    "vlm_separator_recovered": "Preserved text after decorative separators confirmed across retries.",
    "formula_parse_empty": "Formula was empty or contained unbalanced braces.",
    "formula_recovered": "Repaired a stray brace or retained complete rows of a truncated formula. Verify against the source.",
    "low_confidence": "Element confidence is below 0.70.",
    "table_parse_empty": "VLM output did not contain a nonempty table grid.",
    "unmapped_glyph_pua": "Content contains a private-use glyph or unresolved CID.",
    "vertical_text_risk": "Crop may contain vertical Japanese text.",
    "vlm_fallback_used": "Recovered the crop from an alternate OCR or clean text layer.",
    "vlm_repetition_truncated": "VLM repetition persisted after retries. Kept the recoverable prefix.",
    "vlm_text_layer_mismatch": "VLM text differs from the clean text layer in the same region.",
}
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_LATIN = re.compile(r"[A-Za-z]{2,}")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f]")


def render_page_image(
    pdf_page: Any, profile: PdfPreflightProfile | None = None
) -> tuple[Image.Image, tuple[float, float], float]:
    width, height = map(float, pdf_page.get_size())
    long_edge = max(width, height)
    font = profile.median_font_size if profile else None
    dpi = 300 if font is not None and font < 7.0 else 250 if long_edge > 842 else 200
    scale = min(dpi / 72, 3500 / long_edge)
    bitmap = pdf_page.render(scale=scale, fill_color=(255, 255, 255, 255))
    try:
        image = bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()
    return image, (width, height), scale * 72


def _words_in(box: BBox, words: Sequence[Word]) -> list[Word]:
    return [
        word
        for word in words
        if (area := bbox_area(word.bbox)) > 0
        and bbox_inter_area(word.bbox, box) >= 0.5 * area
    ]


def _clean_native(words: Sequence[Word], *, vertical: bool = False) -> str:
    if not words or any(
        has_unmapped_glyph(word.text) or _CONTROL.search(word.text) for word in words
    ):
        return ""
    if vertical:
        if any(word.upright or len(word.text.strip()) < 2 for word in words):
            return ""
        return normalize_text(
            "\n".join(
                word.text
                for word in sorted(
                    words, key=lambda word: (-word.bbox[0], word.bbox[1])
                )
            )
        )
    if any(not word.upright for word in words):
        return ""
    lines = extract_raw_line_segments(words)
    result = normalize_text(
        "\n".join(
            " ".join(word.text for _, group in line for word in group) for line in lines
        )
    )
    return result if any(char.isalnum() for char in result) else ""


def _edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, start=1):
        current = [index]
        for column, other in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[-1] + 1,
                    previous[column - 1] + (char != other),
                )
            )
        previous = current
    return previous[-1]


def _enrich(element: Element, words: Sequence[Word], raw: str) -> bool:
    if element.type not in _CROSSCHECK_TYPES or not words:
        return False
    sized = [word for word in words if word.font_size > 0 and word.text]
    if sized:
        element.metadata["font_size"] = median(
            size for word in sized for size in [word.font_size] * len(word.text)
        )
        element.metadata["bold"] = sum(
            len(word.text) for word in sized if word.bold
        ) * 2 >= sum(len(word.text) for word in sized)
    if element.metadata["source"] != "vlm":
        return False
    if _MATH.search(raw):
        return False
    native = _clean_native(words)
    if not native:
        return False
    left, right = ("".join(text.split()) for text in (normalize_text(raw), native))
    if _CJK.search(left) and (
        not _CJK.search(right)
        or (len(left) <= 4 and len(_CJK.findall(right)) < len(_CJK.findall(left)))
    ):
        return False
    if _edit_distance(left, right) / max(len(left), len(right), 1) <= 0.15:
        return False
    element.metadata["vlm_raw_text"] = raw
    element.metadata["source"] = "text_layer"
    element.text = native
    element.confidence = min(element.confidence, 0.65)
    return True


def _make_element(
    block: VlmBlock,
    source: SourceRef,
    words: Sequence[Word],
    tables: dict[str, Table],
) -> tuple[Element, set[str]]:
    kind = _LABELS.get(block.label, block.label if block.label in _DIRECT else "text")
    flags = set(block.warnings)
    metadata = {"source": block.source, "layout_label": block.label}
    if block.merge_prev:
        metadata["merge_prev"] = True
    text = ""
    table_id = None
    if kind == "table":
        candidate = parse_table(block.text, table_id=f"tbl_{len(tables) + 1:04d}")
        if candidate is None:
            kind = "figure"
            text = _clean_native(words)
            flags.add("table_parse_empty")
        else:
            table_id = candidate.id
            candidate.page = source.page
            candidate.bbox = source.bbox
            candidate.source_ref = source
            tables[table_id] = candidate
            if any(has_unmapped_glyph(cell.text) for cell in candidate.cells):
                flags.add("unmapped_glyph_pua")
    elif kind == "formula":
        formula = parse_latex(block.text)
        truncated = "vlm_repetition_truncated" in flags
        if formula is None or truncated:
            recovered = recover_latex(block.text, truncated=truncated)
            if recovered:
                formula = recovered
                metadata["vlm_raw_text"] = block.text
                flags.add("formula_recovered")
        if formula is None:
            kind = "figure"
            flags.add("formula_parse_empty")
        else:
            metadata["latex"] = formula
            text = "$$" + formula + "$$"
    elif kind == "chart":
        text = format_chart_table(block.text)
    else:
        text = normalize_text(block.text, code=kind == "code")
        if kind in {"page_header", "page_footer"}:
            metadata["is_running_furniture"] = True
            if kind == "page_header" and "\n" in block.text.strip():
                metadata["source_line_count"] = len(block.text.strip().splitlines())

    confidence = (
        min(block.confidence, 0.65)
        if flags & {"formula_parse_empty", "formula_recovered", "table_parse_empty"}
        else block.confidence
    )
    element = Element(
        id="",
        type=kind,
        reading_order=0,
        text=text,
        confidence=confidence,
        page=source.page,
        bbox=source.bbox,
        source_ref=source,
        table_id=table_id,
        metadata=metadata,
    )
    if _enrich(element, words, block.text):
        flags.add("vlm_text_layer_mismatch")
    if has_unmapped_glyph(block.text) or has_unmapped_glyph(element.text):
        flags.add("unmapped_glyph_pua")
    if element.confidence < 0.70:
        flags.add("low_confidence")
    return element, flags


def _bounded(box: BBox, size: tuple[float, float]) -> BBox:
    return tuple(
        min(round(max(0.0, value), 6), math.floor(edge * 1_000_000) / 1_000_000)
        for value, edge in zip(box, size * 2, strict=True)
    )


def _diagram(
    index: int,
    graph: ExtractedDiagram,
    anchor: Element,
    page: Any,
    size: tuple[float, float],
) -> Diagram:
    def normalize_box(box: BBox) -> list[float]:
        return list(_bounded(normalize_point_or_box(box, page), size))

    def normalize_points(points: Sequence[tuple[float, float]]) -> list[list[float]]:
        return [
            [
                min(round(max(0.0, value), 6), math.floor(edge * 1_000_000) / 1_000_000)
                for value, edge in zip(
                    normalize_point_or_box(point, page), size, strict=True
                )
            ]
            for point in points
        ]

    def reference(box: BBox) -> SourceRef:
        return SourceRef(
            file=anchor.source_ref.file,
            page=anchor.page,
            bbox=normalize_box(box),
        )

    bbox = reference(graph.bbox)
    known_ids = {node.id for node in graph.nodes}
    edges, dangling = [], []
    for edge in graph.edges:
        waypoints = normalize_points(edge.waypoints)
        if edge.source_node_id not in known_ids or edge.target_node_id not in known_ids:
            record = to_jsonable_python(asdict(edge))
            record["waypoints"] = waypoints
            dangling.append(record)
            continue
        edges.append(
            DiagramEdge(
                src=edge.source_node_id,
                dst=edge.target_node_id,
                direction=edge.direction,
                label=edge.label or None,
                connector_id=edge.id,
                confidence=edge.confidence,
                style=edge.style,
                waypoints=waypoints,
                source_ref=bbox,
            )
        )
    nodes = []
    for node in graph.nodes:
        ref = reference(node.bbox)
        nodes.append(
            DiagramNode(
                id=node.id,
                text=node.label,
                shape_id=node.shape_type,
                bbox=ref.bbox,
                source_ref=ref,
                parent_group_id=node.parent_group_id,
                text_element_ids=list(node.text_element_ids),
                confidence=node.confidence,
            )
        )
    result = Diagram(
        id=f"diag_{index:04d}",
        page=anchor.page,
        bbox=bbox.bbox,
        source_ref=bbox,
        cropped_image=anchor.metadata.get("asset_path"),
        nodes=nodes,
        edges=edges,
        metadata={
            "diagram_type": graph.diagram_type,
            "source": graph.source,
            "confidence": graph.confidence,
            "groups": [
                to_jsonable_python(asdict(group)) | {"bbox": normalize_box(group.bbox)}
                for group in graph.groups
            ],
            "dangling_edges": dangling,
        },
    )
    anchor.metadata["diagram_id"] = result.id
    return result


def _save_assets(
    path: Path,
    page: Any,
    image: Image.Image,
    size: tuple[float, float],
    dpi: float,
    elements: Sequence[Element],
    tables: dict[str, Table],
    directory: Path,
) -> None:
    count = {"fig": 0, "tbl": 0}
    for element in elements:
        if element.type not in {"figure", "chart", "table"}:
            continue
        key = "tbl" if element.table_id else "fig"
        count[key] += 1
        name = f"{path.stem.strip()}_p{element.page:03d}_{key}{count[key]:02d}.png"
        if element.metadata["layout_label"] == "page_image":
            crop = nullcontext(image)
            density = dpi
        elif dpi < 200:
            original_box = normalize_point_or_box(element.bbox, page, inverse=True)
            crop, _ = crop_page_rgb_with_bbox(page, original_box, 200, pad_pt=4)
            density = 200.0
        else:
            left, top, right, bottom = element.bbox
            crop = image.crop(
                (
                    max(0, math.floor((left - 4) / size[0] * image.width)),
                    max(0, math.floor((top - 4) / size[1] * image.height)),
                    min(image.width, math.ceil((right + 4) / size[0] * image.width)),
                    min(image.height, math.ceil((bottom + 4) / size[1] * image.height)),
                )
            )
            density = dpi
        density = math.ceil(density / 0.0254) * 0.0254
        with crop as png:
            png.save(directory / name, dpi=(density, density))
        target = tables[element.table_id] if element.table_id else element
        target.metadata["asset_path"] = f"assets/{name}"


def _native_blocks(page: Any, unit: RoutingUnit) -> list[VlmBlock]:
    if unit.profile.can_use_text_layer:
        blocks = [
            VlmBlock(
                "text",
                normalize_point_or_box(block.bbox, page),
                block.text,
                block.confidence,
                "text_layer",
            )
            for block in extract_text(page)
            if block.text.strip()
        ]
        if blocks:
            return blocks
    return [
        VlmBlock(
            "text",
            (0.0, 0.0, unit.width_pt, unit.height_pt),
            confidence=0.0,
            source="ocr_fallback",
        )
    ]


@dataclass(frozen=True)
class _PreparedPage:
    unit: RoutingUnit
    page: Any
    raw_words: list[Word]
    words: list[Word]
    image: Image.Image | None
    size: tuple[float, float]
    dpi: float
    stack: ExitStack


def _recover_page(
    item: _PreparedPage, error: VlmError, save_assets: bool
) -> tuple[str, list[VlmBlock]]:
    blocks = _native_blocks(item.page, item.unit)
    if not isinstance(error, LayoutEmptyError) or any(b.text.strip() for b in blocks):
        return error.code, blocks
    if item.image.getextrema() == ((255, 255),) * 3:
        return "blank_page", []
    if not save_assets:
        return error.code, blocks
    return error.code, [
        VlmBlock("page_image", (0.0, 0.0, *item.size), source="ocr_fallback")
    ]


_pdfium_lock = Lock()


def _render_pdf_page(source: Path, unit: RoutingUnit):
    with PdfContext(source) as context:
        page = context.pdfium[unit.number - 1]
        try:
            return render_page_image(page, unit.profile)
        finally:
            page.close()


@dataclass
class PdfWorkers:
    stream: DetectorStream | None
    render_pool: ProcessPoolExecutor | None
    window: int


def _text_layer(words: Sequence[Word]) -> VerticalOcr:
    return lambda _image, box: _clean_native(_words_in(box, words), vertical=True)


def _settled(outcome: list[VlmBlock] | VlmError) -> Future[list[VlmBlock]]:
    future: Future[list[VlmBlock]] = Future()
    if isinstance(outcome, VlmError):
        future.set_exception(outcome)
    else:
        future.set_result(outcome)
    return future


class PdfAdapter(BaseDocumentAdapter):
    supported_extensions = (".pdf",)

    def __init__(
        self,
        runner: VlmPageRunner | None = None,
        *,
        asset_dir: str | Path | None = None,
        extract_diagrams: bool = True,
        device: str = "cpu",
        workers: PdfWorkers | None = None,
    ) -> None:
        self.workers = workers
        self.timings: dict[str, float] = {}
        self.runner = runner
        self.asset_dir = Path(asset_dir) if asset_dir is not None else None
        self.extract_diagrams = extract_diagrams
        self.device = device

    def parse(self, file_path: str | Path) -> UnifiedDocumentIR:
        source = Path(file_path)
        started = perf_counter()
        plan = plan_routes(source, vlm_enabled=self.runner is not None)
        self.timings = {
            "routing_s": perf_counter() - started,
            "prepare_s": 0.0,
            "wait_s": 0.0,
            "finalize_s": 0.0,
        }
        shared = self.workers
        render_pool = shared.render_pool if shared else None
        completed = {}
        failures = {}
        if plan.doc_type != "pdf":
            raise ValueError(f"Expected a PDF document: {source.name}")
        page_info: dict[int, dict] = {}
        page_warnings: list[dict] = []
        elements: list[Element] = []
        tables: dict[str, Table] = {}
        diagrams: list[Diagram] = []
        warnings: list[tuple[Element, set[str]]] = []

        with ExitStack() as stack:
            context = PdfContext(source)

            @stack.callback
            def close_context():
                with _pdfium_lock:
                    context.close()

            stage = None
            if self.asset_dir is not None:
                self.asset_dir.parent.mkdir(parents=True, exist_ok=True)
                stage = Path(
                    stack.enter_context(
                        TemporaryDirectory(
                            dir=self.asset_dir.parent,
                            prefix=".documind-assets-",
                        )
                    )
                )

            def prepare_page(
                unit: RoutingUnit, rendered: Future | None
            ) -> _PreparedPage:
                page_stack = ExitStack()
                try:
                    page = context.plumber.pages[unit.number - 1]
                    page_stack.callback(page.close)
                    raw_words = (
                        extract_words(page) if unit.profile.can_use_text_layer else []
                    )
                    words = [
                        replace(word, bbox=normalize_point_or_box(word.bbox, page))
                        for word in raw_words
                    ]
                    image, size, dpi = None, (unit.width_pt, unit.height_pt), 0.0
                    if unit.route == "vlm" or stage is not None:
                        if rendered is not None:
                            image, size, dpi = rendered.result()
                        else:
                            with _pdfium_lock:
                                pdf_page = context.pdfium[unit.number - 1]
                                try:
                                    image, size, dpi = render_page_image(
                                        pdf_page, unit.profile
                                    )
                                finally:
                                    pdf_page.close()
                        page_stack.enter_context(image)
                    return _PreparedPage(
                        unit, page, raw_words, words, image, size, dpi, page_stack
                    )
                except BaseException:
                    page_stack.close()
                    raise

            media = (
                self.runner.profile.media
                if isinstance(self.runner, BaseVlmRunner)
                else None
            )

            def finalize_page(item: _PreparedPage, blocks: list[VlmBlock]) -> None:
                unit, page, size = item.unit, item.page, item.size
                page_elements = []
                page_tables = {}
                page_diagrams = []
                page_flags = []
                body: list[tuple[str, float, float]] = []
                steps = {}
                if media and media.preserve_math_steps:
                    steps = {
                        id(b): lines
                        for b in blocks
                        if b.label == "text"
                        and not b.angle
                        and not b.warnings
                        and (lines := math_steps(b.text))
                    }
                    if len(steps) > 6:
                        steps.clear()
                for block in blocks:
                    failure = next(
                        (
                            w
                            for w in block.warnings
                            if w in {"vlm_timeout", "vlm_error"}
                        ),
                        None,
                    )
                    if failure:
                        detail = (
                            "Retained original table after secondary OCR failed."
                            if block.confidence
                            else "Crop recognition failed."
                        )
                        page_warnings.append(
                            {
                                "code": failure,
                                "severity": "warning",
                                "unit": f"page:{unit.number}",
                                "element_id": None,
                                "message": f"{detail} {block.label} {block.bbox}",
                            }
                        )
                        block = replace(
                            block,
                            warnings=tuple(w for w in block.warnings if w != failure),
                        )
                        if not block.confidence:
                            native = _clean_native(_words_in(block.bbox, item.words))
                            if not native:
                                continue
                            block = replace(
                                block,
                                label="text",
                                text=native,
                                source="text_layer",
                                confidence=0.5,
                                warnings=("vlm_fallback_used",),
                            )
                    if block.label in CONTAINER_LABELS and not block.text.strip():
                        continue
                    box = _bounded(block.bbox, size)
                    ref = SourceRef(file=source.name, page=unit.number, bbox=list(box))
                    element, flags = _make_element(
                        block, ref, _words_in(box, item.words), page_tables
                    )
                    if id(block) in steps and element.text == normalize_text(
                        block.text
                    ):
                        element.text = steps[id(block)]
                    if block.label == "content" and "vlm_separator_recovered" in flags:
                        element.text = "\n\n".join(
                            normalize_text(line)
                            for line in block.text.splitlines()
                            if line.strip()
                        )
                    page_elements.append(element)
                    if flags:
                        page_flags.append((element, flags))
                    if element.type in _CROSSCHECK_TYPES:
                        width, height = box[2] - box[0], box[3] - box[1]
                        if block.angle % 180:
                            width, height = height, width
                        body.append((element.text, width, height))
                profile = unit.profile
                vertical = profile.vertical_text_ratio
                risk = profile.vertical_text_risk
                if vertical is None:
                    vertical = vertical_block_ratio(body)
                    risk = vertical >= DEFAULT_THRESHOLDS.pdf_vertical_text_ratio
                page_info[unit.number] = {
                    "width_pt": size[0],
                    "height_pt": size[1],
                    "render_dpi": item.dpi,
                    "vertical_text_ratio": round(vertical, 3),
                }
                if risk:
                    page_warnings.append(
                        {
                            "code": "vertical_text_risk",
                            "severity": "warning",
                            "unit": f"page:{unit.number}",
                            "element_id": None,
                            "message": "Page contains vertical Japanese text; expect a higher error rate.",
                        }
                    )
                page_image = len(blocks) == 1 and blocks[0].label == "page_image"
                if stage is not None:
                    with (
                        _pdfium_lock
                        if item.dpi < 200 and not page_image
                        else nullcontext()
                    ):
                        _save_assets(
                            source,
                            page,
                            item.image,
                            size,
                            item.dpi,
                            page_elements,
                            page_tables,
                            stage,
                        )
                if self.extract_diagrams and not page_image:
                    figures = [
                        element
                        for element in page_elements
                        if element.type == "figure"
                        and element.metadata["layout_label"]
                        not in FORMULA_LAYOUTS | {"table"}
                    ]
                    with _pdfium_lock:
                        results = extract_diagrams_on_page(
                            page,
                            [
                                normalize_point_or_box(element.bbox, page, inverse=True)
                                for element in figures
                            ],
                            words=item.raw_words,
                            is_raster=profile.kind == "raster",
                            device=self.device,
                        )
                    for anchor, graph in zip(figures, results, strict=True):
                        if graph.nodes or graph.edges:
                            page_diagrams.append(
                                (
                                    anchor,
                                    _diagram(
                                        len(page_diagrams) + 1,
                                        graph,
                                        anchor,
                                        page,
                                        size,
                                    ),
                                )
                            )

                completed[unit.number] = (
                    page_elements,
                    page_tables,
                    page_diagrams,
                    page_flags,
                )

            active = [unit for unit in plan.units if unit.route != "skipped"]
            batch_size = (
                max(1, min(self.runner.config.layout_batch_size, 8))
                if isinstance(self.runner, BaseVlmRunner)
                else 1
            )
            streaming = (
                isinstance(self.runner, DetectorVlmRunner)
                and sum(unit.route == "vlm" for unit in active) > 1
            )
            window = max(batch_size * 2, 16) if streaming else batch_size
            if shared:
                if shared.stream:
                    window = shared.window
                elif self.runner is None and render_pool:
                    window = batch_size = shared.window
                window = min(window, shared.window)
                batch_size = min(batch_size, window)
            remaining = iter(active)
            in_flight: dict[Future, _PreparedPage] = {}

            def close_pending() -> None:
                wait(in_flight)
                for item in in_flight.values():
                    item.stack.close()

            def submit(pages: list[_PreparedPage]) -> list[Future[list[VlmBlock]]]:
                images = [(page.image, page.size) for page in pages]
                preflights = [page.unit.profile for page in pages]
                layers = [_text_layer(page.words) for page in pages]
                if stream is not None:
                    return stream.submit_batch(
                        images, preflights=preflights, text_layers=layers
                    )
                if len(pages) > 1 and isinstance(self.runner, BaseVlmRunner):
                    outcomes = self.runner.parse_page_images(
                        images, preflights=preflights, text_layers=layers
                    )
                else:
                    outcomes = []
                    for (image, size), preflight, layer in zip(
                        images, preflights, layers, strict=True
                    ):
                        try:
                            outcomes.append(
                                self.runner.parse_page_image(
                                    image, size, preflight, text_layer=layer
                                )
                            )
                        except VlmError as error:
                            outcomes.append(error)
                return [_settled(outcome) for outcome in outcomes]

            # Keep up to `window` pages prepared so detection and crop recognition overlap.
            def fill_window() -> None:
                while len(in_flight) < window:
                    capacity = window - len(in_flight)
                    if not shared and capacity < batch_size:
                        return
                    chunk = list(islice(remaining, min(batch_size, capacity)))
                    if not chunk:
                        return
                    started_at = perf_counter()
                    renders = {
                        unit.number: render_pool.submit(_render_pdf_page, source, unit)
                        for unit in chunk
                        if render_pool and (unit.route == "vlm" or stage is not None)
                    }
                    with ExitStack() as guard:
                        prepared = []
                        for unit in chunk:
                            page = prepare_page(unit, renders.get(unit.number))
                            guard.push(page.stack)
                            prepared.append(page)
                        vlm = [item for item in prepared if item.unit.route == "vlm"]
                        futures = iter(submit(vlm) if vlm else [])
                        for item in prepared:
                            future = (
                                next(futures)
                                if item.unit.route == "vlm"
                                else _settled([])
                            )
                            in_flight[future] = item
                        guard.pop_all()
                    self.timings["prepare_s"] += perf_counter() - started_at

            with ExitStack() as pipeline:
                pipeline.callback(close_pending)
                stream = shared.stream if shared else None
                if stream is None and streaming:
                    stream = pipeline.enter_context(self.runner.open_stream())
                fill_window()
                while in_flight:
                    started_at = perf_counter()
                    done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    self.timings["wait_s"] += perf_counter() - started_at
                    started_at = perf_counter()
                    for future in done:
                        item = in_flight.pop(future)
                        with item.stack:
                            if item.unit.route != "vlm":
                                blocks = _native_blocks(item.page, item.unit)
                            else:
                                try:
                                    blocks = future.result()
                                    if not blocks:
                                        raise LayoutEmptyError(
                                            "VLM returned no page blocks"
                                        )
                                except VlmError as error:
                                    cause, blocks = _recover_page(
                                        item, error, stage is not None
                                    )
                                    recovered = any(
                                        b.text.strip() or b.label == "page_image"
                                        for b in blocks
                                    )
                                    failures[item.unit.number] = (
                                        cause,
                                        str(error),
                                        recovered,
                                    )
                                    if cause == "blank_page":
                                        completed[item.unit.number] = ([], {}, [], [])
                                        continue
                            finalize_page(item, blocks)
                    self.timings["finalize_s"] += perf_counter() - started_at
                    fill_window()

            postprocess_start = perf_counter()
            # Assign document-wide IDs only after restoring source order.
            for unit in active:
                number = unit.number
                if number in failures:
                    cause, message, recovered = failures[number]
                    plan = plan.fallback(number, cause, message, recovered=recovered)
                page_elements, page_tables, page_diagrams, page_flags = completed.pop(
                    number
                )
                for element in page_elements:
                    if element.table_id:
                        table = page_tables[element.table_id]
                        table.id = f"tbl_{len(tables) + 1:04d}"
                        element.table_id = table.id
                        tables[table.id] = table
                for anchor, diagram in page_diagrams:
                    diagram.id = f"diag_{len(diagrams) + 1:04d}"
                    anchor.metadata["diagram_id"] = diagram.id
                    diagrams.append(diagram)
                elements.extend(page_elements)
                warnings.extend(page_flags)
            page_warnings.sort(key=lambda warning: int(warning["unit"].split(":")[1]))
            metadata = plan.metadata()
            for page_data in metadata["pages"]:
                page_data.update(page_info.get(page_data["number"], {}))
            all_pages = {page["number"]: page for page in metadata["pages"]}
            classify_text(elements)
            if media and media.recover_margin_text:
                recover_margin_text(elements, all_pages)
            tag_furniture(elements, all_pages)
            for figure in elements:
                if (
                    figure.type == "figure"
                    and figure.metadata["layout_label"]
                    not in FORMULA_LAYOUTS | {"table"}
                    and (labels := nearby_labels(figure, elements))
                ):
                    figure.metadata["inline_labels"] = labels
            elements = merge_paragraphs(
                elements, {id(element) for element, _ in warnings}
            )
            elements = merge_formula_numbers(elements)
            if media and media.order_numbered_pairs:
                order_numbered_pairs(elements)
            elements = absorb_table_figures(elements, tables)
            elements = filter_figure_noise(elements, all_pages)
            live_ids = {id(element) for element in elements}
            warnings = [
                (element, flags)
                for element, flags in warnings
                if id(element) in live_ids
            ]
            metadata["outline"] = order_elements(elements)
            link_tables(elements, tables)
            link_media(elements, tables)
            link_footnotes(elements, tables)
            non_technical = {
                number
                for number, info in all_pages.items()
                if info.get("is_non_technical_page")
            }
            if non_technical:
                for element in elements:
                    if element.page in non_technical:
                        element.metadata.pop("asset_path", None)
                        if element.table_id and element.table_id in tables:
                            tables[element.table_id].metadata.pop("asset_path", None)
                for diagram in diagrams:
                    if diagram.page in non_technical:
                        diagram.cropped_image = None
            self._record_warnings(metadata, warnings)
            metadata["warnings"].extend(page_warnings)
            text = " ".join(
                [
                    *(element.text for element in elements),
                    *(cell.text for table in tables.values() for cell in table.cells),
                ]
            )
            has_ja, has_en = _CJK.search(text), _LATIN.search(text)
            language = (
                "ja-en"
                if has_ja and has_en
                else "ja"
                if has_ja
                else "en"
                if has_en
                else "unknown"
            )
            ir = validate_ir_contract(
                UnifiedDocumentIR(
                    doc_id=source.stem.strip(),
                    doc_type="pdf",
                    source_file=source.name,
                    metadata=DocumentMetadata(
                        **metadata,
                        ir_schema_version="1.0",
                        language=language,
                        pages_or_slides=len(plan.units),
                        parser=(
                            getattr(self.runner, "parser_name", None)
                            or load_profile(DEFAULT_VLM_PROFILE).name
                            if self.runner
                            else "pdf-text-layer"
                        ),
                        **(
                            {"vlm_model": self.runner.model_name}
                            if self.runner and hasattr(self.runner, "model_name")
                            else {}
                        ),
                    ),
                    elements=elements,
                    tables=list(tables.values()),
                    diagrams=diagrams,
                )
            )
            if stage is not None:
                referenced = {
                    path
                    for path in (
                        *(element.metadata.get("asset_path") for element in elements),
                        *(
                            table.metadata.get("asset_path")
                            for table in tables.values()
                        ),
                    )
                    if isinstance(path, str)
                }
                kept = [
                    asset
                    for asset in stage.iterdir()
                    if f"assets/{asset.name}" in referenced
                ]
                if self.asset_dir.is_dir():
                    stem = re.escape(source.stem.strip())
                    asset_name = re.compile(
                        rf"{stem}_p[0-9]{{3,}}_(?:fig|tbl)[0-9]{{2,}}\.png"
                    )
                    for existing in self.asset_dir.glob("*.png"):
                        if (
                            asset_name.fullmatch(existing.name)
                            and f"assets/{existing.name}" not in referenced
                            and existing.is_file()
                        ):
                            existing.unlink()
                if kept:
                    self.asset_dir.mkdir(parents=True, exist_ok=True)
                    for asset in kept:
                        asset.replace(self.asset_dir / asset.name)
            self.timings["postprocess_s"] = perf_counter() - postprocess_start
            return ir

    @staticmethod
    def _record_warnings(
        metadata: dict, warnings: list[tuple[Element, set[str]]]
    ) -> None:
        for element, flags in warnings:
            unit = f"page:{element.page}"
            if element.confidence == 0 and not any(
                warning["code"] == "unreadable_page" and warning["unit"] == unit
                for warning in metadata["warnings"]
            ):
                metadata["warnings"].append(
                    {
                        "code": "unreadable_page",
                        "severity": "warning",
                        "unit": unit,
                        "element_id": element.id,
                        "message": "No usable text layer is available for this page.",
                    }
                )
            for code in sorted(flags):
                metadata["warnings"].append(
                    {
                        "code": code,
                        "severity": "warning",
                        "unit": unit,
                        "element_id": element.id,
                        "message": _WARNING_MESSAGES[code],
                    }
                )
