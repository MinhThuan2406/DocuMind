"""Pydantic schemas for `post/enrich` VLM extraction (Tables, Formulas, Charts, Diagrams, Pictures)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ComponentType = Literal["picture", "table", "formula", "chart", "diagram_json", "diagram_xml"]


# ---------------------------------------------------------------------------
# 1. Step 1 — Classify
# ---------------------------------------------------------------------------
class FigureRoute(BaseModel):
    """Step 1 lightweight image classification into 1 or more distinct component types."""

    components: list[ComponentType] = Field(
        min_length=1,
        description="Distinct component types present in the image (1 item for single-type figures; 2+ distinct items for composite panels)",
    )


# ---------------------------------------------------------------------------
# 2. Step 2 — Analyze (per-type flat schemas sent to LLM)
# ---------------------------------------------------------------------------
class FigureAnalysisTable(BaseModel):
    description: str = Field(description="Concise factual summary in the same language as the table")
    spatial_layout: str = Field(default="", description="Exact column count separated by vertical borders and row/header structure")
    tables: list[str] = Field(
        default_factory=list,
        description="Complete semantic HTML `<table>...</table>` for each table, preserving `<th>`, `rowspan`, `colspan`, and `<del>`",
    )
    struck_through: bool = Field(default=False)


class FigureAnalysisFormula(BaseModel):
    description: str = Field(description="Concise 1-2 sentence explanation in the same language as the context")
    formulas: list[str] = Field(
        default_factory=list,
        description="Pure LaTeX expression for each standalone formula without surrounding `$` or `$$`",
    )
    struck_through: bool = Field(default=False)


class FigureAnalysisPicture(BaseModel):
    description: str = Field(description="Concise factual visual description in the same language as the text inside the image")
    extracted_text: str = Field(default="", description="Verbatim text visible inside the image preserving reading order and `~~line~~` strikes")
    struck_through: bool = Field(default=False)


class FigureAnalysisChart(BaseModel):
    description: str = Field(description="Concise factual chart summary (type, title, units, main trend) in the image language")
    components: list[str] = Field(default_factory=list, description="Ordered list of chart subplots, axes, ticks, exact series values, and notes")
    spatial_layout: str = Field(default="", description="Subplot arrangement and axis layout")
    struck_through: bool = Field(default=False)


class FigureAnalysisDiagram(BaseModel):
    description: str = Field(description="Concise factual diagram summary in the image language")
    components: list[str] = Field(default_factory=list, description="Ordered list of every group and unique node with exact text, details, and icons")
    spatial_layout: str = Field(
        default="",
        description="Main flow direction (TD/LR/BT/RL), explicit group/node/edge counts, and structured Column/Row grid plan (Col1..N left-to-right, Row1..M top-to-bottom, noting any spanning blocks and nested containers)",
    )
    flow_and_topology: str = Field(default="", description="Execution flow, branches, feedback loops, and shared bus lines")
    arrows: list[str] = Field(default_factory=list, description="Every connection: source -> target, style, direction (uni/bi/none), color, label")
    component_styles: list[str] = Field(default_factory=list, description="Node shapes/kinds and visual conventions")
    color_palette: list[str] = Field(default_factory=list, description="Meaningful colors with approximate #hex codes for boxes, headers, arrows, or cross-outs")
    struck_through: bool = Field(default=False)


FIGURE_ANALYSIS_SCHEMAS: dict[str, type[BaseModel]] = {
    "table": FigureAnalysisTable,
    "formula": FigureAnalysisFormula,
    "picture": FigureAnalysisPicture,
    "chart": FigureAnalysisChart,
    "diagram_json": FigureAnalysisDiagram,
    "diagram_xml": FigureAnalysisDiagram,
}


# ---------------------------------------------------------------------------
# 3. Step 3 — Synthesize JSON (per-branch schemas sent to LLM)
# ---------------------------------------------------------------------------
class ChartSeries(BaseModel):
    name: str
    unit: str = ""
    series_type: str = ""
    values: list[str]


class ChartData(BaseModel):
    chart_type: str
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    y2_label: str = ""
    unit: str = ""
    labels: list[str] = Field(default_factory=list)
    series: list[ChartSeries] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    struck_through: bool = False


class DiagramGroup(BaseModel):
    id: str
    title: str
    parent_group_id: str = ""
    order: int = 0
    color: str = ""


class DiagramNode(BaseModel):
    id: str
    label: str
    kind: str = "process"
    group_id: str = ""
    order: int = 0
    color: str = ""
    details: list[str] = Field(default_factory=list)
    visual_note: str = ""
    struck_through: bool = False


class DiagramEdge(BaseModel):
    source: str
    target: str
    label: str = ""
    style: str = "solid"
    direction: str = "uni"
    color: str = ""
    order: int = 0


class DiagramData(BaseModel):
    diagram_type: str
    layout_direction: str = "TD"
    title: str = ""
    groups: list[DiagramGroup] = Field(default_factory=list)
    nodes: list[DiagramNode] = Field(default_factory=list)
    edges: list[DiagramEdge] = Field(default_factory=list)
    legend: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    struck_through: bool = False


class FigureSynthesisChart(BaseModel):
    charts: list[ChartData] = Field(default_factory=list)


class FigureSynthesisDiagram(BaseModel):
    diagrams_json: list[DiagramData] = Field(default_factory=list)


FIGURE_SYNTHESIS_SCHEMAS: dict[str, type[BaseModel]] = {
    "chart": FigureSynthesisChart,
    "diagram_json": FigureSynthesisDiagram,
}


# ---------------------------------------------------------------------------
# 4. Final Unified Output Schemas (stored in Unified JSON, NOT sent to LLM)
# ---------------------------------------------------------------------------
class EnrichmentTable(BaseModel):
    description: str = Field(description="Concise, factual summary in the EXACT same language as the document")


class EnrichmentFormula(BaseModel):
    description: str = Field(description="Concise 1-2 sentence explanation of the formula and its key variables")


class EnrichmentFigure(BaseModel):
    components: list[ComponentType] = Field(min_length=1)
    description: str
    extracted_text: str = ""
    tables: list[str] = Field(default_factory=list)
    formulas: list[str] = Field(default_factory=list)
    charts: list[ChartData] = Field(default_factory=list)
    diagrams_json: list[DiagramData] = Field(default_factory=list)
    diagrams_xml: list[str] = Field(default_factory=list)
    struck_through: bool = False
