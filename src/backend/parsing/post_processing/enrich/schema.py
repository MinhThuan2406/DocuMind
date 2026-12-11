"""Pydantic schemas for `post/enrich` VLM extraction (Tables, Charts, Diagrams, Pictures)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ImageType = Literal["picture", "table", "formula", "chart", "diagram_json", "diagram_xml", "composite"]


class Analysis(BaseModel):
    """Step 1 intermediate JSON description & routing following VCG-Bench (arXiv:2605.15677v1)."""
    image_type: ImageType
    overview: str = Field(
        description="Concise factual summary, title, main purpose, and explicit counts (groups/nodes/edges or chart series/categories) in the EXACT same language as the text inside the image (or English if no text)"
    )
    components: list[str] = Field(default_factory=list, description="Ordered list of every node/group/chart-series/section with exact text, details, and icons")
    spatial_layout: str = Field(default="", description="Main flow direction (TD/LR/BT/RL), columns/rows, nested containers, and relative positions")
    flow_and_topology: str = Field(default="", description="Overall execution flow, branches, feedback loops, and shared bus lines (e.g. colored connectors)")
    arrows: list[str] = Field(default_factory=list, description="Every connection: source -> target, style (solid/dashed), direction (uni/bi/none), color, label")
    component_styles: list[str] = Field(default_factory=list, description="Shapes/kinds (decision diamond, cylinder, visual icon) or chart type details")
    color_palette: list[str] = Field(default_factory=list, description="Meaningful colors used for boxes, headers, or arrows and what they highlight")
    extracted_text: str = Field(default="", description="Verbatim text visible inside a 'picture' (screenshot, poster, sign), else empty")
    table_html: str = Field(default="", description="Clean semantic HTML `<table>...</table>` (preserving `<th>`, `rowspan`, `colspan`) ONLY when image_type == 'table', else empty")
    formula_latex: str = Field(default="", description="Pure LaTeX expression (without surrounding `$` or `$$`) ONLY when image_type == 'formula', else empty")
    struck_through: bool = Field(default=False, description="True if the entire table, formula, diagram, chart, or picture is crossed out with an X or strike lines")


class ChartSeries(BaseModel):
    name: str = Field(description="Series / legend name")
    unit: str = Field(default="", description="Series-specific unit if different from chart.unit (e.g. dual-axis)")
    series_type: Literal["bar", "line"] | None = Field(
        default=None,
        description="Optional per-series plot type ('bar' or 'line') for combo charts, else null",
    )
    values: list[str] = Field(description="Values aligned 1-to-1 with `labels` (keep units/numbers as strings)")


class ChartData(BaseModel):
    chart_type: str = Field(
        description="e.g. bar, grouped_bar, stacked_bar, line, area, pie, donut, combo_bar_line, dual_axis, scatter, bubble, boxplot, heatmap, radar, waterfall"
    )
    title: str = Field(default="", description="Chart or subplot title if visible")
    x_label: str = Field(default="", description="X-axis label if visible")
    y_label: str = Field(default="", description="Primary Y-axis label if visible")
    y2_label: str = Field(default="", description="Secondary Y-axis label if dual-axis, else empty")
    unit: str = Field(default="", description="Primary unit of measurement if visible, e.g. %, USD, ms")
    labels: list[str] = Field(default_factory=list, description="Category / X-axis tick labels")
    series: list[ChartSeries] = Field(default_factory=list, description="Data series")
    notes: list[str] = Field(default_factory=list, description="Annotations, threshold lines, or source footnotes if visible")
    struck_through: bool = Field(
        default=False,
        description="True if the entire chart/subplot is crossed out by an X or strike line",
    )


class DiagramGroup(BaseModel):
    id: str = Field(description="Short ASCII group id, e.g. G1, G2")
    title: str = Field(description="Group / container / subgraph title")
    parent_group_id: str = Field(default="", description="Parent group id if nested, else empty")
    order: int = Field(default=0, description="1-based reading order matching the original layout")
    color: str = Field(default="", description="Distinct fill/border color name or hex if meaningful, else empty")


class DiagramNode(BaseModel):
    id: str = Field(description="Short ASCII identifier, e.g. N1, N2")
    label: str = Field(description="Exact text label inside the node (or short name if purely visual)")
    kind: str = Field(default="process", description="e.g. start, end, process, decision, data, operator, visual")
    group_id: str = Field(default="", description="Containing group id if inside a group, else empty")
    order: int = Field(default=0, description="1-based reading/execution order matching the original layout")
    color: str = Field(default="", description="Distinct fill color name or hex if meaningful (e.g. red, green, yellow), else empty")
    details: list[str] = Field(default_factory=list, description="Sub-items, UML/ER attributes or methods, or bullet lines inside this node")
    visual_note: str = Field(default="", description="Short note for any icon, embedded image, screenshot, or mini-chart inside this node, else empty")
    struck_through: bool = Field(
        default=False,
        description="True if this node is crossed out or struck through by a cancellation line/X",
    )


class DiagramEdge(BaseModel):
    source: str = Field(description="Source node or group id")
    target: str = Field(description="Target node or group id")
    label: str = Field(default="", description="Edge/arrow label if any")
    style: Literal["solid", "dashed"] = Field(default="solid")
    direction: Literal["uni", "bi", "none"] = Field(
        default="uni",
        description="'uni' for 1-way arrow, 'bi' for 2-way arrow, 'none' for plain undirected line WITHOUT arrowheads",
    )
    color: str = Field(default="", description="Distinct line/arrow color name or hex if meaningful (e.g. red), else empty")
    order: int = Field(default=0, description="1-based flow/sequence order matching the original layout")


class DiagramData(BaseModel):
    diagram_type: str = Field(description="e.g. flowchart, architecture, sequence, uml_class, erd, mindmap")
    layout_direction: Literal["TD", "LR", "BT", "RL"] = Field(
        default="TD",
        description="Main flow direction of the original diagram: 'TD' (top-down), 'LR' (left-to-right), 'BT', or 'RL'",
    )
    title: str = Field(default="", description="Diagram title if visible")
    groups: list[DiagramGroup] = Field(default_factory=list, description="Container / subgraph groups")
    nodes: list[DiagramNode] = Field(default_factory=list)
    edges: list[DiagramEdge] = Field(default_factory=list)
    legend: list[str] = Field(default_factory=list, description="Legend / symbol explanations if visible")
    notes: list[str] = Field(default_factory=list, description="Callout notes or footnotes outside the main flow")
    struck_through: bool = Field(
        default=False,
        description="True if the entire diagram is crossed out by a large X or cancellation line",
    )


class TableEnrichment(BaseModel):
    description: str = Field(description="Concise, factual summary in the EXACT same language as the document")


class FormulaEnrichment(BaseModel):
    description: str = Field(description="Concise 1-2 sentence explanation of the formula and its key variables")


class ImageEnrichment(BaseModel):
    image_type: ImageType
    description: str = Field(
        description="Concise, factual summary in the EXACT same language as the text inside the image (or English if no text)"
    )
    extracted_text: str = Field(
        default="",
        description="Verbatim text visible inside a 'picture' (e.g. screenshot, poster, sign, text slide), else empty",
    )
    table_html: str = Field(
        default="",
        description="Populate ONLY when image_type == 'table': clean semantic HTML `<table>...</table>`",
    )
    formula_latex: str = Field(
        default="",
        description="Populate ONLY when image_type == 'formula': pure LaTeX expression without surrounding `$`",
    )
    tables: list[str] = Field(
        default_factory=list,
        description="Populate ONLY when image_type == 'composite': list of semantic HTML `<table>...</table>` extracted from the image",
    )
    formulas: list[str] = Field(
        default_factory=list,
        description="Populate ONLY when image_type == 'composite': list of pure LaTeX expressions (without surrounding `$`) extracted from the image",
    )
    charts: list[ChartData] = Field(
        default_factory=list,
        description="Populate when image_type is 'chart' or 'composite' (1 item per chart/subplot)",
    )
    diagram_json: DiagramData | None = Field(
        default=None,
        description="Populate when image_type is 'diagram_json' or 'composite' (if a diagram is present), else null",
    )
    diagram_xml: str | None = Field(
        default=None,
        description="Leave null during JSON extraction (populated only by the XML branch)",
    )
    struck_through: bool = Field(
        default=False,
        description="True if the entire visual/panel is crossed out by a large X or cancellation line",
    )
