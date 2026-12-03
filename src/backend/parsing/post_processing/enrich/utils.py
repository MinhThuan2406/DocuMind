"""Pure-Python converters for `post/enrich`: `xml_to_json` and `json_to_mermaid`."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET

from backend.parsing.post_processing.enrich.schema import (
    ChartData,
    DiagramData,
    DiagramEdge,
    DiagramGroup,
    DiagramNode,
)


def _parse_style(style_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (style_str or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _clean_html_label(val: str) -> str:
    txt = html.unescape(val or "")
    txt = re.sub(r"<br\s*/?>", " | ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


def xml_to_json(xml_str: str) -> DiagramData:
    """Deterministically parse Draw.io `<mxGraphModel>` XML into clean `DiagramData` for RAG."""
    root = ET.fromstring(xml_str)
    cells = root.findall(".//mxCell")

    vertex_cells = [c for c in cells if c.attrib.get("vertex") == "1"]
    parent_refs = {
        c.attrib.get("parent")
        for c in vertex_cells
        if c.attrib.get("parent") not in (None, "0", "1")
    }

    groups: list[DiagramGroup] = []
    nodes: list[DiagramNode] = []
    edges: list[DiagramEdge] = []

    g_order = n_order = e_order = 0
    for c in vertex_cells:
        cid = c.attrib.get("id", "")
        parent = c.attrib.get("parent", "1")
        label = _clean_html_label(c.attrib.get("value", ""))
        st = _parse_style(c.attrib.get("style", ""))
        color = st.get("fillColor", "")
        if color.lower() == "none":
            color = ""
        pgid = "" if parent in ("0", "1") else parent

        if cid in parent_refs or st.get("swimlane") == "1" or st.get("container") == "1":
            g_order += 1
            groups.append(DiagramGroup(id=cid, title=label, parent_group_id=pgid, order=g_order, color=color))
        else:
            n_order += 1
            style_raw = (c.attrib.get("style", "") or "").lower()
            kind = "decision" if "rhombus" in style_raw else ("data" if "cylinder" in style_raw else "process")
            nodes.append(DiagramNode(id=cid, label=label, kind=kind, group_id=pgid, order=n_order, color=color))

    for c in cells:
        if c.attrib.get("edge") != "1":
            continue
        src = c.attrib.get("source", "")
        tgt = c.attrib.get("target", "")
        if not src or not tgt:
            continue
        st = _parse_style(c.attrib.get("style", ""))
        end_arr = st.get("endArrow", "classic").lower()
        start_arr = st.get("startArrow", "none").lower()
        if end_arr == "none" and start_arr == "none":
            direction = "none"
        elif end_arr != "none" and start_arr != "none":
            direction = "bi"
        else:
            direction = "uni"
        color = st.get("strokeColor", "")
        if color.lower() == "none":
            color = ""
        e_order += 1
        edges.append(
            DiagramEdge(
                source=src,
                target=tgt,
                label=_clean_html_label(c.attrib.get("value", "")),
                style="dashed" if st.get("dashed") == "1" else "solid",
                direction=direction,
                color=color,
                order=e_order,
            )
        )

    return DiagramData(diagram_type="mxgraph_parsed", groups=groups, nodes=nodes, edges=edges)


def _parse_num_str(val: str) -> tuple[float, str] | None:
    """Validate numeric string and keep its exact unrounded decimal form (no :g rounding or scientific notation)."""
    cleaned = re.sub(r"[^0-9.\-]", "", str(val or "").replace(",", ""))
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned), cleaned
    except ValueError:
        return None


def _safe_mermaid_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", (raw_id or "").strip()) or "node"
    if cleaned.lower() == "end" or cleaned[0].isdigit():
        cleaned = f"id_{cleaned}"
    return cleaned


def _format_mermaid_node(n: DiagramNode, indent: str = "    ") -> str:
    nid = _safe_mermaid_id(n.id)
    parts = [n.label] + list(n.details)
    safe_lbl = "<br/>".join(p.replace('"', "'") for p in parts if p)
    kind = (n.kind or "process").strip().lower()
    if kind == "decision":
        return f'{indent}{nid}{{"{safe_lbl}"}}'
    if kind in ("start", "end"):
        return f'{indent}{nid}(["{safe_lbl}"])'
    if kind == "data":
        return f'{indent}{nid}[("{safe_lbl}")]'
    return f'{indent}{nid}["{safe_lbl}"]'


def _mermaid_arrow(style: str, direction: str) -> str:
    if style == "dashed":
        return {"uni": "-.->", "bi": "<-.->", "none": "-.-"}.get(direction, "-.->")
    return {"uni": "-->", "bi": "<-->", "none": "---"}.get(direction, "-->")


_COMPLEX_CHART_KEYWORDS = ("stacked", "grouped", "clustered", "dual", "scatter", "box", "heat", "radar", "bubble")


def _chart_to_mermaid(chart: ChartData) -> str | None:
    if not chart.labels or not chart.series:
        return None
    ctype = chart.chart_type.strip().lower()
    if any(k in ctype for k in _COMPLEX_CHART_KEYWORDS):
        return None
    safe_title = (chart.title or "").replace('"', "'")

    if "pie" in ctype:
        if len(chart.series) != 1 or len(chart.labels) > 8:
            return None
        s0 = chart.series[0]
        parsed = [_parse_num_str(v) for v in s0.values[: len(chart.labels)]]
        if len(parsed) != len(chart.labels) or any(p is None or p[0] < 0 for p in parsed):
            return None
        lines = [f'pie title "{safe_title}"' if safe_title else "pie"]
        for lbl, p in zip(chart.labels, parsed):
            assert p is not None
            lines.append(f'    "{lbl.replace(chr(34), chr(39))}" : {p[1]}')
        return "\n".join(lines)

    if any(k in ctype for k in ("bar", "line", "area")) and not chart.y2_label:
        if len(chart.labels) > 12 or len(chart.series) > 2:
            return None
        if len(chart.series) == 2:
            stypes = {s.series_type for s in chart.series}
            if stypes != {"bar", "line"}:
                return None

        parsed_series = []
        for s in chart.series:
            parsed = [_parse_num_str(v) for v in s.values[: len(chart.labels)]]
            if len(parsed) != len(chart.labels) or any(p is None for p in parsed):
                return None
            parsed_series.append((s, [p[1] for p in parsed if p is not None]))
        x_labels = ", ".join(f'"{l.replace(chr(34), chr(39))}"' for l in chart.labels)
        y_title = (chart.y_label or chart.unit or "Value").replace('"', "'")
        lines = ["xychart-beta"]
        if safe_title:
            lines.append(f'    title "{safe_title}"')
        lines.append(f"    x-axis [{x_labels}]")
        lines.append(f'    y-axis "{y_title}"')
        default_kind = "line" if ("line" in ctype or "area" in ctype) else "bar"
        for s, num_strs in parsed_series:
            plot_kind = s.series_type if s.series_type in ("bar", "line") else default_kind
            vals = ", ".join(num_strs)
            lines.append(f"    {plot_kind} [{vals}]")
        return "\n".join(lines)
    return None


def _diagram_to_mermaid(diagram: DiagramData) -> str | None:
    if not diagram.nodes:
        return None
    lines = [f"flowchart {diagram.layout_direction}"]
    sorted_groups = [g for _, g in sorted(enumerate(diagram.groups), key=lambda t: (t[1].order or 10**9, t[0]))]
    sorted_nodes = [n for _, n in sorted(enumerate(diagram.nodes), key=lambda t: (t[1].order or 10**9, t[0]))]
    sorted_edges = [e for _, e in sorted(enumerate(diagram.edges), key=lambda t: (t[1].order or 10**9, t[0]))]

    group_ids = {g.id for g in sorted_groups}
    nodes_by_group: dict[str, list[DiagramNode]] = {}
    for n in sorted_nodes:
        gid = n.group_id if n.group_id in group_ids else ""
        nodes_by_group.setdefault(gid, []).append(n)
    children_by_group: dict[str, list[DiagramGroup]] = {}
    for g in sorted_groups:
        pgid = g.parent_group_id if (g.parent_group_id in group_ids and g.parent_group_id != g.id) else ""
        children_by_group.setdefault(pgid, []).append(g)

    visited: set[str] = set()

    def _emit_group(g: DiagramGroup, depth: int) -> None:
        if g.id in visited or depth > 6:
            return
        visited.add(g.id)
        ind = "    " * depth
        safe_t = g.title.replace('"', "'")
        lines.append(f'{ind}subgraph {_safe_mermaid_id(g.id)}["{safe_t}"]')
        for n in nodes_by_group.get(g.id, []):
            lines.append(_format_mermaid_node(n, indent=ind + "    "))
        for child_g in children_by_group.get(g.id, []):
            _emit_group(child_g, depth + 1)
        lines.append(f"{ind}end")

    for root_g in children_by_group.get("", []):
        _emit_group(root_g, 1)
    for g in sorted_groups:
        if g.id not in visited:
            _emit_group(g, 1)
    for n in nodes_by_group.get("", []):
        lines.append(_format_mermaid_node(n, indent="    "))

    for e in sorted_edges:
        arrow = _mermaid_arrow(e.style, e.direction)
        src_id, tgt_id = _safe_mermaid_id(e.source), _safe_mermaid_id(e.target)
        if e.label:
            safe_el = e.label.replace('"', "'")
            lines.append(f'    {src_id} {arrow}|"{safe_el}"| {tgt_id}')
        else:
            lines.append(f"    {src_id} {arrow} {tgt_id}")

    for idx, e in enumerate(sorted_edges):
        if e.color and " " not in e.color.strip():
            lines.append(f"    linkStyle {idx} stroke:{e.color.strip()},stroke-width:2px")

    return "\n".join(lines)


def json_to_mermaid(data: DiagramData | ChartData) -> str | None:
    """Convert `DiagramData` or Mermaid-compatible `ChartData` into Mermaid code (no fenced ``` wrapper)."""
    if isinstance(data, DiagramData):
        return _diagram_to_mermaid(data)
    if isinstance(data, ChartData):
        return _chart_to_mermaid(data)
    raise TypeError(f"Unsupported type for json_to_mermaid: {type(data).__name__}")
