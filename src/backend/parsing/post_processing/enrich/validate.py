"""Structural validators for `post/enrich` (`EnrichmentFigure` and Draw.io mxGraph XML)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from backend.parsing.post_processing.enrich.schema import EnrichmentFigure


_HTML_TAG_RE = re.compile(r"<(?:b|i|u|s|br|sub|sup|font|span|div)\b", re.IGNORECASE)


def _sanitize_xml(xml_str: str) -> str:
    """Deterministically fix common mxGraph XML slip-ups (root parent='1', missing html=1 on HTML labels)."""
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return xml_str
    changed = False
    for c in root.findall(".//mxCell"):
        if c.attrib.get("id") == "1" and c.attrib.get("parent") != "0":
            c.attrib["parent"] = "0"
            changed = True
        val = c.attrib.get("value") or ""
        if val and _HTML_TAG_RE.search(val):
            st = c.attrib.get("style") or ""
            if "html=1" not in st:
                c.attrib["style"] = (st.rstrip(";") + ";html=1;").lstrip(";")
                changed = True
    return ET.tostring(root, encoding="unicode") if changed else xml_str


def extract_xml(raw_text: str) -> str:
    """Extract and lightly sanitize `<mxGraphModel>...</mxGraphModel>` from raw VLM output."""
    text = (raw_text or "").strip()
    m = re.search(r"<mxGraphModel[\s\S]*?</mxGraphModel>", text)
    if m:
        return _sanitize_xml(m.group(0).strip())
    text = re.sub(r"^```(?:xml)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return _sanitize_xml(text.strip())


def validate_xml(xml_str: str) -> list[str]:
    """Validate Draw.io `<mxGraphModel>` XML syntax and graph integrity (returns list of errors)."""
    errors: list[str] = []
    if not (xml_str or "").strip():
        return ["Empty XML output."]

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError as exc:
        return [f"XML ParseError: {exc}"]

    if root.tag != "mxGraphModel":
        errors.append(f"Root tag must be <mxGraphModel>, got <{root.tag}>.")
    if root.find("root") is None:
        errors.append("Missing <root> element inside <mxGraphModel>.")

    cells = root.findall(".//mxCell")
    seen_ids: set[str] = set()
    dup_ids: set[str] = set()
    for c in cells:
        cid = c.attrib.get("id")
        if not cid:
            errors.append("Found <mxCell> missing required `id` attribute.")
            continue
        if cid in seen_ids:
            dup_ids.add(cid)
        seen_ids.add(cid)

    if dup_ids:
        errors.append(f"Duplicate mxCell id(s): {sorted(dup_ids)}.")
    if "0" not in seen_ids or "1" not in seen_ids:
        errors.append("Missing required root mxCell id='0' or id='1'.")

    for c in cells:
        cid = c.attrib.get("id", "")
        parent = c.attrib.get("parent")
        if cid == "1" and parent != "0":
            errors.append(f"Root mxCell id='1' must have parent='0', got parent={parent!r}.")
        elif cid and parent:
            if parent == cid:
                errors.append(f"mxCell {cid!r} cannot be its own parent (parent={parent!r}).")
            elif parent not in seen_ids:
                errors.append(f"mxCell {cid!r} references missing parent={parent!r}.")

    vertices = [c for c in cells if c.attrib.get("vertex") == "1"]
    edges = [c for c in cells if c.attrib.get("edge") == "1"]
    if not vertices:
        errors.append("No vertex (`vertex='1'`) mxCell found.")

    for v in vertices:
        vid = v.attrib.get("id", "?")
        geo = v.find("mxGeometry")
        if geo is None:
            errors.append(f"Vertex {vid!r} is missing <mxGeometry>.")
            continue
        for attr in ("width", "height"):
            raw_val = geo.attrib.get(attr)
            if raw_val is not None:
                try:
                    if float(raw_val) <= 0:
                        errors.append(f"Vertex {vid!r} has non-positive {attr}={raw_val!r}.")
                except ValueError:
                    errors.append(f"Vertex {vid!r} has non-numeric {attr}={raw_val!r}.")

    for e in edges:
        eid = e.attrib.get("id", "?")
        src = e.attrib.get("source")
        tgt = e.attrib.get("target")
        if src and src not in seen_ids:
            errors.append(f"Edge {eid!r} source={src!r} does not reference any existing mxCell id.")
        if tgt and tgt not in seen_ids:
            errors.append(f"Edge {eid!r} target={tgt!r} does not reference any existing mxCell id.")

    return errors


def validate_json(res: EnrichmentFigure) -> list[str]:
    """Validate `EnrichmentFigure` JSON branches (`chart`, `diagram_json`, multi-component) for structural integrity."""
    errors: list[str] = []
    if not (res.description or "").strip():
        errors.append("`description` must not be empty.")

    comps = set(res.components)
    if "diagram_json" in comps or res.diagrams_json:
        if not res.diagrams_json:
            errors.append("components includes 'diagram_json' but `diagrams_json` is empty.")
            return errors

        multi = len(res.diagrams_json) > 1
        for di, diag in enumerate(res.diagrams_json, start=1):
            pfx = f"Diagram #{di}: " if multi else ""
            g_ids: set[str] = set()
            for g in diag.groups:
                if g.id in g_ids:
                    errors.append(f"{pfx}Duplicate group id {g.id!r}.")
                g_ids.add(g.id)

            n_ids: set[str] = set()
            for n in diag.nodes:
                if n.id in n_ids or n.id in g_ids:
                    errors.append(f"{pfx}Duplicate/colliding node id {n.id!r}.")
                n_ids.add(n.id)

            if not n_ids:
                errors.append(f"{pfx}`diagrams_json` entry has empty `nodes`.")

            valid_ids = g_ids | n_ids
            for g in diag.groups:
                if g.parent_group_id:
                    if g.parent_group_id == g.id:
                        errors.append(f"{pfx}Group {g.id!r} cannot be its own parent_group_id.")
                    elif g.parent_group_id not in g_ids:
                        errors.append(f"{pfx}Group {g.id!r} references missing parent_group_id {g.parent_group_id!r}.")

            for n in diag.nodes:
                if n.group_id and n.group_id not in g_ids:
                    errors.append(f"{pfx}Node {n.id!r} references missing group_id {n.group_id!r}.")
                if not n.label.strip() and not n.visual_note.strip():
                    errors.append(f"{pfx}Node {n.id!r} has both empty `label` and empty `visual_note`.")

            _layout_dirs = {"TD", "LR", "BT", "RL"}
            if (diag.diagram_type or "").strip().upper() in _layout_dirs:
                errors.append(
                    f"{pfx}`diagram_type` must be a diagram kind (e.g. flowchart, architecture), not layout direction {diag.diagram_type!r}."
                )

            seen_edges: set[tuple[str, str, str, str, str]] = set()
            for e in diag.edges:
                if e.source not in valid_ids:
                    errors.append(f"{pfx}Edge source {e.source!r} not found in nodes/groups.")
                if e.target not in valid_ids:
                    errors.append(f"{pfx}Edge target {e.target!r} not found in nodes/groups.")
                if (e.label or "").strip().upper() in _layout_dirs and len(diag.nodes) >= 2:
                    errors.append(
                        f"{pfx}Edge {e.source!r}->{e.target!r} has layout direction token {e.label!r} as edge label."
                    )
                ekey = (e.source, e.target, (e.label or "").strip(), e.style, e.direction)
                if ekey in seen_edges:
                    errors.append(f"{pfx}Duplicate edge {e.source!r} -> {e.target!r} (label={e.label!r}).")
                seen_edges.add(ekey)

    if "chart" in comps or res.charts:
        if not res.charts:
            errors.append("components includes 'chart' but `charts` list is empty.")
        else:
            for ci, ch in enumerate(res.charts, start=1):
                if not ch.series:
                    errors.append(f"Chart #{ci} has no data series.")
                    continue
                n_lbl = len(ch.labels)
                for s in ch.series:
                    if n_lbl and len(s.values) != n_lbl:
                        errors.append(
                            f"Chart #{ci} series {s.name!r} has {len(s.values)} values, expected {n_lbl}."
                        )

    return errors
