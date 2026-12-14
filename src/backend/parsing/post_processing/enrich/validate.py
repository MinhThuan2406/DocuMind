"""Structural validators for `post/enrich` (`ImageEnrichment` and Draw.io mxGraph XML)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from backend.parsing.post_processing.enrich.schema import ImageEnrichment


def extract_xml(raw_text: str) -> str:
    """Extract `<mxGraphModel>...</mxGraphModel>` from raw VLM output."""
    text = (raw_text or "").strip()
    m = re.search(r"<mxGraphModel[\s\S]*?</mxGraphModel>", text)
    if m:
        return m.group(0).strip()
    text = re.sub(r"^```(?:xml)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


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


def validate_json(res: ImageEnrichment) -> list[str]:
    """Validate `ImageEnrichment` JSON branches (`chart`, `diagram_json`) for structural integrity."""
    errors: list[str] = []
    if not (res.description or "").strip():
        errors.append("`description` must not be empty.")

    if res.image_type == "diagram_json" or (res.image_type == "composite" and res.diagram_json is not None):
        if not res.diagram_json:
            errors.append("image_type is 'diagram_json' but `diagram_json` is null.")
            return errors

        g_ids: set[str] = set()
        for g in res.diagram_json.groups:
            if g.id in g_ids:
                errors.append(f"Duplicate group id {g.id!r}.")
            g_ids.add(g.id)

        n_ids: set[str] = set()
        for n in res.diagram_json.nodes:
            if n.id in n_ids or n.id in g_ids:
                errors.append(f"Duplicate/colliding node id {n.id!r}.")
            n_ids.add(n.id)

        if not n_ids:
            errors.append("`diagram_json.nodes` is empty.")

        valid_ids = g_ids | n_ids
        for g in res.diagram_json.groups:
            if g.parent_group_id:
                if g.parent_group_id == g.id:
                    errors.append(f"Group {g.id!r} cannot be its own parent_group_id.")
                elif g.parent_group_id not in g_ids:
                    errors.append(f"Group {g.id!r} references missing parent_group_id {g.parent_group_id!r}.")

        for n in res.diagram_json.nodes:
            if n.group_id and n.group_id not in g_ids:
                errors.append(f"Node {n.id!r} references missing group_id {n.group_id!r}.")
            if not n.label.strip() and not n.visual_note.strip():
                errors.append(f"Node {n.id!r} has both empty `label` and empty `visual_note`.")

        _LAYOUT_DIRS = {"TD", "LR", "BT", "RL"}
        if (res.diagram_json.diagram_type or "").strip().upper() in _LAYOUT_DIRS:
            errors.append(
                f"`diagram_type` must be a diagram kind (e.g. flowchart, architecture), not layout direction {res.diagram_json.diagram_type!r}."
            )

        seen_edges: set[tuple[str, str, str, str, str]] = set()
        for e in res.diagram_json.edges:
            if e.source not in valid_ids:
                errors.append(f"Edge source {e.source!r} not found in nodes/groups.")
            if e.target not in valid_ids:
                errors.append(f"Edge target {e.target!r} not found in nodes/groups.")
            if (e.label or "").strip().upper() in _LAYOUT_DIRS and len(res.diagram_json.nodes) >= 2:
                errors.append(
                    f"Edge {e.source!r}->{e.target!r} has layout direction token {e.label!r} as edge label."
                )
            ekey = (e.source, e.target, (e.label or "").strip(), e.style, e.direction)
            if ekey in seen_edges:
                errors.append(f"Duplicate edge {e.source!r} -> {e.target!r} (label={e.label!r}).")
            seen_edges.add(ekey)

    if res.image_type == "chart" or (res.image_type == "composite" and res.charts):
        if not res.charts:
            errors.append("image_type is 'chart' but `charts` list is empty.")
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

    if res.image_type == "composite":
        has_any = bool(
            res.tables or res.formulas or res.charts or res.diagram_json or (res.extracted_text or "").strip()
        )
        if not has_any:
            errors.append("image_type is 'composite' but all component fields (`tables`, `formulas`, `charts`, `diagram_json`, `extracted_text`) are empty.")

    return errors
