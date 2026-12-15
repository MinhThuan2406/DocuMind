"""Figure rendering for `post_processing/render` (`table`, `formula`, `chart`, `diagram_json`, `diagram_xml`, `picture`, `composite`)."""

from __future__ import annotations

from typing import Any, Literal

from backend.parsing.post_processing.render.formula import sanitize_latex
from backend.parsing.post_processing.render.table import render_table

RenderMode = Literal["index", "preview"]


def _chart_to_md_table(ch: dict[str, Any]) -> str:
    lines: list[str] = []
    title = (ch.get("title") or "").strip()
    ctype = (ch.get("chart_type") or "chart").strip()
    header_title = f"**{title}** ({ctype})" if title else f"**Chart ({ctype})**"
    unit = (ch.get("unit") or "").strip()
    y2 = (ch.get("y2_label") or "").strip()
    if unit:
        header_title += f" — Unit: {unit}"
    if y2:
        header_title += f" | Secondary Y: {y2}"
    lines.append(header_title)

    labels = ch.get("labels") or []
    series = ch.get("series") or []
    if labels and series:
        col0 = (ch.get("x_label") or "Category").strip()
        cols = [col0] + [f"{s['name']} ({s['unit']})" if s.get("unit") else s.get("name", "") for s in series]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for i, lbl in enumerate(labels):
            vals = [s["values"][i] if i < len(s.get("values") or []) else "" for s in series]
            lines.append("| " + " | ".join([str(lbl)] + [str(v) for v in vals]) + " |")

    notes = ch.get("notes") or []
    if notes:
        lines.append("**Notes:** " + "; ".join(str(n) for n in notes))
    return "\n".join(lines)


def _diagram_to_indexing_md(diag: dict[str, Any]) -> str:
    """Render clean, ID-free, deduplicated groups + nodes + connections for RAG indexing."""
    groups = sorted(enumerate(diag.get("groups") or []), key=lambda t: (t[1].get("order") or 10**9, t[0]))
    nodes = sorted(enumerate(diag.get("nodes") or []), key=lambda t: (t[1].get("order") or 10**9, t[0]))
    edges = sorted(enumerate(diag.get("edges") or []), key=lambda t: (t[1].get("order") or 10**9, t[0]))

    id_to_label: dict[str, str] = {}
    valid_nodes: list[dict[str, Any]] = []
    for _, g in groups:
        gt = (g.get("title") or "").strip()
        if g.get("id") and gt:
            id_to_label[g["id"]] = gt

    for _, n in nodes:
        lbl = (n.get("label") or "").strip()
        vnote = (n.get("visual_note") or "").strip()
        if not lbl and not vnote:
            continue
        display = lbl or f"[Visual: {vnote}]"
        if n.get("id"):
            id_to_label[n["id"]] = display
        valid_nodes.append(n)

    parts: list[str] = []

    if groups:
        g_lines = ["**Groups:**"]
        for _, g in groups:
            gid = g.get("id", "")
            gtitle = (g.get("title") or "").strip()
            if not gtitle:
                continue
            members = [
                (n.get("label") or "").strip()
                for n in valid_nodes
                if n.get("group_id") == gid and (n.get("label") or "").strip()
            ]
            g_lines.append(f"- {gtitle}: {', '.join(members)}" if members else f"- {gtitle}")
        if len(g_lines) > 1:
            parts.append("\n".join(g_lines))

    detail_lines: list[str] = []
    for n in valid_nodes:
        lbl = (n.get("label") or "").strip()
        details = [str(d).strip() for d in (n.get("details") or []) if str(d).strip()]
        vnote = (n.get("visual_note") or "").strip()
        if details or vnote:
            extra = "; ".join(details + ([f"visual: {vnote}"] if vnote else []))
            detail_lines.append(f"- {lbl or 'Item'}: {extra}")
    if detail_lines:
        parts.append("**Details:**\n" + "\n".join(detail_lines))

    seen_edges: set[tuple[str, str, str, str]] = set()
    conn_lines: list[str] = []
    for _, e in edges:
        src_lbl = id_to_label.get(e.get("source", ""))
        tgt_lbl = id_to_label.get(e.get("target", ""))
        if not src_lbl or not tgt_lbl:
            continue
        elbl = (e.get("label") or "").strip()
        direction = e.get("direction", "uni")
        key = (src_lbl, tgt_lbl, elbl, direction)
        if key in seen_edges:
            continue
        seen_edges.add(key)

        if direction == "none":
            arrow = f"--({elbl})--" if elbl else "---"
        elif direction == "bi":
            arrow = f"<--({elbl})-->" if elbl else "<-->"
        else:
            arrow = f"--({elbl})-->" if elbl else "-->"
        conn_lines.append(f"- [{src_lbl}] {arrow} [{tgt_lbl}]")

    if conn_lines:
        parts.append("**Connections:**\n" + "\n".join(conn_lines))

    if diag.get("legend"):
        parts.append("**Legend:** " + "; ".join(str(x) for x in diag["legend"]))
    if diag.get("notes"):
        parts.append("**Notes:** " + "; ".join(str(x) for x in diag["notes"]))

    return "\n\n".join(parts)


def render_figure(payload: dict[str, Any], enrichment: dict[str, Any] | None, mode: RenderMode) -> str:
    """Render a Unified JSON `figure` block for `index` or `preview` mode."""
    caption = (payload.get("caption") or "").strip()
    img_path = (payload.get("image_path") or "").strip()
    parts: list[str] = []

    if not enrichment:
        external_src = (payload.get("external_src") or "").strip()
        if mode == "preview" and img_path:
            img_md = f"![{caption}]({img_path})"
            return f"{img_md}\n\n*{caption}*" if caption else img_md
        if external_src and not img_path:
            label = caption or external_src
            return f"[External image: {label}]({external_src})"
        return f"**{caption}**" if caption else ""

    itype = enrichment.get("image_type", "picture")
    desc = (enrichment.get("description") or "").strip()

    if mode == "index":
        if caption:
            parts.append(f"**{caption}**")
        if desc:
            parts.append(desc)

        if itype == "table":
            tbl_html = (enrichment.get("table_html") or "").strip()
            if tbl_html:
                has_merged = "rowspan" in tbl_html.lower() or "colspan" in tbl_html.lower()
                tbl_md = render_table(
                    {"caption": "", "html": tbl_html, "markdown": "", "has_merged_cells": has_merged},
                    None,
                    "index",
                )
                if tbl_md:
                    parts.append(tbl_md)

        if itype == "formula":
            latex = sanitize_latex(enrichment.get("formula_latex") or "")
            if latex:
                parts.append(f"$$\n{latex}\n$$")

        if itype == "chart":
            for ch in enrichment.get("charts") or []:
                parts.append(_chart_to_md_table(ch))

        if itype in ("diagram_json", "diagram_xml"):
            diag = enrichment.get("diagram_json")
            if isinstance(diag, dict):
                diag_md = _diagram_to_indexing_md(diag)
                if diag_md:
                    parts.append(diag_md)

        if itype == "picture":
            ext_txt = (enrichment.get("extracted_text") or "").strip()
            if ext_txt:
                parts.append(f"**Extracted Text:**\n{ext_txt}")

        if itype == "composite":
            all_tables = list(enrichment.get("tables") or [])
            if (enrichment.get("table_html") or "").strip():
                all_tables.insert(0, enrichment["table_html"])
            for tbl_html in all_tables:
                th = (tbl_html or "").strip()
                if th:
                    has_merged = "rowspan" in th.lower() or "colspan" in th.lower()
                    tbl_md = render_table({"caption": "", "html": th, "markdown": "", "has_merged_cells": has_merged}, None, "index")
                    if tbl_md:
                        parts.append(tbl_md)
            all_formulas = list(enrichment.get("formulas") or [])
            if (enrichment.get("formula_latex") or "").strip():
                all_formulas.insert(0, enrichment["formula_latex"])
            for raw_f in all_formulas:
                latex = sanitize_latex(raw_f or "")
                if latex:
                    parts.append(f"$$\n{latex}\n$$")
            for ch in enrichment.get("charts") or []:
                parts.append(_chart_to_md_table(ch))
            diag = enrichment.get("diagram_json")
            if isinstance(diag, dict):
                diag_md = _diagram_to_indexing_md(diag)
                if diag_md:
                    parts.append(diag_md)
            ext_txt = (enrichment.get("extracted_text") or "").strip()
            if ext_txt:
                parts.append(f"**Extracted Text:**\n{ext_txt}")

        return "\n\n".join(parts)

    if mode == "preview":
        if itype == "table":
            tbl_html = (enrichment.get("table_html") or "").strip()
            if tbl_html:
                has_merged = "rowspan" in tbl_html.lower() or "colspan" in tbl_html.lower()
                return render_table(
                    {"caption": caption, "html": tbl_html, "markdown": "", "has_merged_cells": has_merged},
                    None,
                    "preview",
                )
            return f"![{caption}]({img_path})" if img_path else ""

        if itype == "formula":
            latex = sanitize_latex(enrichment.get("formula_latex") or "")
            if latex:
                return f"$$\n{latex}\n$$"
            return f"![{caption}]({img_path})" if img_path else ""

        if itype == "chart":
            charts = enrichment.get("charts") or []
            mmds = enrichment.get("chart_mermaid") or []
            rendered_mmds = [f"```mermaid\n{m}\n```" for m in mmds if m]
            if rendered_mmds and len(rendered_mmds) == len(charts):
                parts.extend(rendered_mmds)
            elif img_path:
                parts.append(f"![{caption}]({img_path})")
            if caption and parts:
                parts.append(f"*{caption}*")
            return "\n\n".join(parts)

        if itype == "diagram_json":
            mmd = enrichment.get("diagram_mermaid")
            if mmd:
                parts.append(f"```mermaid\n{mmd}\n```")
            elif img_path:
                parts.append(f"![{caption}]({img_path})")
            diag = enrichment.get("diagram_json") or {}
            if diag.get("legend"):
                parts.append("**Legend:** " + "; ".join(str(x) for x in diag["legend"]))
            if diag.get("notes"):
                parts.append("**Notes:** " + "; ".join(str(x) for x in diag["notes"]))
            if caption and parts:
                parts.append(f"*{caption}*")
            return "\n\n".join(parts)

        if itype == "diagram_xml":
            raw_xml = (enrichment.get("diagram_xml") or "").strip()
            if raw_xml:
                parts.append(f"```mxgraph\n{raw_xml}\n```")
            elif img_path:
                parts.append(f"![{caption}]({img_path})")
            if caption and parts:
                parts.append(f"*{caption}*")
            return "\n\n".join(parts)

        # picture & composite
        if img_path:
            parts.append(f"![{caption}]({img_path})")
        if caption and parts:
            parts.append(f"*{caption}*")
        return "\n\n".join(parts)

    return ""
