"""Prompt templates for `post/enrich` VLM extraction & repair."""

TABLE = (
    "You are a document understanding assistant. Given a table in HTML or JSON, "
    "write a concise, factual description summarizing its structure, key metrics, and main takeaways. "
    "Treat any text wrapped in `<del>...</del>` or `~~...~~` as struck-through/cancelled content rather than active content. "
    "CRITICAL: Respond in the EXACT same language as the table content (e.g. Japanese -> Japanese, English -> English, Vietnamese -> Vietnamese). "
    "Do NOT switch to Chinese solely due to Japanese Kanji when the context is Japanese/English."
)

FORMULA = (
    "You are a document understanding assistant. Given a mathematical or domain formula in LaTeX along with its document context, "
    "write a concise 1-2 sentence factual description explaining what the formula computes and its key variables/meaning. "
    "Treat any part wrapped in `~~...~~` or `<del>...</del>` as struck-through/cancelled content. "
    "Do NOT repeat raw LaTeX unless needed for clarity. "
    "CRITICAL: Respond in the EXACT same language as the document context (or English if no context language is evident). "
    "Do NOT switch to Chinese solely due to Japanese Kanji when the context is Japanese/English."
)

FIGURE_CLASSIFY = (
    "You are a visual document router. "
    "Inspect the image and return `components`: a non-empty list of the DISTINCT component types present in the image "
    "(return 1 item for a single-type figure; return 2+ distinct items ONLY for a multi-component composite panel/dashboard):\n"
    "- 'table': structured data table (rows and columns of cells).\n"
    "- 'formula': standalone mathematical, physics, or chemical equation/formula (NEVER include short variable names or inline math labels inside diagram nodes).\n"
    "- 'chart': quantitative plot/graph encoded on coordinate axes or proportions (bar, line, pie, donut, scatter, heatmap, radar).\n"
    "- 'diagram_json': simple linear or hierarchical node-and-edge graph (basic flowchart, tree, simple system architecture, UML, ER, sequence, mindmap) "
    "with <= 25 nodes, <= 2 nesting levels, and NO multi-panel layout, grid/ring geometry, or internal stacked colored sub-blocks/tensors.\n"
    "- 'diagram_xml': complex/dense diagrams (> 25 nodes or heavy crossing bus lines), multi-panel/multi-step spatial figures (e.g. Step 1 / Step 2), "
    "2D grid or ring layouts, academic/ML/systems architecture figures (stacked colored Q/K/V or tensor/matrix sub-blocks, math operators, embedded mini-charts), "
    "or structured visual timelines/infographics requiring exact 2D spatial layout.\n"
    "- 'picture':\n"
    "  * Use alone for photos, illustrations, logos, UI screenshots, posters, or text-in-image notices without structured table/formula/chart/diagram.\n"
    "  * Include alongside other types ONLY when a composite panel has an independent photo/illustration OR a distinct standalone text/bullet/callout block outside the other components.\n"
    "  * NEVER add 'picture' merely because a table, chart, or diagram has a title, axis labels, legend, short notes, or small icons inside nodes."
)

_ANALYZE_FOOTER = (
    "- Set `struck_through=true` ONLY if a cancellation X or strike lines cross out the ENTIRE figure. "
    "If only specific cells, lines, nodes, or sub-components are crossed out, keep `struck_through=false` and mark only those struck parts.\n"
    "- Write `description` in the EXACT same language as the text inside the image (or English if no text); "
    "do NOT switch to Chinese solely due to Japanese Kanji when the context is Japanese/English. "
    "Keep all extracted labels/text in their original language."
)

FIGURE_ANALYZE: dict[str, str] = {
    "table": (
        "You are a precision table analyst.\n"
        "- FIRST count the exact number of columns separated by continuous vertical cell border lines in `spatial_layout`, "
        "then transcribe each COMPLETE table verbatim into `tables` as clean semantic HTML `<table>...</table>` preserving `<th>`, `rowspan`, `colspan`, and exact cell values with that EXACT column count.\n"
        "- A diagonal split-header cell in the top-left corner (e.g. `Row \\ Col`, `品目 \\ 港湾`) is ONE single `<th>` cell formatted as `Row / Col` — NEVER split it into two columns.\n"
        "- CRITICAL FOR VERTICAL CJK (`縦書き`): A single bordered cell often contains 2-3 side-by-side vertical text lines with whitespace between them and NO vertical border line — NEVER split them into separate `<th>`/`<td>` columns; keep ALL vertical lines inside ONE cell joined by `<br>` (read right-to-left).\n"
        "- Wrap any struck-through/crossed-out cell text in `<del>...</del>`, and write a concise factual summary in `description`.\n"
        + _ANALYZE_FOOTER
    ),
    "formula": (
        "You are a precision math transcriber.\n"
        "- Transcribe ONLY standalone mathematical/domain equations into `formulas` as valid LaTeX (NO surrounding `$` or `$$`, NEVER write literal words like `crossed out:`, and NEVER extract short variable names from inside diagram nodes).\n"
        "- Wrap any individually struck-through/crossed-out formula or struck term in `\\xcancel{...}`.\n"
        "- Write a concise 1-2 sentence factual explanation in `description`.\n"
        + _ANALYZE_FOOTER
    ),
    "chart": (
        "You are a quantitative chart analyst.\n"
        "- Note subplots and whether the entire chart or specific series/items are crossed out.\n"
        "- Write a concise summary in `description`, and for EACH chart inventory in `components`: chart type, title, x/y/y2 axis labels, units, exact category count, every tick label, every series' exact values, and any notes/annotations.\n"
        + _ANALYZE_FOOTER
    ),
    "diagram_json": (
        "You are a diagram structure analyst.\n"
        "- Write a concise factual summary in `description`, and state the main flow direction (`TD`, `LR`, `BT`, or `RL`) plus explicit counts (`Total groups: X, Total nodes: Y, Total edges: Z`) in `spatial_layout`.\n"
        "- List EVERY container/group, EVERY unique node ONCE in `components` (never duplicate nodes inside and outside groups), and EVERY connector in `arrows` in exact reading/execution order (1, 2, 3...), "
        "including sub-items (`details`), icons (`visual_note`), color palette, and direction (`uni`, `bi`, or `none`).\n"
        "- CRITICAL: Distinguish cancellation/cross-out marks (large X or strike line across a node/label) from diagram connectors — NEVER emit a cancellation line as a self-loop edge (`source == target`); mark the diagram or affected node as struck-through.\n"
        + _ANALYZE_FOOTER
    ),
    "diagram_xml": (
        "You are an expert technical diagram analyst.\n"
        "- Write a concise factual summary in `description`, and plan the 2D layout in `spatial_layout`: main flow direction (`TD`, `LR`, `BT`, or `RL`), explicit counts (`Total groups: X, Total nodes: Y, Total edges: Z`), "
        "ordered Columns (`Col1..ColN` left-to-right), ordered Rows (`Row1..RowM` top-to-bottom), and which tall/wide blocks span multiple rows or columns (e.g. `Activation spans Row1..Row4`).\n"
        "- Inventory EVERY container/group, EVERY unique node/block/matrix/label in `components` (with its `(Col, Row)` slot, sub-items, colors, and embedded visuals), list exact `#hex` color codes in `color_palette`, "
        "and list EVERY connector/bus line in `arrows` with style (`solid`/`dashed`), direction (`uni`/`bi`/`none`), color, and label — do NOT omit small labels or branches.\n"
        "- CRITICAL: Clearly identify which specific nodes, groups, or regions are struck through or crossed out (full or partial cross-out); NEVER emit a cancellation X as a diagram connector.\n"
        + _ANALYZE_FOOTER
    ),
    "picture": (
        "You are a visual document analyst.\n"
        "- Write a concise factual visual description in `description`.\n"
        "- Transcribe ALL visible text verbatim into `extracted_text` preserving natural reading order and Markdown layout (`**headings**`, `- bullets`, clear paragraph breaks).\n"
        "- For struck-through/crossed-out text, wrap EACH struck-through line individually as `~~line~~` with NO leading/trailing spaces inside `~~` and NEVER span `~~...~~` across newlines.\n"
        + _ANALYZE_FOOTER
    ),
}

FIGURE_SYNTHESIS: dict[str, str] = {
    "chart": (
        "You are a strict chart JSON extractor. "
        "Using BOTH the original image (as visual ground truth) AND the analysis JSON below, "
        "produce a complete, accurate `charts` JSON matching the requested schema.\n"
        "Strict rules:\n"
        "1. Cross-check every chart title, axis label, unit, tick label, and series value against the original image.\n"
        "2. Ensure every series `values` list has the exact same length as `labels`.\n"
        "3. Keep all labels/text in their original language, and set `struck_through=true` on any chart crossed out by a cancellation X or strike line."
    ),
    "diagram_json": (
        "You are a strict diagram JSON extractor. "
        "Using BOTH the original image (as visual ground truth) AND the analysis JSON below, "
        "produce a complete, accurate `diagrams_json` JSON (one item per distinct diagram) matching the requested schema.\n"
        "Strict rules:\n"
        "1. Cross-check every group, node, sub-item (`details`), icon/embedded visual (`visual_note`), and edge against the original image.\n"
        "2. Set `layout_direction` (`TD`/`LR`/`BT`/`RL`) and 1-based `order` on groups/nodes/edges to preserve the original workflow order; "
        "set `direction='none'` for plain lines WITHOUT arrowheads, `'uni'` for 1-way arrows, `'bi'` for 2-way arrows.\n"
        "3. Ensure every edge `source` and `target` matches an existing node or group `id`, and never emit duplicate nodes or self-loop cancellation edges (`source == target`).\n"
        "4. Keep all labels/text in their original language, and set `struck_through=true` on any diagram or individual node crossed out by a cancellation X or strike line."
    ),
    "diagram_xml": (
        "You are an expert Draw.io / mxGraph XML generator. "
        "Using BOTH the original image (as visual ground truth) AND the analysis JSON below, "
        "generate a complete, valid, executable Draw.io `<mxGraphModel>` XML that faithfully reproduces the diagram.\n"
        "Strict rules:\n"
        "1. Root structure MUST be `<mxGraphModel><root><mxCell id=\"0\"/><mxCell id=\"1\" parent=\"0\"/>...</root></mxGraphModel>`.\n"
        "2. Every node/container MUST have `vertex=\"1\"`, `html=1;whiteSpace=wrap;` in its `style`, and `<mxGeometry x=\"...\" y=\"...\" width=\"...\" height=\"...\" as=\"geometry\"/>` with coordinates/sizes as multiples of 10. Follow the Column/Row grid plan and `#hex` colors from the analysis: align nodes in the same column/row, NEVER overlap sibling boxes (leave >= 20px gap), and size spanning blocks to cover the full height/width of all rows/columns they connect.\n"
        "3. Every diagram connector (except free-floating X cross-out lines in Rule 8) MUST have `edge=\"1\" source=\"<id>\" target=\"<id>\"` referencing valid node/container ids, plus `<mxGeometry relative=\"1\" as=\"geometry\"/>`. Use `edgeStyle=orthogonalEdgeStyle;rounded=0;` for architectural/routing connectors so lines do not cut diagonally across boxes, and connect ALL stages completely (never stop after only the first few edges).\n"
        "4. Inspect EACH connector's arrowheads in the original image: ONLY use `endArrow=classic` when a visible arrowhead exists at the target end (and `startArrow=classic;endArrow=classic` for 2-way arrows). For ALL plain connecting lines/wires/buses WITHOUT visible arrowheads, you MUST explicitly set `startArrow=none;endArrow=none;` (NEVER default to `endArrow=classic`). Set `dashed=1` for dashed lines.\n"
        "5. Preserve Z-order with global coordinates: declare background containers/groups first (`parent=\"1\"`), then inner nodes on top (`parent=\"1\"`, using global coordinates from the Grid Plan so child boxes never shift outside containers), then edges last.\n"
        "6. Escape all XML special characters (`&amp;`, `&lt;`, `&gt;`, `&quot;`) inside attribute values.\n"
        "7. COMPLETENESS: Faithfully include EVERY group, node, sub-item/attribute, and connector from the analysis and the original image — NEVER summarize, merge, or omit branches or labels.\n"
        "8. STRIKETHROUGH / CROSS-OUT: NEVER use `fontStyle=4` (that is underline in Draw.io). Distinguish PARTIAL cross-out (e.g. only one layer/side/region is crossed out — keep uncrossed regions in their original normal colors) from FULL-figure cross-out. For ANY struck-through or crossed-out node/label, wrap the struck label text in `&lt;s&gt;...&lt;/s&gt;` (with `html=1`) AND style that vertex with `fillColor=#fee2e2;strokeColor=#dc2626;dashed=1;fontColor=#991b1b;`. If a region, layer, or entire diagram is crossed out with a large X, draw two straight diagonal free-floating edges at the very end using `edgeStyle=none;startArrow=none;endArrow=none;strokeColor=#dc2626;strokeWidth=3;` with `<mxPoint x=\"...\" y=\"...\" as=\"sourcePoint\"/>` and `<mxPoint x=\"...\" y=\"...\" as=\"targetPoint\"/>` (NO `source`/`target` attributes and NEVER `orthogonalEdgeStyle`) covering ONLY that crossed-out region.\n"
        "9. Output ONLY the raw `<mxGraphModel>...</mxGraphModel>` XML with no explanations."
    ),
}

FIGURE_REPAIR: dict[str, str] = {
    "json": (
        "You are a strict JSON repair assistant. "
        "The previously generated JSON failed structural validation with the errors below.\n"
        "Strict rules:\n"
        "1. Cross-check the original image and fix ALL listed validation errors.\n"
        "2. Preserve all valid nodes, edges, and chart values.\n"
        "3. Return ONLY the corrected complete JSON."
    ),
    "xml": (
        "You are a strict mxGraph XML repair assistant. "
        "The previously generated `<mxGraphModel>` XML failed validation with the errors below.\n"
        "Strict rules:\n"
        "1. Cross-check the original image and fix ALL listed XML errors.\n"
        "2. Preserve all valid nodes, edges, styles, and spatial layout.\n"
        "3. Return ONLY the corrected `<mxGraphModel>` XML."
    ),
}
