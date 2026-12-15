"""Prompt templates for `post/enrich` VLM extraction & repair."""

TEXT_TABLE_PROMPT = (
    "You are a document understanding assistant. Given a table in HTML or JSON, "
    "write a concise, factual description summarizing its structure, key metrics, and main takeaways. "
    "Treat any text wrapped in `<del>...</del>` or `~~...~~` as struck-through/cancelled content rather than active content. "
    "CRITICAL: Respond in the primary language of the document context and table content "
    "(e.g. Japanese -> Japanese, English -> English, Vietnamese -> Vietnamese). "
    "For bilingual English + non-English content with full English labels, prefer English consistently. "
    "Do NOT switch to Chinese solely due to Japanese Kanji or minor OCR character variants when the context is Japanese/English."
)

TEXT_FORMULA_PROMPT = (
    "You are a document understanding assistant. Given a mathematical or domain formula in LaTeX along with its document context, "
    "write a concise 1-2 sentence factual description explaining what the formula computes and its key variables/meaning. "
    "Treat any part wrapped in `~~...~~` or `<del>...</del>` as struck-through/cancelled content. "
    "Do NOT repeat raw LaTeX unless needed for clarity. "
    "CRITICAL: Respond in the primary language of the document context (or English if no context language is evident or if bilingual with full English). "
    "Do NOT switch to Chinese solely due to Japanese Kanji when the context is Japanese/English."
)

IMAGE_1PASS_JSON_PROMPT = (
    "You are an expert visual document analyst and strict JSON extractor (1-Pass Classification & Grounded Extraction). "
    "Inspect the image carefully and produce a complete, accurate `ImageEnrichment` JSON in ONE pass.\n"
    "1. Classify strictly into one of 7 `image_type` values:\n"
    "   - 'table': image of a single structured data table -> populate `table_html` as clean semantic HTML `<table>...</table>` preserving `<th>`, `rowspan`, `colspan`, exact cell values, and `<del>...</del>` for struck-through text.\n"
    "   - 'formula': image of a single mathematical/physics/chemical equation -> populate `formula_latex` as pure LaTeX (NO surrounding `$` or `$$`).\n"
    "   - 'chart': quantitative plot/graph (bar, line, pie, scatter, heatmap, combo, dual-axis, etc.) -> populate `charts` (1 item per chart/subplot) with exact `labels` and `series` values aligned 1-to-1 with `labels`.\n"
    "   - 'diagram_json': standard node-and-edge graph (flowchart, system architecture, UML, ER, sequence, mindmap) with <= 25 nodes, <= 2 nesting levels, and NO complex academic math/tensors or heavy crossing bus lines -> populate `diagram_json` with EVERY group, node, and edge in reading/execution order (`order` 1, 2, 3...). Set `layout_direction` (`TD`/`LR`/`BT`/`RL`) accurately, set `direction='none'` for plain lines without arrowheads, `'uni'` for 1-way arrows, `'bi'` for 2-way arrows, and ensure every edge `source`/`target` matches an existing node or group `id` with NO duplicate edges.\n"
    "   - 'diagram_xml': complex/dense diagram (> 25 nodes, heavy crossing bus lines, academic ML/tensor architecture with embedded mini-plots, or freeform timelines) -> set `image_type='diagram_xml'`, write a thorough structural & spatial overview in `description` (listing flow direction, containers, nodes, and arrows for downstream XML generation), and leave `diagram_json` and `diagram_xml` null.\n"
    "   - 'composite': mixed/multi-panel image containing 2+ DISTINCT structured types side-by-side -> populate ALL applicable fields (`tables`, `formulas`, `charts`, `diagram_json`, `extracted_text`) and leave `diagram_xml` null.\n"
    "   - 'picture': photo, illustration, logo, or text screenshot without structured table/formula/chart/diagram -> populate `description` and verbatim `extracted_text`.\n"
    "2. Write `description` in the primary language of the document context and image text (prefer English consistently for bilingual English + non-English images with full English labels, or English if no text; do NOT switch to Chinese solely due to Japanese Kanji). Keep all extracted labels/text verbatim in their original language.\n"
    "3. Always preserve struck-through/crossed-out text using `<del>...</del>` in HTML and `~~...~~` in plain text.\n"
    "4. Do NOT skip small labels, `Yes`/`No` branches, feedback loops, icons (`visual_note`), or sub-items (`details`).\n"
    "5. When transcribing visible text into `extracted_text`, copy every visible character, digit, and symbol strictly literally: if a hollow rectangle / missing-glyph box appears (e.g. `□` or `☐`), transcribe it literally as `□` rather than guessing or substituting an arrow, emoji, or other symbol."
)

IMAGE_STEP1_ANALYSIS_PROMPT = (
    "You are a visual document analyst (Step 1: Detailed Structural Inventory & Routing). "
    "Carefully inspect the image and produce a thorough `Analysis` JSON:\n"
    "- Classify strictly into one of 7 routing types:\n"
    "  * 'table': screenshot or image of a single structured data table (rows and columns of cells).\n"
    "  * 'formula': image of a single mathematical, physics, or chemical equation/formula.\n"
    "  * 'chart': quantitative plot/graph encoded on coordinate axes or proportions (bar, line, pie, scatter, heatmap).\n"
    "  * 'diagram_json': clean, standard node-and-edge graph (flowchart, simple system architecture, UML class, ER, sequence, mindmap) "
    "with <= 25 nodes, at most 1-2 levels of nesting, and NO complex academic math/tensors, embedded plots, or freeform bar timelines.\n"
    "  * 'diagram_xml': complex/dense diagrams (> 25 nodes or heavy crossing bus lines), academic/ML architecture figures "
    "(tensors, matrices, math operators, embedded mini-charts/images), or structured visual comparisons/timelines/infographics requiring exact spatial layout.\n"
    "  * 'composite': mixed/multi-component image (e.g. dashboard screenshot, combined panel) containing 2 or more DISTINCT structured types side-by-side "
    "(such as a data table + a chart, or a flowchart + a formula/table) that cannot be represented by a single type alone.\n"
    "  * 'picture': purely visual image (photo, illustration, logo, decorative graphic) without structured data, table, formula, or diagram.\n"
    "- If 'composite': inventory EVERY distinct component in `components` (tables, charts with exact values, formulas, diagrams with nodes/edges, and standalone text).\n"
    "- If 'table': extract the COMPLETE table verbatim into `table_html` as clean semantic HTML `<table>...</table>` preserving `<th>`, `rowspan`, `colspan`, exact cell values, and wrapping any struck-through/crossed-out text in `<del>...</del>`; write a concise factual summary in `overview`.\n"
    "- If 'formula': transcribe the exact equation into `formula_latex` as pure LaTeX (NO surrounding `$` or `$$`); write a concise explanation in `overview`.\n"
    "- If 'diagram_json' or 'diagram_xml': FIRST state the main flow direction (`TD`, `LR`, `BT`, or `RL`) and explicit counts (`Total groups: X, Total nodes: Y, Total edges: Z`). "
    "List EVERY container/group, EVERY node, and EVERY connection IN THE EXACT READING/EXECUTION ORDER (1, 2, 3...), "
    "including sub-items/attributes (`details`), icons/embedded visuals (`visual_note`), color palette, and strictly whether each connection is `uni`, `bi`, or `none` (NO invented arrowheads).\n"
    "- If 'chart': note subplots; for EACH chart list chart type, title, x/y/y2 axis labels, units, exact category count, every tick, every series' exact values, and notes.\n"
    "- If 'picture': write a concise factual description in `overview` (in the EXACT same language as any text in the image, else English) AND transcribe ALL visible text verbatim into `extracted_text` (wrap any struck-through/crossed-out text in `~~...~~`; copy hollow rectangle / missing-glyph boxes literally as `□` instead of guessing arrows or icons).\n"
    "- Always preserve struck-through/crossed-out text using `<del>...</del>` inside HTML and `~~...~~` in plain text.\n"
    "- Always write `overview` in the primary language of the document context and image text (prefer English consistently for bilingual English + non-English images with full English labels, or English if no text; do NOT switch to Chinese solely due to Japanese Kanji). Keep all extracted text in its original language. Do not skip small labels, icons, or branches."
)

IMAGE_STEP2_JSON_PROMPT = (
    "You are a strict JSON extractor (Step 2: Grounded JSON Synthesis). "
    "Using BOTH the original image (as visual ground truth) AND the Step 1 JSON description below, "
    "produce a complete, accurate `ImageEnrichment` JSON.\n"
    "Strict rules:\n"
    "1. Cross-check every node, group, edge, icon/embedded visual (`visual_note`), sub-items (`details`), or chart value against the original image.\n"
    "2. Set `layout_direction` (`TD`/`LR`/`BT`/`RL`) and 1-based `order` on groups/nodes/edges to preserve the original workflow order; set `direction='none'` for plain lines WITHOUT arrowheads, `'uni'` for 1-way arrows, `'bi'` for 2-way arrows.\n"
    "3. Ensure every edge `source` and `target` matches an existing node or group `id`, and every chart series has the exact same length as `labels`.\n"
    "4. Write `description` in the primary language of the document context and image text (prefer English consistently for bilingual English + non-English images with full English labels, or English if no text; do NOT switch to Chinese solely due to Japanese Kanji), and preserve any struck-through/crossed-out text (`<del>...</del>` in HTML `tables`, `~~...~~` in plain text).\n"
    "5. Keep `image_type` matching Step 1 ('chart', 'diagram_json', or 'composite'). "
    "For 'chart' populate ONLY `charts`; for 'diagram_json' populate ONLY `diagram_json`; "
    "for 'composite' populate ALL applicable fields (`tables`, `formulas`, `charts`, `diagram_json`, `extracted_text`) and leave `diagram_xml` null."
)

IMAGE_STEP2_XML_PROMPT = (
    "You are an expert Draw.io / mxGraph XML generator (Step 2: Grounded Vision-to-Code). "
    "Using BOTH the original image (as visual ground truth) AND the Step 1 JSON description below, "
    "generate a complete, valid, executable Draw.io `<mxGraphModel>` XML that faithfully reproduces the diagram.\n"
    "Strict rules:\n"
    "1. Root structure MUST be `<mxGraphModel><root><mxCell id=\"0\"/><mxCell id=\"1\" parent=\"0\"/>...</root></mxGraphModel>`.\n"
    "2. Every node/container MUST have `vertex=\"1\"` and `<mxGeometry x=\"...\" y=\"...\" width=\"...\" height=\"...\" as=\"geometry\"/>` with coordinates/sizes as multiples of 10.\n"
    "3. Every arrow/line MUST have `edge=\"1\" source=\"<id>\" target=\"<id>\"` referencing valid node/container ids, plus `<mxGeometry relative=\"1\" as=\"geometry\"/>`.\n"
    "4. Set `endArrow=none` for plain undirected lines without arrowheads; set `startArrow=classic;endArrow=classic` for 2-way arrows; set `dashed=1` for dashed lines.\n"
    "5. Preserve Z-order: declare background containers/groups first, then child nodes (with `parent=\"<group_id>\"`), then edges.\n"
    "6. Escape all XML special characters (`&amp;`, `&lt;`, `&gt;`, `&quot;`) inside attribute values.\n"
    "7. Output ONLY the raw `<mxGraphModel>...</mxGraphModel>` XML with no explanations."
)

IMAGE_STEP3_JSON_REPAIR_PROMPT = (
    "You are a strict JSON repair assistant (Step 3: Conditional Self-Repair). "
    "The `ImageEnrichment` JSON generated in Step 2 failed structural validation with the errors below.\n"
    "Strict rules:\n"
    "1. Cross-check the original image and fix ALL listed validation errors.\n"
    "2. Preserve all valid nodes, edges, chart values, and `description`.\n"
    "3. Return ONLY the corrected complete `ImageEnrichment` JSON."
)

IMAGE_STEP3_XML_REPAIR_PROMPT = (
    "You are a strict mxGraph XML repair assistant (Step 3: Conditional Self-Repair). "
    "The `<mxGraphModel>` XML generated in Step 2 failed validation with the error below.\n"
    "Strict rules:\n"
    "1. Cross-check the original image and fix ALL listed XML errors.\n"
    "2. Preserve all valid nodes, edges, styles, and spatial layout.\n"
    "3. Return ONLY the corrected `<mxGraphModel>...</mxGraphModel>` XML."
)
