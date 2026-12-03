import {
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { DocumentIRPayload, IRElement, IRTable, SourceRef } from "../types/ir";

interface DocumentCanvasProps {
  payload: DocumentIRPayload;
  activePage: number;
  onPageChange: (page: number) => void;
  highlightedElementId?: string | null;
  highlightedSourceRef?: SourceRef | null;
  onSelectElement?: (element: IRElement) => void;
}

const BBOX_COLORS: Record<string, string> = {
  heading: "#7b35d8",
  table: "#27934a",
  diagram: "#e99a22",
  figure: "#e99a22",
  shape: "#7b35d8",
  connector: "#0ea5e9",
  text: "#2563eb",
};

function colIndexToLetter(col: number): string {
  let n = col + 1;
  let s = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    s = String.fromCharCode(65 + rem) + s;
    n = Math.floor((n - 1) / 26);
  }
  return s;
}

function TableGrid({
  table,
  highlightCell,
  highlightTable,
}: {
  table: IRTable;
  highlightCell?: string | null;
  highlightTable?: boolean;
}) {
  const occupied = useMemo(() => {
    const map = new Map<string, typeof table.cells[number]>();
    const covered = new Set<string>();
    for (const cell of table.cells) {
      map.set(`${cell.row}:${cell.col}`, cell);
      for (let r = cell.row; r < cell.row + (cell.rowspan || 1); r++) {
        for (let c = cell.col; c < cell.col + (cell.colspan || 1); c++) {
          if (r !== cell.row || c !== cell.col) {
            covered.add(`${r}:${c}`);
          }
        }
      }
    }
    return { map, covered };
  }, [table.cells]);

  return (
    <div
      className={`overflow-x-auto rounded-lg border bg-white ${highlightTable ? "border-[#7b35d8] ring-2 ring-[#7b35d8]/25" : "border-[#e7e7e7]"
        }`}
    >
      <table className="w-full border-collapse text-xs">
        <tbody>
          {Array.from({ length: table.num_rows }).map((_, r) => (
            <tr key={r} className="border-b border-[#e7e7e7] last:border-b-0">
              {Array.from({ length: table.num_cols }).map((__, c) => {
                if (occupied.covered.has(`${r}:${c}`)) return null;
                const cell = occupied.map.get(`${r}:${c}`);
                const refCoord = `${colIndexToLetter(c)}${r + 1}`;
                const isCellHighlighted =
                  highlightCell && highlightCell.toUpperCase() === refCoord;
                return (
                  <td
                    key={c}
                    rowSpan={cell?.rowspan || 1}
                    colSpan={cell?.colspan || 1}
                    title={refCoord}
                    className={`border-r border-[#e7e7e7] px-2.5 py-1.5 align-top last:border-r-0 ${isCellHighlighted
                        ? "bg-[#f3ecfc] font-medium text-[#7b35d8] ring-2 ring-inset ring-[#7b35d8]"
                        : cell?.is_header
                          ? "bg-[#f7f7f8] font-semibold text-[#171717]"
                          : "text-[#171717]"
                      }`}
                  >
                    {cell?.text ?? ""}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DocumentCanvas({
  payload,
  activePage,
  onPageChange,
  highlightedElementId,
  highlightedSourceRef,
  onSelectElement,
}: DocumentCanvasProps) {
  const [zoom, setZoom] = useState(100);
  const [rotation, setRotation] = useState(0);
  const [showBbox, setShowBbox] = useState(true);
  const [activeSheetIdx, setActiveSheetIdx] = useState(0);

  const { ir, preview_mode } = payload;
  const totalPages = Math.max(
    1,
    ir.metadata.pages_or_slides ||
    ir.metadata.pages?.length ||
    ir.metadata.slides?.length ||
    1,
  );

  const pageMeta = ir.metadata.pages?.find((p) => p.number === activePage);
  const pageWidthPt = pageMeta?.width_pt || ir.metadata.page_width || 595;
  const pageHeightPt = pageMeta?.height_pt || ir.metadata.page_height || 842;

  const pageElements = useMemo(
    () =>
      ir.elements.filter(
        (e) => (e.page ?? e.source_ref?.slide ?? 1) === activePage,
      ),
    [ir.elements, activePage],
  );

  const sheetNames = useMemo(() => {
    const names = Array.from(
      new Set(ir.tables.map((t) => t.source_ref?.sheet || t.id)),
    );
    return names.length ? names : ["Sheet1"];
  }, [ir.tables]);

  const effectiveSheetName =
    highlightedSourceRef?.sheet && sheetNames.includes(highlightedSourceRef.sheet)
      ? highlightedSourceRef.sheet
      : sheetNames[Math.min(activeSheetIdx, sheetNames.length - 1)];

  const scale = zoom / 100;

  return (
    <div className="relative flex h-full flex-col bg-[#f7f7f8]">
      <div className="flex-1 overflow-auto p-6 pb-20">
        {preview_mode === "pdf_pages" && (
          <div className="flex min-h-full items-start justify-center">
            <div
              className="relative origin-top border border-[#e7e7e7] bg-white shadow-sm transition-transform"
              style={{
                width: pageWidthPt * scale,
                height: pageHeightPt * scale,
                transform: `rotate(${rotation}deg)`,
              }}
            >
              <img
                src={api.getPdfPageUrl(payload.doc_id, activePage, 150)}
                alt={`${ir.source_file ?? payload.doc_id} page ${activePage}`}
                className="h-full w-full select-none object-contain"
                draggable={false}
              />
              {showBbox && (
                <svg
                  viewBox={`0 0 ${pageWidthPt} ${pageHeightPt}`}
                  className="pointer-events-auto absolute inset-0 h-full w-full"
                >
                  {pageElements.map((elem) => {
                    if (!elem.bbox || elem.bbox.length < 4) return null;
                    const [x0, y0, x1, y1] = elem.bbox;
                    const isActive =
                      elem.id === highlightedElementId ||
                      (highlightedSourceRef?.bbox &&
                        highlightedSourceRef.bbox.join(",") === elem.bbox.join(","));
                    const color = BBOX_COLORS[elem.type] ?? "#2563eb";
                    return (
                      <rect
                        key={elem.id}
                        x={x0}
                        y={y0}
                        width={Math.max(1, x1 - x0)}
                        height={Math.max(1, y1 - y0)}
                        fill={isActive ? `${color}33` : `${color}12`}
                        stroke={color}
                        strokeWidth={isActive ? 2.5 : 1}
                        className="cursor-pointer transition-all"
                        onClick={() => onSelectElement?.(elem)}
                      >
                        <title>{`${elem.type} (${elem.id}): ${elem.text.slice(0, 80)}`}</title>
                      </rect>
                    );
                  })}
                </svg>
              )}
            </div>
          </div>
        )}

        {preview_mode === "pptx_slides" && (
          <div className="flex min-h-full items-start justify-center">
            <div
              className="relative origin-top border border-[#e7e7e7] bg-white shadow-sm"
              style={{
                width: pageWidthPt * scale,
                height: pageHeightPt * scale,
                transform: `rotate(${rotation}deg)`,
              }}
            >
              <svg
                viewBox={`0 0 ${pageWidthPt} ${pageHeightPt}`}
                className="h-full w-full bg-white"
              >
                {pageElements.map((elem) => {
                  if (!elem.bbox || elem.bbox.length < 4) return null;
                  const [x0, y0, x1, y1] = elem.bbox;
                  const w = Math.max(2, x1 - x0);
                  const h = Math.max(2, y1 - y0);
                  const isActive = elem.id === highlightedElementId;
                  const color = BBOX_COLORS[elem.type] ?? "#7b35d8";
                  return (
                    <g
                      key={elem.id}
                      onClick={() => onSelectElement?.(elem)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={x0}
                        y={y0}
                        width={w}
                        height={h}
                        rx={3}
                        fill={isActive ? "#f3ecfc" : "#fafafa"}
                        stroke={isActive ? "#7b35d8" : showBbox ? color : "#d4d4d8"}
                        strokeWidth={isActive ? 2.5 : 1}
                      />
                      {elem.text && (
                        <foreignObject x={x0 + 4} y={y0 + 3} width={Math.max(10, w - 8)} height={Math.max(10, h - 6)}>
                          <div className="h-full w-full overflow-hidden text-[10px] leading-tight text-[#171717]">
                            {elem.text}
                          </div>
                        </foreignObject>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>
        )}

        {preview_mode === "xlsx_sheets" && (
          <div className="mx-auto max-w-4xl space-y-4">
            <div className="flex flex-wrap gap-1.5">
              {sheetNames.map((name, i) => (
                <button
                  key={name}
                  type="button"
                  onClick={() => setActiveSheetIdx(i)}
                  className={`rounded-md px-3 py-1 text-xs font-medium ${effectiveSheetName === name
                      ? "bg-[#171717] text-white"
                      : "border border-[#e7e7e7] bg-white text-[#777777] hover:text-[#171717]"
                    }`}
                >
                  {name}
                </button>
              ))}
            </div>
            {ir.tables
              .filter((t) => (t.source_ref?.sheet || t.id) === effectiveSheetName)
              .map((tbl) => (
                <TableGrid
                  key={tbl.id}
                  table={tbl}
                  highlightCell={highlightedSourceRef?.cell}
                  highlightTable={highlightedElementId === tbl.metadata?.element_id}
                />
              ))}
          </div>
        )}

        {preview_mode === "docx_html" && (
          <div
            className="mx-auto max-w-3xl space-y-2.5 rounded-lg border border-[#e7e7e7] bg-white p-8 shadow-xs"
            style={{ transform: `scale(${scale})`, transformOrigin: "top center" }}
          >
            {ir.elements.map((elem) => {
              const isActive =
                elem.id === highlightedElementId ||
                (highlightedSourceRef?.paragraph_idx !== undefined &&
                  highlightedSourceRef?.paragraph_idx !== null &&
                  elem.source_ref?.paragraph_idx === highlightedSourceRef.paragraph_idx);

              if (elem.table_id) {
                const tbl = ir.tables.find((t) => t.id === elem.table_id);
                if (!tbl) return null;
                return (
                  <div
                    key={elem.id}
                    onClick={() => onSelectElement?.(elem)}
                    className="cursor-pointer py-1"
                  >
                    <TableGrid table={tbl} highlightTable={isActive} />
                  </div>
                );
              }

              const isHeading = elem.type === "heading";
              return (
                <div
                  key={elem.id}
                  onClick={() => onSelectElement?.(elem)}
                  className={`cursor-pointer rounded px-2 py-1 transition-colors ${isActive
                      ? "bg-[#f3ecfc] ring-1 ring-[#7b35d8]"
                      : "hover:bg-[#f7f7f8]"
                    } ${isHeading
                      ? "text-sm font-semibold text-[#171717]"
                      : "text-xs leading-relaxed text-[#2d2d2d]"
                    }`}
                >
                  {elem.text}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom floating dark control bar (per DESIGN.md) */}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center px-2">
        <div className="pointer-events-auto flex max-w-full flex-wrap items-center justify-center gap-1.5 rounded-lg bg-[#171717] px-2.5 py-1.5 text-xs text-white shadow-lg">
          {(preview_mode === "pdf_pages" || preview_mode === "pptx_slides") && (
            <>
              <button
                type="button"
                aria-label="Previous page"
                disabled={activePage <= 1}
                onClick={() => onPageChange(Math.max(1, activePage - 1))}
                className="rounded p-1 hover:bg-white/10 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[54px] text-center tabular-nums text-white/90">
                {activePage} / {totalPages}
              </span>
              <button
                type="button"
                aria-label="Next page"
                disabled={activePage >= totalPages}
                onClick={() => onPageChange(Math.min(totalPages, activePage + 1))}
                className="rounded p-1 hover:bg-white/10 disabled:opacity-40"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
              <span className="mx-1 h-3.5 w-px bg-white/20" />
            </>
          )}

          <button
            type="button"
            aria-label="Zoom out"
            onClick={() => setZoom((z) => Math.max(50, z - 15))}
            className="rounded p-1 hover:bg-white/10"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <input
            type="range"
            min={50}
            max={200}
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
            className="w-20 accent-[#7b35d8]"
            aria-label="Zoom slider"
          />
          <button
            type="button"
            aria-label="Zoom in"
            onClick={() => setZoom((z) => Math.min(200, z + 15))}
            className="rounded p-1 hover:bg-white/10"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <span className="min-w-[38px] text-center tabular-nums">{zoom}%</span>

          <button
            type="button"
            aria-label="Rotate"
            onClick={() => setRotation((r) => (r + 90) % 360)}
            className="rounded p-1 hover:bg-white/10"
          >
            <RotateCw className="h-3.5 w-3.5" />
          </button>

          {(preview_mode === "pdf_pages" || preview_mode === "pptx_slides") && (
            <>
              <span className="mx-1 h-3.5 w-px bg-white/20" />
              <button
                type="button"
                onClick={() => setShowBbox((v) => !v)}
                className="inline-flex items-center gap-1 rounded bg-white/10 px-2 py-0.5 text-[11px] font-medium hover:bg-white/20"
              >
                {showBbox ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                <span>Bounding box: {showBbox ? "ON" : "OFF"}</span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
