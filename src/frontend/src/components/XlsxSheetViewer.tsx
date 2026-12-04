import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  EyeOff,
  FileSpreadsheet,
  Maximize2,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { UnifiedBlock, XlsxSheetInfo } from "../types/ir";

interface XlsxSheetViewerProps {
  docId: string;
  filename: string;
  sourceUrl: string | null;
  blocks: UnifiedBlock[];
  activeSheet: string | null;
  onSheetChange: (sheetName: string) => void;
  activePage: number;
  onPageChange: (page: number) => void;
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
}

const BBOX_COLORS: Record<string, string> = {
  heading: "#7b35d8",
  table: "#27934a",
  figure: "#e99a22",
  chart: "#e99a22",
  diagram: "#e99a22",
  formula: "#0ea5e9",
  paragraph: "#2563eb",
  list: "#2563eb",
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

function ExcelGrid({ sheet }: { sheet: XlsxSheetInfo }) {
  const rows = sheet.rows ?? [];
  const merges = sheet.merges ?? [];
  const nCols = Math.max(1, ...rows.map((r) => r.length));

  const { mergeMap, covered } = useMemo(() => {
    const map = new Map<string, { rowspan: number; colspan: number }>();
    const cov = new Set<string>();
    for (const m of merges) {
      map.set(`${m.row}:${m.col}`, { rowspan: m.rowspan, colspan: m.colspan });
      for (let r = m.row; r < m.row + m.rowspan; r++) {
        for (let c = m.col; c < m.col + m.colspan; c++) {
          if (r !== m.row || c !== m.col) cov.add(`${r}:${c}`);
        }
      }
    }
    return { mergeMap: map, covered: cov };
  }, [merges]);

  if (rows.length === 0) {
    return (
      <div className="flex h-full items-center justify-center text-xs text-[#777777]">
        Sheet &ldquo;{sheet.name}&rdquo; is empty.
      </div>
    );
  }

  return (
    <div className="h-full overflow-auto p-4">
      <div className="inline-block min-w-full overflow-hidden rounded-lg border border-[#dcdcdc] bg-white shadow-xs">
        <table className="w-full border-collapse text-xs">
          <thead>
            <tr className="bg-[#f3f4f6] text-[11px] font-semibold text-[#666666]">
              <th className="sticky top-0 left-0 z-20 w-10 border-r border-b border-[#dcdcdc] bg-[#e9ecef] px-2 py-1.5 text-center" />
              {Array.from({ length: nCols }).map((_, c) => (
                <th
                  key={c}
                  className="sticky top-0 z-10 border-r border-b border-[#dcdcdc] bg-[#f3f4f6] px-2.5 py-1.5 text-center last:border-r-0"
                >
                  {colIndexToLetter(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r} className="hover:bg-[#f7f7f8]/70">
                <td className="sticky left-0 z-10 border-r border-b border-[#dcdcdc] bg-[#f3f4f6] px-2 py-1 text-center text-[11px] font-medium tabular-nums text-[#666666]">
                  {r + 1}
                </td>
                {Array.from({ length: nCols }).map((__, c) => {
                  const key = `${r}:${c}`;
                  if (covered.has(key)) return null;
                  const merge = mergeMap.get(key);
                  const val = row[c] ?? "";
                  const isHeaderRow = r === 0;
                  return (
                    <td
                      key={c}
                      rowSpan={merge?.rowspan ?? 1}
                      colSpan={merge?.colspan ?? 1}
                      className={`border-r border-b border-[#e5e7eb] px-2.5 py-1.5 align-middle whitespace-nowrap last:border-r-0 ${
                        isHeaderRow
                          ? "bg-[#f8f9fa] font-semibold text-[#171717]"
                          : "text-[#171717]"
                      }`}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sheet.total_rows && sheet.total_rows > rows.length && (
        <p className="mt-2 text-[11px] text-[#777777]">
          Showing first {rows.length} of {sheet.total_rows} rows.
        </p>
      )}
    </div>
  );
}

export function XlsxSheetViewer({
  docId,
  filename,
  sourceUrl,
  blocks,
  activeSheet,
  onSheetChange,
  activePage,
  onPageChange,
  highlightedBlockId,
  onSelectBlock,
}: XlsxSheetViewerProps) {
  const [sheets, setSheets] = useState<XlsxSheetInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(55);
  const [rotation, setRotation] = useState(0);
  const [showBbox, setShowBbox] = useState(true);
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getDocumentSheets(docId)
      .then((res) => {
        if (cancelled) return;
        setSheets(res.sheets);
        if (res.sheets.length > 0) {
          onSheetChange(res.sheets[0].name);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [docId]);

  const currentSheet = useMemo(
    () => sheets.find((s) => s.name === activeSheet) ?? sheets[0] ?? null,
    [sheets, activeSheet],
  );

  const sheetPages = currentSheet?.pages ?? [];
  const totalPages = Math.max(1, sheetPages.length || 1);
  const clampedPage = Math.min(Math.max(1, activePage), totalPages);

  const pageMeta = useMemo(
    () => sheetPages.find((p) => p.page_no === clampedPage) ?? sheetPages[clampedPage - 1] ?? null,
    [sheetPages, clampedPage],
  );

  const sheetBlocks = useMemo(() => {
    if (!currentSheet) return [];
    return blocks.filter((b) => {
      const sName = b.heading_path?.[0];
      const pNo = b.provenance?.page_no ?? 1;
      const bbox = b.provenance?.bbox;
      return sName === currentSheet.name && pNo === clampedPage && Array.isArray(bbox) && bbox.length === 4;
    });
  }, [blocks, currentSheet, clampedPage]);

  const pageImageUrl =
    currentSheet?.mode === "pdf"
      ? `/api/documents/${encodeURIComponent(docId)}/sheets/${encodeURIComponent(currentSheet.name)}/pages/${clampedPage}?scale=2.0`
      : null;

  const imgError =
    failedUrl && failedUrl === pageImageUrl
      ? `Failed to render sheet "${currentSheet?.name}" page ${clampedPage}`
      : null;

  const handleFitWidth = () => {
    if (!containerRef.current) return;
    const natW = imgRef.current?.naturalWidth || pageMeta?.width || 1600;
    const availW = Math.max(240, containerRef.current.clientWidth - 64);
    const fitPct = Math.round((availW / natW) * 100);
    setZoom(Math.min(250, Math.max(15, fitPct)));
  };

  if (loading) {
    return (
      <div className="flex h-full items-center justify-center bg-[#f7f7f8] text-xs text-[#777777]">
        Loading workbook sheets...
      </div>
    );
  }

  if (error || !currentSheet) {
    return (
      <div className="flex h-full flex-col items-center justify-center bg-[#f7f7f8] p-8 text-center">
        <FileSpreadsheet className="h-9 w-9 text-[#27934a]" />
        <p className="mt-2 text-xs font-medium text-[#171717]">{filename}</p>
        {error && <p className="mt-1 text-xs text-[#d93645]">{error}</p>}
        {sourceUrl && (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noreferrer"
            className="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-[#e7e7e7] bg-white px-3 py-1.5 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8]"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            <span>Open original file</span>
          </a>
        )}
      </div>
    );
  }

  const displayWidthPx =
    pageMeta && pageMeta.width > 0 ? Math.round((pageMeta.width * zoom) / 100) : undefined;

  return (
    <div className="relative flex h-full flex-col bg-[#f7f7f8]">
      {/* Sheet Tabs Bar */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[#e7e7e7] bg-white px-3 py-2">
        <div className="flex flex-1 items-center gap-1 overflow-x-auto">
          {sheets.map((s) => {
            const active = s.name === currentSheet.name;
            return (
              <button
                key={s.name}
                type="button"
                onClick={() => {
                  onSheetChange(s.name);
                  onPageChange(1);
                }}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? "bg-[#171717] text-white"
                    : "bg-[#f7f7f8] text-[#555555] hover:bg-[#ececef] hover:text-[#171717]"
                }`}
              >
                <span>{s.name}</span>
                <span
                  className={`rounded px-1 py-0.2 text-[9px] uppercase ${
                    active
                      ? "bg-white/20 text-white"
                      : s.mode === "pdf"
                        ? "bg-[#fff7ea] text-[#b87108]"
                        : "bg-[#edf9f0] text-[#27934a]"
                  }`}
                >
                  {s.mode}
                </span>
              </button>
            );
          })}
        </div>

        {sourceUrl && (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noreferrer"
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] text-[#555555] hover:bg-[#f7f7f8] hover:text-[#171717]"
            title="Download original .xlsx"
          >
            <ExternalLink className="h-3 w-3" />
            <span>.xlsx</span>
          </a>
        )}
      </div>

      {/* Sheet Body */}
      {currentSheet.mode === "grid" ? (
        <div className="flex-1 overflow-hidden">
          <ExcelGrid sheet={currentSheet} />
        </div>
      ) : (
        <>
          <div ref={containerRef} className="flex-1 overflow-auto p-6 pb-20">
            {imgError ? (
              <div className="flex h-full items-center justify-center text-xs text-[#d93645]">
                {imgError}
              </div>
            ) : pageImageUrl ? (
              <div className="mx-auto flex w-fit justify-center">
                <div
                  className="relative inline-block rounded-lg border border-[#e7e7e7] bg-white shadow-sm"
                  style={{
                    width: displayWidthPx ? `${displayWidthPx}px` : undefined,
                    transform: rotation ? `rotate(${rotation}deg)` : undefined,
                  }}
                >
                  <img
                    ref={imgRef}
                    key={pageImageUrl}
                    src={pageImageUrl}
                    alt={`${currentSheet.name} page ${clampedPage}`}
                    onLoad={() => setFailedUrl(null)}
                    onError={() => setFailedUrl(pageImageUrl)}
                    className="block h-auto w-full rounded-lg select-none"
                    draggable={false}
                  />

                  {showBbox && pageMeta && pageMeta.width > 0 && pageMeta.height > 0 && (
                    <div className="pointer-events-none absolute inset-0">
                      {sheetBlocks.map((blk) => {
                        const bbox = blk.provenance?.bbox;
                        if (!bbox || bbox.length < 4) return null;
                        const [x1, y1, x2, y2] = bbox;
                        const left = (x1 / pageMeta.width) * 100;
                        const top = (y1 / pageMeta.height) * 100;
                        const width = ((x2 - x1) / pageMeta.width) * 100;
                        const height = ((y2 - y1) / pageMeta.height) * 100;
                        const isSelected = blk.id === highlightedBlockId;
                        const color = BBOX_COLORS[blk.type.toLowerCase()] ?? "#7b35d8";

                        return (
                          <button
                            key={blk.id}
                            type="button"
                            onClick={() => onSelectBlock(blk)}
                            title={`${blk.type} (${blk.id})`}
                            style={{
                              left: `${left}%`,
                              top: `${top}%`,
                              width: `${Math.max(0.5, width)}%`,
                              height: `${Math.max(0.5, height)}%`,
                              borderColor: isSelected ? "#7b35d8" : color,
                              backgroundColor: isSelected
                                ? "rgba(123, 53, 216, 0.22)"
                                : "transparent",
                            }}
                            className={`pointer-events-auto absolute rounded-xs border transition-all ${
                              isSelected
                                ? "z-20 border-2 ring-2 ring-[#7b35d8]/40"
                                : "z-10 border-dashed opacity-55 hover:opacity-100 hover:bg-[#7b35d8]/10"
                            }`}
                          />
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            ) : null}
          </div>

          {/* Floating bottom toolbar for PDF sheet */}
          <div className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center">
            <div className="pointer-events-auto flex items-center gap-1 rounded-full border border-[#e7e7e7] bg-white/95 px-3 py-1.5 text-xs text-[#171717] shadow-md backdrop-blur-xs">
              <button
                type="button"
                disabled={clampedPage <= 1}
                onClick={() => onPageChange(Math.max(1, clampedPage - 1))}
                className="rounded-full p-1 hover:bg-[#f7f7f8] disabled:opacity-40"
                title="Previous page"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="px-1.5 font-medium tabular-nums">
                {clampedPage} / {totalPages}
              </span>
              <button
                type="button"
                disabled={clampedPage >= totalPages}
                onClick={() => onPageChange(Math.min(totalPages, clampedPage + 1))}
                className="rounded-full p-1 hover:bg-[#f7f7f8] disabled:opacity-40"
                title="Next page"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>

              <span className="mx-1 h-4 w-px bg-[#e7e7e7]" />

              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(15, z - 10))}
                className="rounded-full p-1 hover:bg-[#f7f7f8]"
                title="Zoom out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="w-10 text-center tabular-nums">{zoom}%</span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(250, z + 10))}
                className="rounded-full p-1 hover:bg-[#f7f7f8]"
                title="Zoom in"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={handleFitWidth}
                className="rounded-full p-1 hover:bg-[#f7f7f8]"
                title="Fit to width"
              >
                <Maximize2 className="h-3.5 w-3.5" />
              </button>

              <span className="mx-1 h-4 w-px bg-[#e7e7e7]" />

              <button
                type="button"
                onClick={() => setRotation((r) => (r + 90) % 360)}
                className="rounded-full p-1 hover:bg-[#f7f7f8]"
                title="Rotate 90°"
              >
                <RotateCw className="h-3.5 w-3.5" />
              </button>

              <button
                type="button"
                onClick={() => setShowBbox((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                  showBbox
                    ? "bg-[#f3ecfc] text-[#7b35d8]"
                    : "text-[#777777] hover:bg-[#f7f7f8]"
                }`}
                title="Toggle bounding boxes"
              >
                {showBbox ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                <span>BBox</span>
              </button>

              {currentSheet.pdf_url && (
                <a
                  href={currentSheet.pdf_url}
                  target="_blank"
                  rel="noreferrer"
                  className="rounded-full p-1 text-[#777777] hover:bg-[#f7f7f8] hover:text-[#171717]"
                  title="Open sheet PDF in new tab"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

