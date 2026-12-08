import { renderAsync } from "docx-preview";
import { FileSpreadsheet } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { api } from "../../api/client";
import type { UnifiedBlock, UnifiedPage, XlsxSheetInfo } from "../../types/ir";
import { BboxOverlay } from "./BboxOverlay";
import "./unified-viewer.css";
import { ViewerShell } from "./ViewerShell";

export interface UnifiedDocumentViewerProps {
  docId: string;
  filename: string;
  pdfUrl: string | null;
  sourceUrl: string | null;
  pages: UnifiedPage[];
  numPages?: number | null;
  blocks: UnifiedBlock[];
  activePage: number;
  onPageChange: (page: number) => void;
  activeSheet: string | null;
  onSheetChange: (sheetName: string) => void;
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  isLoading?: boolean;
  headerRightExtra?: ReactNode;
}

const FIXED_VIEWER_WIDTH = 640;

function getExt(filename: string): string {
  const idx = filename.lastIndexOf(".");
  return idx >= 0 ? filename.slice(idx + 1).toLowerCase() : "";
}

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

/** Continuous-scroll page image + BBox viewer shared by PDF documents and XLSX PDF-mode sheets. */
function UnifiedPageStream({
  streamKey,
  filename,
  badge,
  openUrl,
  pages,
  numPages,
  blocks,
  getPageUrl,
  activePage,
  onPageChange,
  highlightedBlockId,
  onSelectBlock,
  headerSubBar,
  headerRightExtra,
}: {
  streamKey: string;
  filename: string;
  badge: string;
  openUrl: string | null;
  pages: UnifiedPage[];
  numPages?: number | null;
  blocks: UnifiedBlock[];
  getPageUrl: (pageNo: number) => string;
  activePage: number;
  onPageChange: (page: number) => void;
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  headerSubBar?: ReactNode;
  headerRightExtra?: ReactNode;
}) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const visiblePageRef = useRef<number>(activePage);
  const lastScrolledBlockRef = useRef<string | null>(null);
  const suppressObserverUntilRef = useRef<number>(0);

  const [zoom, setZoom] = useState(100);
  const [rotation, setRotation] = useState(0);
  const [showBbox, setShowBbox] = useState(true);
  const [failedPages, setFailedPages] = useState<Record<string, boolean>>({});

  const totalPages = Math.max(1, pages.length || numPages || 1);
  const clampedPage = Math.min(Math.max(1, activePage), totalPages);

  const pageNumbers = useMemo(
    () => Array.from({ length: totalPages }, (_, i) => i + 1),
    [totalPages],
  );

  const blocksByPage = useMemo(() => {
    const map = new Map<number, UnifiedBlock[]>();
    for (const b of blocks) {
      const pNo = b.provenance?.page_no ?? 1;
      const bbox = b.provenance?.bbox;
      if (Array.isArray(bbox) && bbox.length === 4) {
        const list = map.get(pNo);
        if (list) list.push(b);
        else map.set(pNo, [b]);
      }
    }
    return map;
  }, [blocks]);

  const handleFitWidth = useCallback(() => {
    if (!scrollRef.current) return;
    const availW = Math.max(240, scrollRef.current.clientWidth - 64);
    const fitPct = Math.round((availW / FIXED_VIEWER_WIDTH) * 100);
    setZoom(Math.min(250, Math.max(30, fitPct)));
  }, []);

  const scrollToPage = useCallback(
    (targetPage: number) => {
      const next = Math.min(Math.max(1, targetPage), totalPages);
      visiblePageRef.current = next;
      suppressObserverUntilRef.current = Date.now() + 600;
      onPageChange(next);
      pageRefs.current[next]?.scrollIntoView({ behavior: "smooth", block: "start" });
    },
    [onPageChange, totalPages],
  );

  useEffect(() => {
    const pageChangedExternally = clampedPage !== visiblePageRef.current;
    const blockChanged = highlightedBlockId !== lastScrolledBlockRef.current;
    if (!pageChangedExternally && !blockChanged) return;

    lastScrolledBlockRef.current = highlightedBlockId;
    if (pageChangedExternally) {
      visiblePageRef.current = clampedPage;
      suppressObserverUntilRef.current = Date.now() + 600;
    }

    if (blockChanged && highlightedBlockId) {
      const bboxEl = document.getElementById(`unified-bbox-${highlightedBlockId}`);
      if (bboxEl) {
        suppressObserverUntilRef.current = Date.now() + 600;
        bboxEl.scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }
    }

    if (pageChangedExternally) {
      pageRefs.current[clampedPage]?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [clampedPage, highlightedBlockId]);

  useEffect(() => {
    const root = scrollRef.current;
    if (!root) return;

    const ratios = new Map<number, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const pNo = Number((entry.target as HTMLElement).dataset.page);
          if (!Number.isNaN(pNo)) ratios.set(pNo, entry.intersectionRatio);
        }
        if (Date.now() < suppressObserverUntilRef.current) return;

        let bestPage = visiblePageRef.current;
        let bestRatio = -1;
        for (const [pNo, ratio] of ratios.entries()) {
          if (ratio > bestRatio) {
            bestRatio = ratio;
            bestPage = pNo;
          }
        }
        if (bestRatio > 0 && bestPage !== visiblePageRef.current) {
          visiblePageRef.current = bestPage;
          onPageChange(bestPage);
        }
      },
      { root, threshold: [0, 0.15, 0.35, 0.6, 0.85] },
    );

    for (const pNo of pageNumbers) {
      const el = pageRefs.current[pNo];
      if (el) observer.observe(el);
    }

    return () => observer.disconnect();
  }, [pageNumbers, onPageChange]);

  return (
    <ViewerShell
      filename={filename}
      badge={badge}
      openUrl={openUrl}
      headerSubBar={headerSubBar}
      headerRightExtra={headerRightExtra}
      scrollRef={scrollRef}
      toolbar={{
        page: {
          current: clampedPage,
          total: totalPages,
          onPrev: () => scrollToPage(clampedPage - 1),
          onNext: () => scrollToPage(clampedPage + 1),
        },
        zoom: {
          value: zoom,
          min: 15,
          max: 250,
          onZoomOut: () => setZoom((z) => Math.max(15, z - 10)),
          onZoomIn: () => setZoom((z) => Math.min(250, z + 10)),
          onFitWidth: handleFitWidth,
        },
        rotate: {
          onRotate: () => setRotation((r) => (r + 90) % 360),
        },
        bbox: {
          visible: showBbox,
          onToggle: () => setShowBbox((v) => !v),
        },
      }}
    >
      <div className="mx-auto flex w-fit flex-col items-center gap-4">
        {pageNumbers.map((pNo) => {
          const url = getPageUrl(pNo);
          const pageMeta = pages.find((p) => p.page_no === pNo) ?? pages[pNo - 1] ?? null;
          const pageBlocks = blocksByPage.get(pNo) ?? [];
          const displayWidthPx = Math.round((FIXED_VIEWER_WIDTH * zoom) / 100);
          const pageKey = `${streamKey}:${pNo}`;
          const hasFailed = Boolean(failedPages[pageKey]);

          return (
            <div
              key={pageKey}
              ref={(el) => {
                pageRefs.current[pNo] = el;
              }}
              data-page={pNo}
              className="relative rounded-lg border border-[#e7e7e7] bg-white shadow-sm"
              style={{
                width: `${displayWidthPx}px`,
                aspectRatio:
                  pageMeta && pageMeta.width > 0 && pageMeta.height > 0
                    ? `${pageMeta.width} / ${pageMeta.height}`
                    : undefined,
                transform: rotation ? `rotate(${rotation}deg)` : undefined,
              }}
            >
              {hasFailed ? (
                <div className="flex h-full min-h-[240px] flex-col items-center justify-center gap-2 p-4 text-xs text-[#d93645]">
                  <p>
                    Failed to render page {pNo} of {filename}
                  </p>
                  {openUrl && (
                    <a
                      href={openUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded border border-[#e7e7e7] bg-white px-2.5 py-1 text-[#171717] hover:bg-[#f7f7f8]"
                    >
                      Open original file
                    </a>
                  )}
                </div>
              ) : (
                <>
                  <img
                    src={url}
                    alt={`${filename} page ${pNo}`}
                    loading={pNo <= 2 ? "eager" : "lazy"}
                    onLoad={() => {
                      setFailedPages((prev) => {
                        if (!prev[pageKey]) return prev;
                        const next = { ...prev };
                        delete next[pageKey];
                        return next;
                      });
                    }}
                    onError={() => setFailedPages((prev) => ({ ...prev, [pageKey]: true }))}
                    className="block h-auto w-full rounded-lg select-none"
                    draggable={false}
                  />
                  {showBbox && pageMeta && (
                    <BboxOverlay
                      pageMeta={pageMeta}
                      blocks={pageBlocks}
                      highlightedBlockId={highlightedBlockId}
                      onSelectBlock={onSelectBlock}
                    />
                  )}
                </>
              )}
            </div>
          );
        })}
      </div>
    </ViewerShell>
  );
}

/** Centered, scrollable DOCX viewer inside the unified shell with best-effort block scroll sync. */
function UnifiedDocxViewer({
  filename,
  sourceUrl,
  blocks,
  highlightedBlockId,
  headerRightExtra,
}: {
  filename: string;
  sourceUrl: string | null;
  blocks: UnifiedBlock[];
  highlightedBlockId: string | null;
  headerRightExtra?: ReactNode;
}) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(100);
  const [rotation, setRotation] = useState(0);
  const [contentSize, setContentSize] = useState<{ width: number; height: number } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fitToWidth = useCallback(() => {
    const container = scrollRef.current;
    if (!container) return;
    const availW = Math.max(240, container.clientWidth - 64);
    const nextZoom = Math.max(30, Math.min(250, Math.round((availW / FIXED_VIEWER_WIDTH) * 100)));
    setZoom(nextZoom);
  }, []);

  useEffect(() => {
    if (!sourceUrl) {
      setError(`No source DOCX URL available for ${filename}`);
      return;
    }
    const host = hostRef.current;
    if (!host) return;

    let cancelled = false;
    setLoading(true);
    setError(null);
    setContentSize(null);
    host.innerHTML = "";

    fetch(sourceUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled || !hostRef.current) return;
        return renderAsync(buf, hostRef.current, undefined, {
          className: "documind-docx",
          inWrapper: true,
          ignoreWidth: false,
          ignoreHeight: false,
          renderHeaders: true,
          renderFooters: true,
          renderFootnotes: true,
        });
      })
      .then(() => {
        if (cancelled || !hostRef.current) return;
        const w = hostRef.current.scrollWidth;
        const h = hostRef.current.scrollHeight;
        if (w > 0 && h > 0) {
          setContentSize({ width: w, height: h });
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to render DOCX preview");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [sourceUrl, filename]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const w = host.scrollWidth;
      const h = host.scrollHeight;
      if (w > 0 && h > 0) {
        setContentSize((prev) =>
          prev && prev.width === w && prev.height === h ? prev : { width: w, height: h },
        );
      }
    });
    ro.observe(host);
    return () => ro.disconnect();
  }, []);

  // Best-effort scroll-to-block by matching text snippet inside rendered DOCX DOM
  useEffect(() => {
    if (!highlightedBlockId || !hostRef.current) return;
    const blk = blocks.find((b) => b.id === highlightedBlockId);
    const snippet = (blk?.text ?? "").replace(/\s+/g, " ").trim().slice(0, 48).toLowerCase();
    if (snippet.length < 4) return;

    const candidates = Array.from(
      hostRef.current.querySelectorAll("p, h1, h2, h3, h4, td, li"),
    );
    for (const el of candidates) {
      const txt = (el.textContent ?? "").replace(/\s+/g, " ").trim().toLowerCase();
      if (txt.includes(snippet)) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
        break;
      }
    }
  }, [highlightedBlockId, blocks]);

  const docxScale =
    contentSize && contentSize.width > 0
      ? (FIXED_VIEWER_WIDTH / contentSize.width) * (zoom / 100)
      : zoom / 100;

  return (
    <ViewerShell
      filename={filename}
      badge="DOCX Preview"
      openUrl={sourceUrl}
      headerRightExtra={headerRightExtra}
      scrollRef={scrollRef}
      toolbar={{
        zoom: {
          value: zoom,
          min: 30,
          max: 250,
          onZoomOut: () => setZoom((z) => Math.max(30, z - 10)),
          onZoomIn: () => setZoom((z) => Math.min(250, z + 10)),
          onFitWidth: fitToWidth,
        },
        rotate: {
          onRotate: () => setRotation((r) => (r + 90) % 360),
        },
      }}
    >
      {loading && (
        <div className="flex h-full items-center justify-center text-xs text-[#777777]">
          Rendering DOCX preview...
        </div>
      )}
      {error && !loading && (
        <div className="flex h-full items-center justify-center text-xs text-[#d93645]">
          {error}
        </div>
      )}
      <div
        className={loading || error ? "hidden" : "documind-docx-unified mx-auto"}
        style={
          contentSize
            ? {
                width: `${Math.round((FIXED_VIEWER_WIDTH * zoom) / 100)}px`,
                height: `${Math.round(contentSize.height * docxScale)}px`,
              }
            : undefined
        }
      >
        <div
          ref={hostRef}
          style={{
            width: contentSize ? `${contentSize.width}px` : "fit-content",
            transform: `scale(${docxScale})${rotation ? ` rotate(${rotation}deg)` : ""}`,
            transformOrigin: "top left",
          }}
        />
      </div>
    </ViewerShell>
  );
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
    <div>
      <div className="inline-block min-w-full overflow-hidden rounded-lg border border-[#e7e7e7] bg-white shadow-sm">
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

/** Unified XLSX viewer supporting both PDF-mode sheets and HTML Grid sheets. */
function UnifiedXlsxViewer({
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
  headerRightExtra,
}: {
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
  headerRightExtra?: ReactNode;
}) {
  const [sheets, setSheets] = useState<XlsxSheetInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
  }, [docId, onSheetChange]);

  const currentSheet = useMemo(
    () => sheets.find((s) => s.name === activeSheet) ?? sheets[0] ?? null,
    [sheets, activeSheet],
  );

  const sheetTabs =
    sheets.length > 0 ? (
      <div className="flex items-center gap-1 overflow-x-auto">
        <FileSpreadsheet className="mr-1 h-3.5 w-3.5 shrink-0 text-[#27934a]" />
        {sheets.map((s) => {
          const isActive = s.name === currentSheet?.name;
          return (
            <button
              key={s.name}
              type="button"
              onClick={() => {
                onSheetChange(s.name);
                onPageChange(1);
              }}
              className={`shrink-0 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                isActive
                  ? "bg-[#171717] text-white"
                  : "text-[#555555] hover:bg-[#f7f7f8] hover:text-[#171717]"
              }`}
            >
              {s.name}
            </button>
          );
        })}
      </div>
    ) : undefined;

  if (loading) {
    return (
      <ViewerShell
        filename={filename}
        badge="XLSX Workbook"
        openUrl={sourceUrl}
        headerRightExtra={headerRightExtra}
      >
        <div className="flex h-full items-center justify-center text-xs text-[#777777]">
          Loading workbook sheets...
        </div>
      </ViewerShell>
    );
  }

  if (error || !currentSheet) {
    return (
      <ViewerShell
        filename={filename}
        badge="XLSX Workbook"
        openUrl={sourceUrl}
        headerRightExtra={headerRightExtra}
      >
        <div className="flex h-full flex-col items-center justify-center p-8 text-center">
          <FileSpreadsheet className="h-9 w-9 text-[#27934a]" />
          <p className="mt-2 text-xs font-medium text-[#171717]">{filename}</p>
          {error && <p className="mt-1 text-xs text-[#d93645]">{error}</p>}
        </div>
      </ViewerShell>
    );
  }

  if (currentSheet.mode === "pdf") {
    const sheetBlocks = blocks.filter((b) => b.heading_path?.[0] === currentSheet.name);
    const sheetPages = currentSheet.pages ?? [];
    return (
      <UnifiedPageStream
        streamKey={`${docId}:${currentSheet.name}`}
        filename={filename}
        badge={`XLSX · ${currentSheet.name}`}
        openUrl={sourceUrl}
        pages={sheetPages}
        numPages={sheetPages.length || 1}
        blocks={sheetBlocks}
        getPageUrl={(pNo) =>
          `/api/documents/${encodeURIComponent(docId)}/sheets/${encodeURIComponent(currentSheet.name)}/pages/${pNo}?scale=2.0`
        }
        activePage={activePage}
        onPageChange={onPageChange}
        highlightedBlockId={highlightedBlockId}
        onSelectBlock={onSelectBlock}
        headerSubBar={sheetTabs}
        headerRightExtra={headerRightExtra}
      />
    );
  }

  return (
    <ViewerShell
      filename={filename}
      badge={`XLSX · ${currentSheet.name}`}
      openUrl={sourceUrl}
      headerSubBar={sheetTabs}
      headerRightExtra={headerRightExtra}
    >
      <ExcelGrid sheet={currentSheet} />
    </ViewerShell>
  );
}

/** Experimental unified document viewer routing PDF, DOCX, and XLSX through a consistent UI shell. */
export function UnifiedDocumentViewer(props: UnifiedDocumentViewerProps) {
  const ext = getExt(props.filename);

  if (props.isLoading) {
    const loadingBadge = !props.pdfUrl
      ? ext === "xlsx"
        ? "XLSX Workbook"
        : ext === "docx"
          ? "DOCX Preview"
          : ext
            ? ext.toUpperCase()
            : "FILE"
      : ext === "docx"
        ? "DOCX · PDF Route"
        : ext === "xlsx"
          ? "XLSX · PDF Route"
          : "PDF";
    return (
      <ViewerShell
        filename={props.filename}
        badge={loadingBadge}
        openUrl={props.pdfUrl ?? props.sourceUrl}
        headerRightExtra={props.headerRightExtra}
      >
        <div className="flex h-full items-center justify-center text-xs text-[#777777]">
          Loading document...
        </div>
      </ViewerShell>
    );
  }

  if (!props.pdfUrl && ext === "xlsx") {
    return (
      <UnifiedXlsxViewer
        docId={props.docId}
        filename={props.filename}
        sourceUrl={props.sourceUrl}
        blocks={props.blocks}
        activeSheet={props.activeSheet}
        onSheetChange={props.onSheetChange}
        activePage={props.activePage}
        onPageChange={props.onPageChange}
        highlightedBlockId={props.highlightedBlockId}
        onSelectBlock={props.onSelectBlock}
        headerRightExtra={props.headerRightExtra}
      />
    );
  }

  if (!props.pdfUrl && ext === "docx") {
    return (
      <UnifiedDocxViewer
        filename={props.filename}
        sourceUrl={props.sourceUrl}
        blocks={props.blocks}
        highlightedBlockId={props.highlightedBlockId}
        headerRightExtra={props.headerRightExtra}
      />
    );
  }

  if (!props.pdfUrl) {
    return (
      <ViewerShell
        filename={props.filename}
        badge={ext ? ext.toUpperCase() : "FILE"}
        openUrl={props.sourceUrl}
        headerRightExtra={props.headerRightExtra}
      >
        <div className="flex h-full flex-col items-center justify-center text-center">
          <p className="text-sm font-medium text-[#171717]">{props.filename}</p>
          <p className="mt-1 max-w-sm text-xs text-[#777777]">
            This document was parsed directly via the CPU XML/text pipeline (no PDF preview
            generated). Use the Markdown, JSON, Diagrams, and Assets tabs on the right to inspect
            extracted content.
          </p>
        </div>
      </ViewerShell>
    );
  }

  return (
    <UnifiedPageStream
      streamKey={props.docId}
      filename={props.filename}
      badge={ext === "docx" ? "DOCX · PDF Route" : ext === "xlsx" ? "XLSX · PDF Route" : "PDF"}
      openUrl={props.pdfUrl}
      pages={props.pages}
      numPages={props.numPages}
      blocks={props.blocks}
      getPageUrl={(pNo) =>
        `/api/documents/${encodeURIComponent(props.docId)}/pages/${pNo}?scale=2.0`
      }
      activePage={props.activePage}
      onPageChange={props.onPageChange}
      highlightedBlockId={props.highlightedBlockId}
      onSelectBlock={props.onSelectBlock}
      headerRightExtra={props.headerRightExtra}
    />
  );
}

