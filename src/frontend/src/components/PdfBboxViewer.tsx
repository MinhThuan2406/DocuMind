import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  EyeOff,
  FileText,
  Maximize2,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { UnifiedBlock, UnifiedPage } from "../types/ir";

interface PdfBboxViewerProps {
  docId: string;
  pdfUrl: string | null;
  sourceUrl: string | null;
  filename: string;
  pages: UnifiedPage[];
  numPages?: number | null;
  blocks: UnifiedBlock[];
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

export function PdfBboxViewer({
  docId,
  pdfUrl,
  sourceUrl,
  filename,
  pages,
  numPages,
  blocks,
  activePage,
  onPageChange,
  highlightedBlockId,
  onSelectBlock,
}: PdfBboxViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const firstImgRef = useRef<HTMLImageElement | null>(null);
  const autoFittedDocRef = useRef<string | null>(null);
  const visiblePageRef = useRef<number>(activePage);
  const lastScrolledBlockRef = useRef<string | null>(null);
  const suppressObserverUntilRef = useRef<number>(0);

  const [zoom, setZoom] = useState(55);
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
      const pNo = b.provenance?.page_no;
      const bbox = b.provenance?.bbox;
      if (typeof pNo === "number" && Array.isArray(bbox) && bbox.length === 4) {
        const list = map.get(pNo);
        if (list) list.push(b);
        else map.set(pNo, [b]);
      }
    }
    return map;
  }, [blocks]);

  const scrollToPage = useCallback(
    (targetPage: number, blockId?: string | null) => {
      const next = Math.min(Math.max(1, targetPage), totalPages);
      visiblePageRef.current = next;
      suppressObserverUntilRef.current = Date.now() + 600;
      onPageChange(next);

      if (blockId) {
        const bboxEl = document.getElementById(`pdf-bbox-${blockId}`);
        if (bboxEl) {
          bboxEl.scrollIntoView({ behavior: "smooth", block: "center" });
          return;
        }
      }
      pageRefs.current[next]?.scrollIntoView({ behavior: "smooth", block: "start" });
    },
    [onPageChange, totalPages],
  );

  // Sync external activePage / highlightedBlockId changes (e.g. clicking a block in the inspector)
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
      const bboxEl = document.getElementById(`pdf-bbox-${highlightedBlockId}`);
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

  // Track which page is most visible while scrolling
  useEffect(() => {
    const root = containerRef.current;
    if (!root || !pdfUrl) return;

    const ratios = new Map<number, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const pNo = Number((entry.target as HTMLElement).dataset.page);
          if (!Number.isNaN(pNo)) {
            ratios.set(pNo, entry.intersectionRatio);
          }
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
      {
        root,
        threshold: [0, 0.15, 0.35, 0.6, 0.85],
      },
    );

    for (const pNo of pageNumbers) {
      const el = pageRefs.current[pNo];
      if (el) observer.observe(el);
    }

    return () => observer.disconnect();
  }, [pdfUrl, pageNumbers, onPageChange]);

  const handleFitWidth = useCallback(() => {
    if (!containerRef.current) return;
    const firstMeta = pages[0];
    const baseW =
      firstMeta && firstMeta.width > 0
        ? firstMeta.width
        : firstImgRef.current?.naturalWidth || 1200;
    const availW = Math.max(240, containerRef.current.clientWidth - 64);
    const fitPct = Math.round((availW / baseW) * 100);
    setZoom(Math.min(250, Math.max(15, fitPct)));
  }, [pages]);

  if (!pdfUrl) {
    return (
      <div className="flex h-full flex-col items-center justify-center bg-[#f7f7f8] p-8 text-center">
        <FileText className="h-10 w-10 text-[#777777]" />
        <p className="mt-3 text-sm font-medium text-[#171717]">{filename}</p>
        <p className="mt-1 max-w-sm text-xs text-[#777777]">
          This document was parsed directly via the CPU XML/text pipeline (no PDF preview generated).
          Use the Markdown, JSON, Diagrams, and Assets tabs on the right to inspect extracted content.
        </p>
        {sourceUrl && (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noreferrer"
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-[#e7e7e7] bg-white px-3 py-1.5 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8]"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            <span>Open original file</span>
          </a>
        )}
      </div>
    );
  }

  return (
    <div className="relative flex h-full flex-col bg-[#f7f7f8]">
      <div ref={containerRef} className="flex-1 overflow-auto p-6 pb-20">
        <div className="mx-auto flex w-fit flex-col items-center gap-4">
          {pageNumbers.map((pNo) => {
            const pageImageUrl = `/api/documents/${encodeURIComponent(docId)}/pages/${pNo}?scale=2.0`;
            const pageMeta = pages.find((p) => p.page_no === pNo) ?? pages[pNo - 1] ?? null;
            const pageBlocks = blocksByPage.get(pNo) ?? [];
            const displayWidthPx =
              pageMeta && pageMeta.width > 0
                ? Math.round((pageMeta.width * zoom) / 100)
                : Math.round((1200 * zoom) / 100);
            const pageKey = `${docId}:${pNo}`;
            const hasFailed = Boolean(failedPages[pageKey]);

            return (
              <div
                key={`${docId}-page-${pNo}`}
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
                    <a
                      href={pdfUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded border border-[#e7e7e7] bg-white px-2.5 py-1 text-[#171717] hover:bg-[#f7f7f8]"
                    >
                      Open PDF directly
                    </a>
                  </div>
                ) : (
                  <>
                    <img
                      ref={pNo === 1 ? firstImgRef : undefined}
                      src={pageImageUrl}
                      alt={`${filename} page ${pNo}`}
                      loading="lazy"
                      onLoad={() => {
                        if (pNo === 1 && autoFittedDocRef.current !== docId) {
                          autoFittedDocRef.current = docId;
                          handleFitWidth();
                        }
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

                    {showBbox && pageMeta && pageMeta.width > 0 && pageMeta.height > 0 && (
                      <div className="pointer-events-none absolute inset-0">
                        {pageBlocks.map((blk) => {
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
                              id={`pdf-bbox-${blk.id}`}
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
                  </>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Floating bottom toolbar */}
      <div className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center">
        <div className="pointer-events-auto flex items-center gap-1 rounded-full border border-[#e7e7e7] bg-white/95 px-3 py-1.5 text-xs text-[#171717] shadow-md backdrop-blur-xs">
          <button
            type="button"
            disabled={clampedPage <= 1}
            onClick={() => scrollToPage(clampedPage - 1)}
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
            onClick={() => scrollToPage(clampedPage + 1)}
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

          <a
            href={pdfUrl}
            target="_blank"
            rel="noreferrer"
            className="rounded-full p-1 text-[#777777] hover:bg-[#f7f7f8] hover:text-[#171717]"
            title="Open PDF in new tab"
          >
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>
    </div>
  );
}
