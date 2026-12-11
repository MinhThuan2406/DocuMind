import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { UnifiedBlock, UnifiedPage } from "../../types/ir";
import { BboxOverlay } from "./BboxOverlay";
import "./unified-viewer.css";
import { ViewerShell } from "./ViewerShell";

export interface UnifiedDocumentViewerProps {
  docId: string;
  filename: string;
  pdfUrl: string | null;
  sourceUrl: string | null;
  pages: UnifiedPage[];
  pdfMeta?: {
    mtime: number;
    pages: UnifiedPage[];
  };
  numPages?: number | null;
  blocks: UnifiedBlock[];
  activePage: number;
  onPageChange?: (page: number) => void;
  highlightedBlockId: string | null;
  pdfJumpRequest?: { blockId: string; pageNo: number; nonce: number } | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  onSelectPage?: (pageNo: number) => void;
  isLoading?: boolean;
  headerRightExtra?: ReactNode;
}

function getExt(filename: string): string {
  const idx = filename.lastIndexOf(".");
  return idx >= 0 ? filename.slice(idx + 1).toLowerCase() : "";
}

interface LazyPageImageProps {
  pageNo: number;
  imgUrl: string;
  baseWidth: number;
  baseHeight: number;
  zoom: number;
  rotation: number;
  bboxPageMeta?: UnifiedPage;
  blocks: UnifiedBlock[];
  showBboxes: boolean;
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  onSelectPage?: (pageNo: number) => void;
  registerPageEl: (pageNo: number, el: HTMLDivElement | null) => void;
}

const LazyPageImage = memo(function LazyPageImage({
  pageNo,
  imgUrl,
  baseWidth,
  baseHeight,
  zoom,
  rotation,
  bboxPageMeta,
  blocks,
  showBboxes,
  highlightedBlockId,
  onSelectBlock,
  onSelectPage,
  registerPageEl,
}: LazyPageImageProps) {
  const [failed, setFailed] = useState(false);

  const setRef = useCallback(
    (el: HTMLDivElement | null) => {
      registerPageEl(pageNo, el);
    },
    [pageNo, registerPageEl],
  );

  const isRotated90 = rotation % 180 !== 0;
  const displayW = Math.round(baseWidth * zoom);
  const displayH = Math.round(baseHeight * zoom);
  const outerW = isRotated90 ? displayH : displayW;
  const outerH = isRotated90 ? displayW : displayH;

  return (
    <div
      ref={setRef}
      data-page-no={pageNo}
      style={{ width: `${outerW}px`, height: `${outerH}px` }}
      className="relative flex shrink-0 items-center justify-center overflow-hidden rounded border border-[#e7e7e7] bg-white shadow-xs"
    >
      <div
        style={{
          width: `${displayW}px`,
          height: `${displayH}px`,
          transform: rotation ? `rotate(${rotation}deg)` : undefined,
        }}
        className="relative shrink-0"
      >
        {failed ? (
          <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-[#fafafa] text-xs text-[#d93645]">
            <span>Page {pageNo}: failed to load</span>
            <button
              type="button"
              onClick={() => setFailed(false)}
              className="rounded border border-[#d93645]/30 bg-white px-2 py-0.5 text-[11px] hover:bg-[#fff5f5]"
            >
              Retry
            </button>
          </div>
        ) : (
          <img
            src={imgUrl}
            alt={`Page ${pageNo}`}
            loading={pageNo <= 2 ? "eager" : "lazy"}
            decoding="async"
            draggable={false}
            onError={() => setFailed(true)}
            onClick={() => onSelectPage?.(pageNo)}
            style={{ width: `${displayW}px`, height: `${displayH}px` }}
            className={`block select-none bg-white ${onSelectPage ? "cursor-pointer" : ""}`}
          />
        )}
        {!failed && showBboxes && bboxPageMeta && blocks.length > 0 && (
          <BboxOverlay
            pageMeta={bboxPageMeta}
            blocks={blocks}
            highlightedBlockId={highlightedBlockId}
            onSelectBlock={onSelectBlock}
          />
        )}
      </div>
    </div>
  );
});

/** Smooth 60fps PDF viewer backed by `/tmp`-cached Chromium WebP page images + BBox overlay. */
export function UnifiedDocumentViewer({
  docId,
  filename,
  pdfUrl,
  sourceUrl,
  pages,
  pdfMeta,
  numPages,
  blocks,
  activePage,
  highlightedBlockId,
  pdfJumpRequest,
  onSelectBlock,
  onSelectPage,
  isLoading,
  headerRightExtra,
}: UnifiedDocumentViewerProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const lastJumpNonceRef = useRef<number>(0);
  const suppressObserverUntilRef = useRef<number>(0);

  // Local currentPage avoids re-rendering parent ParsingReviewView (Markdown column) while scrolling
  const [currentPage, setCurrentPage] = useState(1);
  const [containerWidth, setContainerWidth] = useState(0);
  const [zoom, setZoom] = useState(1.0);
  const [rotation, setRotation] = useState(0);
  const [showBboxes, setShowBboxes] = useState(true);

  // Measure scroll viewport width so zoom=1.0 (100%) always equals exact fit-to-width
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const update = () => {
      const w = Math.floor(el.clientWidth);
      if (w > 0) setContainerWidth((prev) => (prev === w ? prev : w));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [docId, isLoading]);

  const ext = getExt(filename);
  const badge =
    ext === "docx" ? "DOCX · PDF" : ext === "xlsx" ? "XLSX · PDF" : ext === "pptx" ? "PPTX · PDF" : "PDF";

  // Build exact per-page display geometry from real PDF metadata (prevents layout shift)
  const displayPages = useMemo<UnifiedPage[]>(() => {
    if (pdfMeta?.pages && pdfMeta.pages.length > 0) {
      return pdfMeta.pages;
    }
    if (pages.length > 0) {
      return pages;
    }
    const maxBlockPage = blocks.reduce((acc, b) => Math.max(acc, b.provenance?.page_no ?? 0), 0);
    const count = Math.max(numPages ?? 0, maxBlockPage, pdfUrl ? 1 : 0);
    return Array.from({ length: count }, (_, i) => ({
      page_no: i + 1,
      width: 612,
      height: 792,
    }));
  }, [pdfMeta, pages, blocks, numPages, pdfUrl]);

  const totalPages = displayPages.length;
  const cacheVersion = pdfMeta?.mtime ? String(pdfMeta.mtime) : "1";

  // Paddle pixel-space metadata for accurate % BBox positioning
  const bboxMetaByPage = useMemo(() => {
    const map = new Map<number, UnifiedPage>();
    for (const p of pages) map.set(p.page_no, p);
    return map;
  }, [pages]);

  const blocksByPage = useMemo(() => {
    const map = new Map<number, UnifiedBlock[]>();
    for (const b of blocks) {
      const pNo = b.provenance?.page_no;
      if (pNo && b.provenance?.bbox) {
        const arr = map.get(pNo) ?? [];
        arr.push(b);
        map.set(pNo, arr);
      }
      for (const eb of b.provenance?.extra_bboxes ?? []) {
        if (!eb.page_no || !eb.bbox || eb.bbox.length < 4) continue;
        const arr = map.get(eb.page_no) ?? [];
        arr.push({
          ...b,
          provenance: {
            ...b.provenance,
            page_no: eb.page_no,
            bbox: eb.bbox,
          },
        });
        map.set(eb.page_no, arr);
      }
    }
    return map;
  }, [blocks]);

  const registerPageEl = useCallback((pageNo: number, el: HTMLDivElement | null) => {
    pageRefs.current[pageNo] = el;
  }, []);

  // Reset zoom to 100% when switching documents
  useEffect(() => {
    pageRefs.current = {};
    setCurrentPage(1);
    setZoom(1.0);
    setRotation(0);
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [docId]);

  // Lightweight local-only scroll tracking (never triggers parent re-renders)
  useEffect(() => {
    const root = scrollRef.current;
    if (!root || totalPages <= 0) return;

    const ratios = new Map<number, number>();
    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const pNo = Number((entry.target as HTMLElement).dataset.pageNo);
          if (pNo) ratios.set(pNo, entry.isIntersecting ? entry.intersectionRatio : 0);
        }
        if (Date.now() < suppressObserverUntilRef.current) return;
        let bestPage = 0;
        let bestRatio = 0;
        for (const [pNo, r] of ratios.entries()) {
          if (r > bestRatio) {
            bestRatio = r;
            bestPage = pNo;
          }
        }
        if (bestPage > 0) {
          setCurrentPage((prev) => (prev === bestPage ? prev : bestPage));
        }
      },
      { root, threshold: [0, 0.25, 0.5, 0.75, 1] },
    );

    for (const p of displayPages) {
      const el = pageRefs.current[p.page_no];
      if (el) obs.observe(el);
    }
    return () => obs.disconnect();
  }, [docId, totalPages, displayPages]);

  const jumpToPage = useCallback(
    (pageNo: number) => {
      const clamped = Math.max(1, Math.min(totalPages || 1, pageNo));
      suppressObserverUntilRef.current = Date.now() + 200;
      setCurrentPage(clamped);
      const el = pageRefs.current[clamped];
      if (el) el.scrollIntoView({ behavior: "auto", block: "start" });
    },
    [totalPages],
  );

  // Sync PDF scroll ONLY when triggered from the right-hand Inspector (never yank PDF when clicking inside PDF)
  useEffect(() => {
    if (!pdfJumpRequest || pdfJumpRequest.nonce === lastJumpNonceRef.current) return;
    lastJumpNonceRef.current = pdfJumpRequest.nonce;
    const targetPage = pdfJumpRequest.pageNo || activePage;
    if (targetPage) {
      jumpToPage(targetPage);
    }
    requestAnimationFrame(() => {
      const bboxEl = document.getElementById(`unified-bbox-${pdfJumpRequest.blockId}`);
      if (bboxEl) bboxEl.scrollIntoView({ behavior: "auto", block: "center" });
    });
  }, [pdfJumpRequest, activePage, jumpToPage]);

  const safeCurrentPage = Math.max(1, Math.min(totalPages || 1, currentPage));
  const targetFitWidth = Math.max(240, containerWidth > 80 ? containerWidth - 48 : 640);

  if (isLoading) {
    return (
      <ViewerShell
        filename={filename}
        badge={badge}
        openUrl={pdfUrl ?? sourceUrl}
        headerRightExtra={headerRightExtra}
      >
        <div className="flex h-full items-center justify-center text-xs text-[#777777]">
          Loading document...
        </div>
      </ViewerShell>
    );
  }

  if (!pdfUrl || totalPages === 0) {
    return (
      <ViewerShell
        filename={filename}
        badge={badge}
        openUrl={pdfUrl ?? sourceUrl}
        headerRightExtra={headerRightExtra}
      >
        <div className="flex h-full flex-col items-center justify-center p-6 text-center">
          <p className="text-sm font-medium text-[#171717]">{filename}</p>
          <p className="mt-1 max-w-sm text-xs text-[#777777]">
            No PDF preview available for this document.
          </p>
        </div>
      </ViewerShell>
    );
  }

  return (
    <ViewerShell
      filename={filename}
      badge={badge}
      openUrl={pdfUrl}
      scrollRef={scrollRef}
      headerRightExtra={headerRightExtra}
      toolbar={{
        page: {
          current: safeCurrentPage,
          total: totalPages,
          onPrev: () => jumpToPage(safeCurrentPage - 1),
          onNext: () => jumpToPage(safeCurrentPage + 1),
        },
        zoom: {
          value: Math.round(zoom * 100),
          min: 40,
          max: 250,
          onZoomOut: () => setZoom((z) => Math.max(0.4, +(z - 0.15).toFixed(2))),
          onZoomIn: () => setZoom((z) => Math.min(2.5, +(z + 0.15).toFixed(2))),
        },
        rotate: {
          onRotate: () => setRotation((r) => (r + 90) % 360),
        },
        bbox: {
          visible: showBboxes,
          onToggle: () => setShowBboxes((v) => !v),
        },
      }}
    >
      <div className="flex flex-col items-center gap-4">
        {displayPages.map((pg) => {
          const basisW = rotation % 180 === 0 ? pg.width : pg.height;
          const fitScale = basisW > 0 ? targetFitWidth / basisW : 1.0;
          return (
            <LazyPageImage
              key={`${docId}-p${pg.page_no}-${cacheVersion}`}
              pageNo={pg.page_no}
              imgUrl={`/api/documents/${encodeURIComponent(docId)}/pages/${pg.page_no}?scale=1.5&v=${encodeURIComponent(cacheVersion)}`}
              baseWidth={pg.width}
              baseHeight={pg.height}
              zoom={fitScale * zoom}
              rotation={rotation}
              bboxPageMeta={bboxMetaByPage.get(pg.page_no)}
              blocks={blocksByPage.get(pg.page_no) ?? []}
              showBboxes={showBboxes}
              highlightedBlockId={highlightedBlockId}
              onSelectBlock={onSelectBlock}
              onSelectPage={onSelectPage}
              registerPageEl={registerPageEl}
            />
          );
        })}
      </div>
    </ViewerShell>
  );
}
