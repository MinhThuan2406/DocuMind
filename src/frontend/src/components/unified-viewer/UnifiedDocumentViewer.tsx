import { ChevronDown, ChevronRight } from "lucide-react";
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

const COMMENT_RAIL_W = 216;

interface LazyPageImageProps {
  docId: string;
  pageNo: number;
  imgUrl: string;
  baseWidth: number;
  baseHeight: number;
  zoom: number;
  rotation: number;
  bboxPageMeta?: UnifiedPage;
  blocks: UnifiedBlock[];
  pageComments: UnifiedBlock[];
  pageNotes: UnifiedBlock[];
  showBboxes: boolean;
  highlightedBlockId: string | null;
  onSelectBlock: (block: UnifiedBlock) => void;
  onSelectPage?: (pageNo: number) => void;
  registerPageEl: (pageNo: number, el: HTMLDivElement | null) => void;
}

const LazyPageImage = memo(function LazyPageImage({
  docId,
  pageNo,
  imgUrl,
  baseWidth,
  baseHeight,
  zoom,
  rotation,
  bboxPageMeta,
  blocks,
  pageComments,
  pageNotes,
  showBboxes,
  highlightedBlockId,
  onSelectBlock,
  onSelectPage,
  registerPageEl,
}: LazyPageImageProps) {
  const [failed, setFailed] = useState(false);
  const [expandedCommentId, setExpandedCommentId] = useState<string | null>(null);
  const [notesExpanded, setNotesExpanded] = useState(false);
  const [hoveredCommentId, setHoveredCommentId] = useState<string | null>(null);

  const setRef = useCallback(
    (el: HTMLDivElement | null) => {
      registerPageEl(pageNo, el);
    },
    [pageNo, registerPageEl],
  );

  // Auto-expand matching comment card or speaker note when selected from the Inspector
  useEffect(() => {
    if (!highlightedBlockId) return;
    if (pageComments.some((c) => c.id === highlightedBlockId)) {
      setExpandedCommentId(highlightedBlockId);
    }
    if (pageNotes.some((n) => n.id === highlightedBlockId)) {
      setNotesExpanded(true);
    }
  }, [highlightedBlockId, pageComments, pageNotes]);

  const isRotated90 = rotation % 180 !== 0;
  const displayW = Math.round(baseWidth * zoom);
  const displayH = Math.round(baseHeight * zoom);
  const outerW = isRotated90 ? displayH : displayW;
  const outerH = isRotated90 ? displayW : displayH;
  const hasComments = pageComments.length > 0;
  const hasNotes = pageNotes.length > 0;
  const totalRowW = outerW + (hasComments ? COMMENT_RAIL_W : 0);

  return (
    <div
      ref={setRef}
      data-page-no={pageNo}
      style={{ width: `${totalRowW}px` }}
      className="flex shrink-0 flex-col overflow-hidden rounded border border-[#e7e7e7] bg-white shadow-xs"
    >
      <div className="flex items-stretch">
        <div
          style={{ width: `${outerW}px`, height: `${outerH}px` }}
          className="relative flex shrink-0 items-center justify-center overflow-hidden bg-white"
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
            {!failed && hasComments && bboxPageMeta && bboxPageMeta.width > 0 && bboxPageMeta.height > 0 && (
              <div className="pointer-events-none absolute inset-0">
                {pageComments.map((cm, idx) => {
                  const bb = cm.provenance?.bbox;
                  if (!bb || bb.length < 4) return null;
                  const leftPct = Math.min(96, Math.max(2, (bb[2] / bboxPageMeta.width) * 100));
                  const topPct = Math.min(96, Math.max(2, (bb[1] / bboxPageMeta.height) * 100));
                  const isActive =
                    cm.id === highlightedBlockId ||
                    cm.id === expandedCommentId ||
                    cm.id === hoveredCommentId;

                  // Resolve highlighted region box on hover/selection:
                  // use comment's own bbox when it is a real region; fall back to target block's bbox for point pins
                  let regionBox: number[] | null = null;
                  let regionDashed = false;
                  if (isActive) {
                    const bw = bb[2] - bb[0];
                    const bh = bb[3] - bb[1];
                    const isPointPin = cm.provenance?.bbox_source !== "cell" && bw <= 44 && bh <= 36;
                    if (!isPointPin && bw > 0 && bh > 0) {
                      regionBox = bb;
                    } else {
                      const payload = (cm.payload ?? {}) as Record<string, unknown>;
                      const targetId = typeof payload.target_block_id === "string" ? payload.target_block_id : "";
                      const targetBlk = targetId ? blocks.find((b) => b.id === targetId) : undefined;
                      const tbb = targetBlk?.provenance?.bbox;
                      if (tbb && tbb.length >= 4) {
                        regionBox = tbb;
                        regionDashed = true;
                      } else if (!targetId) {
                        // Slide-level / page-level comment -> highlight full page border
                        regionBox = [0, 0, bboxPageMeta.width, bboxPageMeta.height];
                        regionDashed = true;
                      }
                    }
                  }

                  return (
                    <div key={cm.id}>
                      {regionBox && (
                        <div
                          style={{
                            left: `${Math.max(0, (regionBox[0] / bboxPageMeta.width) * 100)}%`,
                            top: `${Math.max(0, (regionBox[1] / bboxPageMeta.height) * 100)}%`,
                            width: `${Math.min(100, ((regionBox[2] - regionBox[0]) / bboxPageMeta.width) * 100)}%`,
                            height: `${Math.min(100, ((regionBox[3] - regionBox[1]) / bboxPageMeta.height) * 100)}%`,
                          }}
                          className={`pointer-events-none absolute z-10 rounded-[2px] border transition-opacity ${
                            regionDashed
                              ? "border-dashed border-[#7b35d8]/75 bg-[#7b35d8]/10"
                              : "border-[#7b35d8]/80 bg-[#7b35d8]/15"
                          }`}
                        />
                      )}
                      <button
                        id={`unified-bbox-${cm.id}`}
                        type="button"
                        onMouseEnter={() => setHoveredCommentId(cm.id)}
                        onMouseLeave={() => setHoveredCommentId((prev) => (prev === cm.id ? null : prev))}
                        onClick={(e) => {
                          e.stopPropagation();
                          setExpandedCommentId((prev) => (prev === cm.id ? null : cm.id));
                          onSelectBlock(cm);
                        }}
                        style={{ left: `${leftPct}%`, top: `${topPct}%` }}
                        title={`Comment #${idx + 1}: ${(cm.text || "").slice(0, 80)}`}
                        className={`pointer-events-auto absolute -translate-x-1/2 -translate-y-1/2 flex h-4 min-w-4 items-center justify-center rounded-full px-1 text-[9px] font-semibold shadow-xs transition-transform hover:scale-110 ${
                          isActive
                            ? "z-20 bg-[#7b35d8] text-white ring-2 ring-[#7b35d8]/30"
                            : "z-10 bg-[#171717]/85 text-white hover:bg-[#7b35d8]"
                        }`}
                      >
                        {idx + 1}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {hasComments && (
          <div
            style={{ width: `${COMMENT_RAIL_W}px`, height: `${outerH}px` }}
            className="flex shrink-0 flex-col border-l border-[#e7e7e7] bg-[#fafafa]"
          >
            <div className="flex items-center justify-between border-b border-[#e7e7e7] px-2.5 py-1.5 text-[10px] font-semibold uppercase tracking-wide text-[#777777]">
              <span>Comments</span>
              <span className="tabular-nums">{pageComments.length}</span>
            </div>
            <div className="flex-1 space-y-1.5 overflow-y-auto p-2">
              {pageComments.map((cm, idx) => {
                const payload = (cm.payload ?? {}) as Record<string, unknown>;
                const author = typeof payload.author === "string" ? payload.author.trim() : "";
                const resolved = Boolean(payload.resolved);
                const anchor = typeof payload.anchor_text === "string" ? payload.anchor_text.trim() : "";
                const replies = Array.isArray(payload.replies)
                  ? (payload.replies as Array<{ author?: string; text?: string }>)
                  : [];
                const attachedImgs = blocks
                  .filter(
                    (b) =>
                      b.type === "figure" &&
                      (b.payload as Record<string, unknown> | undefined)?.parent_comment_id === cm.id,
                  )
                  .map((b) => ({
                    block: b,
                    path: String((b.payload as Record<string, unknown> | undefined)?.image_path ?? "").trim(),
                  }))
                  .filter((x) => x.path.length > 0);
                const isSelected = cm.id === highlightedBlockId;
                const isExpanded = expandedCommentId === cm.id;

                return (
                  <div
                    key={cm.id}
                    onMouseEnter={() => setHoveredCommentId(cm.id)}
                    onMouseLeave={() => setHoveredCommentId((prev) => (prev === cm.id ? null : prev))}
                    onClick={() => {
                      setExpandedCommentId((prev) => (prev === cm.id ? null : cm.id));
                      onSelectBlock(cm);
                    }}
                    className={`cursor-pointer rounded-md border p-2 text-[11px] transition-colors ${
                      isSelected
                        ? "border-[#7b35d8] bg-[#f3ecfc]/45 ring-1 ring-[#7b35d8]"
                        : "border-[#e7e7e7] bg-white hover:border-[#cccccc]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1 text-[10px] text-[#777777]">
                      <span className="truncate font-semibold text-[#171717]">
                        #{idx + 1}
                        {author ? ` · ${author}` : ""}
                      </span>
                      {resolved && (
                        <span className="shrink-0 rounded bg-[#f1f5f9] px-1 py-0.2 text-[9px] text-[#555555]">
                          resolved
                        </span>
                      )}
                    </div>
                    {isExpanded && anchor && (
                      <p className="mt-1 truncate text-[10px] italic text-[#777777]">
                        on &ldquo;{anchor}&rdquo;
                      </p>
                    )}
                    <p
                      className={`mt-1 whitespace-pre-wrap break-words text-[11px] leading-snug text-[#27272a] ${
                        isExpanded ? "" : "line-clamp-2"
                      }`}
                    >
                      {cm.text}
                    </p>
                    {!isExpanded && (replies.length > 0 || attachedImgs.length > 0) && (
                      <p className="mt-1 text-[10px] text-[#777777]">
                        {[
                          replies.length > 0 ? `+${replies.length} ${replies.length === 1 ? "reply" : "replies"}` : "",
                          attachedImgs.length > 0 ? `+${attachedImgs.length} ${attachedImgs.length === 1 ? "image" : "images"}` : "",
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </p>
                    )}
                    {isExpanded && attachedImgs.length > 0 && (
                      <div className="mt-1.5 space-y-1.5">
                        {attachedImgs.map(({ block: imgBlk, path }) => {
                          const imgSrc = `/files/${encodeURIComponent(docId)}/${path
                            .split("/")
                            .map(encodeURIComponent)
                            .join("/")}`;
                          return (
                            <img
                              key={imgBlk.id}
                              src={imgSrc}
                              alt={`Comment #${idx + 1} attachment`}
                              loading="lazy"
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectBlock(imgBlk);
                              }}
                              className="max-h-28 w-full rounded border border-[#e7e7e7] bg-white object-contain hover:border-[#7b35d8]"
                            />
                          );
                        })}
                      </div>
                    )}
                    {isExpanded && replies.length > 0 && (
                      <div className="mt-1.5 space-y-1 border-t border-[#eeeeee] pt-1.5">
                        {replies.map((rep, rIdx) => (
                          <div key={rIdx} className="text-[10px] leading-snug text-[#52525b]">
                            {rep.author && (
                              <span className="font-semibold text-[#171717]">{rep.author}: </span>
                            )}
                            <span>{rep.text}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {hasNotes && (
        <div className="border-t border-[#e7e7e7] bg-[#fafafa]">
          {pageNotes.map((note) => {
            const isSelected = note.id === highlightedBlockId;
            const firstLine = (note.text || "").split("\n")[0] ?? "";
            return (
              <div
                key={note.id}
                onClick={() => {
                  setNotesExpanded((prev) => !prev);
                  onSelectBlock(note);
                }}
                className={`cursor-pointer px-3 py-1.5 text-[11px] transition-colors ${
                  isSelected ? "bg-[#f3ecfc]/50" : "hover:bg-[#f2f2f4]"
                }`}
              >
                <div className="flex items-center gap-1.5 text-[#555555]">
                  {notesExpanded ? (
                    <ChevronDown className="h-3 w-3 shrink-0" />
                  ) : (
                    <ChevronRight className="h-3 w-3 shrink-0" />
                  )}
                  <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wide text-[#555555]">
                    Speaker Note
                  </span>
                  {!notesExpanded && firstLine && (
                    <span className="truncate text-[11px] text-[#777777]">— {firstLine}</span>
                  )}
                </div>
                {notesExpanded && (
                  <p className="mt-1 whitespace-pre-wrap break-words pl-4.5 text-[11px] leading-relaxed text-[#27272a]">
                    {note.text}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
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

  const { blocksByPage, commentsByPage, notesByPage } = useMemo(() => {
    const bMap = new Map<number, UnifiedBlock[]>();
    const cMap = new Map<number, UnifiedBlock[]>();
    const nMap = new Map<number, UnifiedBlock[]>();
    for (const b of blocks) {
      const pNo = b.provenance?.page_no;
      if (!pNo) continue;
      if (b.type === "comment") {
        const arr = cMap.get(pNo) ?? [];
        arr.push(b);
        cMap.set(pNo, arr);
        continue;
      }
      if (b.type === "note") {
        const arr = nMap.get(pNo) ?? [];
        arr.push(b);
        nMap.set(pNo, arr);
        continue;
      }
      if (b.provenance?.bbox) {
        const arr = bMap.get(pNo) ?? [];
        arr.push(b);
        bMap.set(pNo, arr);
      }
      for (const eb of b.provenance?.extra_bboxes ?? []) {
        if (!eb.page_no || !eb.bbox || eb.bbox.length < 4) continue;
        const arr = bMap.get(eb.page_no) ?? [];
        arr.push({
          ...b,
          provenance: {
            ...b.provenance,
            page_no: eb.page_no,
            bbox: eb.bbox,
          },
        });
        bMap.set(eb.page_no, arr);
      }
    }
    return { blocksByPage: bMap, commentsByPage: cMap, notesByPage: nMap };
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
          const pgComments = commentsByPage.get(pg.page_no) ?? [];
          const pgNotes = notesByPage.get(pg.page_no) ?? [];
          const basisW = rotation % 180 === 0 ? pg.width : pg.height;
          const availW = pgComments.length > 0 ? Math.max(200, targetFitWidth - COMMENT_RAIL_W) : targetFitWidth;
          const fitScale = basisW > 0 ? availW / basisW : 1.0;
          return (
            <LazyPageImage
              key={`${docId}-p${pg.page_no}-${cacheVersion}`}
              docId={docId}
              pageNo={pg.page_no}
              imgUrl={`/api/documents/${encodeURIComponent(docId)}/pages/${pg.page_no}?scale=1.5&v=${encodeURIComponent(cacheVersion)}`}
              baseWidth={pg.width}
              baseHeight={pg.height}
              zoom={fitScale * zoom}
              rotation={rotation}
              bboxPageMeta={bboxMetaByPage.get(pg.page_no)}
              blocks={blocksByPage.get(pg.page_no) ?? []}
              pageComments={pgComments}
              pageNotes={pgNotes}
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
