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
import * as pdfjsLib from "pdfjs-dist";
import { useEffect, useMemo, useRef, useState } from "react";
import type { UnifiedBlock, UnifiedPage } from "../types/ir";

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

interface PdfBboxViewerProps {
  docId: string;
  pdfUrl: string | null;
  sourceUrl: string | null;
  filename: string;
  pages: UnifiedPage[];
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
  blocks,
  activePage,
  onPageChange,
  highlightedBlockId,
  onSelectBlock,
}: PdfBboxViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [pdfNumPages, setPdfNumPages] = useState<number>(0);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [pdfLoading, setPdfLoading] = useState<boolean>(false);
  const [zoom, setZoom] = useState(75);
  const [rotation, setRotation] = useState(0);
  const [showBbox, setShowBbox] = useState(true);

  const totalPages = Math.max(1, pdfNumPages || pages.length || 1);

  const handleFitWidth = async () => {
    if (!pdfDoc || !containerRef.current) return;
    const clampedPage = Math.min(Math.max(1, activePage), pdfDoc.numPages);
    const page = await pdfDoc.getPage(clampedPage);
    const vp = page.getViewport({ scale: 1.25, rotation });
    const availW = Math.max(200, containerRef.current.clientWidth - 64);
    const fitPct = Math.round((availW / vp.width) * 100);
    setZoom(Math.min(250, Math.max(15, fitPct)));
  };

  // Load PDF document as ArrayBuffer via octet-stream endpoint (avoids IDM 204 hijack)
  useEffect(() => {
    if (!pdfUrl) {
      setPdfDoc(null);
      setPdfNumPages(0);
      setPdfError(null);
      return;
    }

    let cancelled = false;
    let loadingTask: pdfjsLib.PDFDocumentLoadingTask | null = null;
    const controller = new AbortController();
    setPdfLoading(true);
    setPdfError(null);

    const streamUrl = `/api/documents/${encodeURIComponent(docId)}/pdf-bytes`;

    fetch(streamUrl, { signal: controller.signal, cache: "no-store" })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} while loading PDF`);
        }
        return res.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        loadingTask = pdfjsLib.getDocument({
          data: new Uint8Array(buf),
          cMapUrl: "/pdfjs/cmaps/",
          cMapPacked: true,
          standardFontDataUrl: "/pdfjs/standard_fonts/",
        });
        return loadingTask.promise;
      })
      .then((doc) => {
        if (!doc || cancelled) return;
        setPdfDoc(doc);
        setPdfNumPages(doc.numPages);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if ((err as { name?: string })?.name === "AbortError") return;
        setPdfError(err instanceof Error ? err.message : String(err));
        setPdfDoc(null);
      })
      .finally(() => {
        if (!cancelled) setPdfLoading(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
      void loadingTask?.destroy();
    };
  }, [docId, pdfUrl]);

  // Render active page to canvas
  useEffect(() => {
    if (!pdfDoc || !canvasRef.current) return;
    const clampedPage = Math.min(Math.max(1, activePage), pdfDoc.numPages);

    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;

    pdfDoc
      .getPage(clampedPage)
      .then((page) => {
        if (cancelled || !canvasRef.current) return;
        const baseScale = (zoom / 100) * 1.25;
        const dpr = window.devicePixelRatio || 1;
        const viewport = page.getViewport({ scale: baseScale, rotation });
        const canvas = canvasRef.current;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        renderTask = page.render({ canvasContext: ctx, viewport, canvas });
        return renderTask.promise;
      })
      .catch((err: unknown) => {
        if (!cancelled && (err as { name?: string })?.name !== "RenderingCancelledException") {
          setPdfError(err instanceof Error ? err.message : String(err));
        }
      });

    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [pdfDoc, activePage, zoom, rotation]);

  const pageMeta = useMemo(
    () => pages.find((p) => p.page_no === activePage) ?? pages[activePage - 1] ?? null,
    [pages, activePage],
  );

  const pageBlocks = useMemo(
    () =>
      blocks.filter((b) => {
        const pNo = b.provenance?.page_no;
        const bbox = b.provenance?.bbox;
        return pNo === activePage && Array.isArray(bbox) && bbox.length === 4;
      }),
    [blocks, activePage],
  );

  if (!pdfUrl) {
    return (
      <div className="flex h-full flex-col items-center justify-center bg-[#f7f7f8] p-8 text-center">
        <FileText className="h-10 w-10 text-[#777777]" />
        <p className="mt-3 text-sm font-medium text-[#171717]">{filename}</p>
        <p className="mt-1 max-w-sm text-xs text-[#777777]">
          This document was parsed directly via the CPU XML/text pipeline (no PDF preview generated).
          Use the Markdown, Canonical JSON, and Assets tabs on the right to inspect extracted content.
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
        {pdfLoading && !pdfDoc ? (
          <div className="flex h-full items-center justify-center text-xs text-[#777777]">
            Loading PDF preview...
          </div>
        ) : pdfError ? (
          <div className="flex h-full flex-col items-center justify-center gap-2 text-xs text-[#d93645]">
            <p>Failed to render PDF: {pdfError}</p>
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
          <div className="mx-auto flex w-fit justify-center">
            <div className="relative inline-block rounded-lg border border-[#e7e7e7] bg-white shadow-sm">
              <canvas ref={canvasRef} className="block rounded-lg" />

              {showBbox && pageMeta && pageMeta.width > 0 && pageMeta.height > 0 && rotation % 360 === 0 && (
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
        )}
      </div>

      {/* Floating bottom toolbar */}
      <div className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center">
        <div className="pointer-events-auto flex items-center gap-1 rounded-full border border-[#e7e7e7] bg-white/95 px-3 py-1.5 text-xs text-[#171717] shadow-md backdrop-blur-xs">
          <button
            type="button"
            disabled={activePage <= 1}
            onClick={() => onPageChange(Math.max(1, activePage - 1))}
            className="rounded-full p-1 hover:bg-[#f7f7f8] disabled:opacity-40"
            title="Previous page"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <span className="px-1.5 font-medium tabular-nums">
            {activePage} / {totalPages}
          </span>
          <button
            type="button"
            disabled={activePage >= totalPages}
            onClick={() => onPageChange(Math.min(totalPages, activePage + 1))}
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
            onClick={() => void handleFitWidth()}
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
