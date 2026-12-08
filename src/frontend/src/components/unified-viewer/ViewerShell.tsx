import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  EyeOff,
  Maximize2,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { ReactNode, RefObject } from "react";
import { FileFormatIcon } from "../FileFormatIcon";

export interface ViewerToolbarConfig {
  page?: {
    current: number;
    total: number;
    onPrev: () => void;
    onNext: () => void;
  };
  zoom?: {
    value: number;
    min?: number;
    max?: number;
    onZoomIn: () => void;
    onZoomOut: () => void;
    onFitWidth?: () => void;
  };
  rotate?: {
    onRotate: () => void;
  };
  bbox?: {
    visible: boolean;
    onToggle: () => void;
  };
}

interface ViewerShellProps {
  filename: string;
  badge: string;
  openUrl: string | null;
  headerSubBar?: ReactNode;
  headerRightExtra?: ReactNode;
  scrollRef?: RefObject<HTMLDivElement | null>;
  toolbar?: ViewerToolbarConfig;
  children: ReactNode;
}

/** Unified frame providing consistent top header controls and scrollable canvas across all document viewers. */
export function ViewerShell({
  filename,
  badge,
  openUrl,
  headerSubBar,
  headerRightExtra,
  scrollRef,
  toolbar,
  children,
}: ViewerShellProps) {
  const hasToolbar = Boolean(
    toolbar && (toolbar.page || toolbar.zoom || toolbar.rotate || toolbar.bbox),
  );

  return (
    <div className="flex h-full flex-col bg-[#f7f7f8]">
      {/* Consistent Top Header + Integrated Controls */}
      <div className="flex flex-col border-b border-[#e7e7e7] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 px-3 py-2 text-xs">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <FileFormatIcon filename={filename} className="h-3.5 w-3.5" />
            <span className="truncate font-medium text-[#171717]">{filename}</span>
            <span className="shrink-0 rounded bg-[#f3f4f6] px-1.5 py-0.5 text-[10px] font-medium text-[#555555]">
              {badge}
            </span>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
            {hasToolbar && toolbar && (
              <div className="flex items-center gap-0.5 rounded-md border border-[#e7e7e7] bg-[#f7f7f8] px-1 py-0.5 text-[11px] text-[#171717]">
                {toolbar.page && (
                  <>
                    <button
                      type="button"
                      disabled={toolbar.page.current <= 1}
                      onClick={toolbar.page.onPrev}
                      className="rounded p-1 hover:bg-white disabled:opacity-40"
                      title="Previous page"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </button>
                    <span className="px-1 font-medium tabular-nums">
                      {toolbar.page.current}/{toolbar.page.total}
                    </span>
                    <button
                      type="button"
                      disabled={toolbar.page.current >= toolbar.page.total}
                      onClick={toolbar.page.onNext}
                      className="rounded p-1 hover:bg-white disabled:opacity-40"
                      title="Next page"
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </>
                )}

                {toolbar.page && (toolbar.zoom || toolbar.rotate || toolbar.bbox) && (
                  <span className="mx-0.5 h-3.5 w-px bg-[#dcdcdc]" />
                )}

                {toolbar.zoom && (
                  <>
                    <button
                      type="button"
                      disabled={
                        toolbar.zoom.min !== undefined && toolbar.zoom.value <= toolbar.zoom.min
                      }
                      onClick={toolbar.zoom.onZoomOut}
                      className="rounded p-1 hover:bg-white disabled:opacity-40"
                      title="Zoom out"
                    >
                      <ZoomOut className="h-3.5 w-3.5" />
                    </button>
                    <span className="w-9 text-center font-medium tabular-nums">
                      {toolbar.zoom.value}%
                    </span>
                    <button
                      type="button"
                      disabled={
                        toolbar.zoom.max !== undefined && toolbar.zoom.value >= toolbar.zoom.max
                      }
                      onClick={toolbar.zoom.onZoomIn}
                      className="rounded p-1 hover:bg-white disabled:opacity-40"
                      title="Zoom in"
                    >
                      <ZoomIn className="h-3.5 w-3.5" />
                    </button>
                    {toolbar.zoom.onFitWidth && (
                      <button
                        type="button"
                        onClick={toolbar.zoom.onFitWidth}
                        className="rounded p-1 hover:bg-white"
                        title="Fit to width"
                      >
                        <Maximize2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </>
                )}

                {toolbar.zoom && (toolbar.rotate || toolbar.bbox) && (
                  <span className="mx-0.5 h-3.5 w-px bg-[#dcdcdc]" />
                )}

                {toolbar.rotate && (
                  <button
                    type="button"
                    onClick={toolbar.rotate.onRotate}
                    className="rounded p-1 hover:bg-white"
                    title="Rotate 90°"
                  >
                    <RotateCw className="h-3.5 w-3.5" />
                  </button>
                )}

                {toolbar.bbox && (
                  <button
                    type="button"
                    onClick={toolbar.bbox.onToggle}
                    className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium transition-colors ${
                      toolbar.bbox.visible
                        ? "bg-[#f3ecfc] text-[#7b35d8]"
                        : "text-[#666666] hover:bg-white"
                    }`}
                    title="Toggle bounding boxes"
                  >
                    {toolbar.bbox.visible ? (
                      <Eye className="h-3 w-3" />
                    ) : (
                      <EyeOff className="h-3 w-3" />
                    )}
                    <span>BBox</span>
                  </button>
                )}
              </div>
            )}

            {headerRightExtra}

            {openUrl && (
              <a
                href={openUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] font-medium text-[#171717] hover:bg-[#f7f7f8]"
                title="Open original file in new tab"
              >
                <span>Open</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        </div>

        {headerSubBar && (
          <div className="border-t border-[#f0f0f0] px-3 py-1.5">{headerSubBar}</div>
        )}
      </div>

      {/* Full-height Scrollable Canvas */}
      <div ref={scrollRef} className="flex-1 overflow-auto p-6">
        {children}
      </div>
    </div>
  );
}
