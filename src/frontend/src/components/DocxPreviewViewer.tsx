import { renderAsync } from "docx-preview";
import { ExternalLink, FileText, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useRef, useState } from "react";

interface DocxPreviewViewerProps {
  filename: string;
  sourceUrl: string | null;
}

export function DocxPreviewViewer({ filename, sourceUrl }: DocxPreviewViewerProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(85);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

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

  return (
    <div className="flex h-full flex-col bg-[#f7f7f8]">
      <div className="flex items-center justify-between border-b border-[#e7e7e7] bg-white px-3 py-2 text-xs">
        <div className="flex min-w-0 items-center gap-2">
          <FileText className="h-3.5 w-3.5 shrink-0 text-[#2563eb]" />
          <span className="truncate font-medium text-[#171717]">{filename}</span>
          <span className="rounded bg-[#eff6ff] px-1.5 py-0.5 text-[10px] font-medium text-[#2563eb]">
            DOCX Preview
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(50, z - 10))}
            className="rounded border border-[#e7e7e7] p-1 text-[#555555] hover:bg-[#f7f7f8]"
            title="Zoom out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="w-10 text-center text-[11px] font-medium text-[#555555]">{zoom}%</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(150, z + 10))}
            className="rounded border border-[#e7e7e7] p-1 text-[#555555] hover:bg-[#f7f7f8]"
            title="Zoom in"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          {sourceUrl && (
            <a
              href={sourceUrl}
              target="_blank"
              rel="noreferrer"
              className="ml-1 inline-flex items-center gap-1 rounded border border-[#e7e7e7] px-2 py-1 text-[11px] font-medium text-[#171717] hover:bg-[#f7f7f8]"
            >
              Open <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>
      </div>

      <div className="relative flex-1 overflow-auto p-4">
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
          style={{
            transform: `scale(${zoom / 100})`,
            transformOrigin: "top center",
          }}
          className={loading || error ? "hidden" : "mx-auto w-fit"}
        >
          <div ref={hostRef} />
        </div>
      </div>
    </div>
  );
}
