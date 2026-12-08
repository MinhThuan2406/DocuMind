import {
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  FileCode2,
  FileText,
  GitBranch,
  Image as ImageIcon,
  Search,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Group, Panel, Separator } from "react-resizable-panels";
import { api } from "../api/client";
import type { DocumentRecord, UnifiedBlock, UnifiedDocumentJSON } from "../types/ir";
import { DocxPreviewViewer } from "./DocxPreviewViewer";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { PdfBboxViewer } from "./PdfBboxViewer";
import { StatusPill } from "./StatusPill";
import { UnifiedDocumentViewer } from "./unified-viewer/UnifiedDocumentViewer";
import { XlsxSheetViewer } from "./XlsxSheetViewer";

interface ParsingReviewViewProps {
  documents: DocumentRecord[];
  selectedDocId: string | null;
  onSelectDoc: (docId: string) => void;
}

type InspectorTab = "markdown" | "json" | "diagrams" | "assets";
type MarkdownMode = "preview" | "index";
type MarkdownView = "blocks" | "full" | "raw";

function getExt(filename?: string | null): string {
  const name = filename ?? "";
  const idx = name.lastIndexOf(".");
  return idx >= 0 ? name.slice(idx + 1).toLowerCase() : "file";
}

function downloadText(filename: string, text: string, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function ParsingReviewView({
  documents,
  selectedDocId,
  onSelectDoc,
}: ParsingReviewViewProps) {
  const [search, setSearch] = useState("");
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [payload, setPayload] = useState<UnifiedDocumentJSON | null>(null);
  const payloadCacheRef = useRef<Record<string, UnifiedDocumentJSON>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<InspectorTab>("markdown");
  const [mdMode, setMdMode] = useState<MarkdownMode>("preview");
  const [mdView, setMdView] = useState<MarkdownView>("blocks");
  const [fullMdCache, setFullMdCache] = useState<{
    docId: string;
    preview?: string;
    index?: string;
  } | null>(null);
  const [fullMdLoading, setFullMdLoading] = useState(false);
  const [copiedMd, setCopiedMd] = useState(false);
  const [showExcluded, setShowExcluded] = useState(false);
  const [activePage, setActivePage] = useState(1);
  const [activeSheet, setActiveSheet] = useState<string | null>(null);
  const [highlightedBlockId, setHighlightedBlockId] = useState<string | null>(null);
  const [jsonSearch, setJsonSearch] = useState("");
  const [useUnifiedViewer, setUseUnifiedViewer] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("documind:experimental:unified-viewer") !== "false";
    } catch {
      return true;
    }
  });

  const toggleUnifiedViewer = () => {
    setUseUnifiedViewer((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("documind:experimental:unified-viewer", String(next));
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  };

  const filteredDocs = useMemo(() => {
    return documents.filter((d) => {
      const name = d.filename || d.doc_id || "";
      const ext = getExt(name);
      if (typeFilter !== "all" && ext !== typeFilter) return false;
      if (search && !name.toLowerCase().includes(search.toLowerCase())) {
        return false;
      }
      return true;
    });
  }, [documents, search, typeFilter]);

  const effectiveDocId = selectedDocId ?? filteredDocs[0]?.doc_id ?? null;
  const currentDocIndex = filteredDocs.findIndex((d) => d.doc_id === effectiveDocId);
  const currentDoc = currentDocIndex >= 0 ? filteredDocs[currentDocIndex] : null;
  const currentDocStatus = currentDoc?.status;

  useEffect(() => {
    if (!effectiveDocId || currentDocStatus !== "done") {
      setPayload(null);
      setError(
        currentDocStatus === "processing"
          ? "Document is still processing..."
          : currentDocStatus === "error"
            ? currentDoc?.error || "Parsing failed"
            : null,
      );
      return;
    }

    let cancelled = false;
    setError(null);
    setActivePage(1);
    setActiveSheet(null);
    setHighlightedBlockId(null);

    const cached = payloadCacheRef.current[effectiveDocId];
    if (cached) {
      setPayload(cached);
      setLoading(false);
      return;
    }

    setLoading(true);

    api
      .getDocumentJson(effectiveDocId)
      .then((res) => {
        payloadCacheRef.current[effectiveDocId] = res;
        if (!cancelled) setPayload(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [effectiveDocId, currentDocStatus, currentDoc?.error]);

  // Load full .md file when Full .md or Raw .md view is selected
  useEffect(() => {
    if (
      activeTab !== "markdown" ||
      mdView === "blocks" ||
      !effectiveDocId ||
      currentDocStatus !== "done"
    ) {
      return;
    }
    if (fullMdCache?.docId === effectiveDocId && fullMdCache[mdMode] !== undefined) {
      return;
    }

    let cancelled = false;
    setFullMdLoading(true);
    const fetcher =
      mdMode === "preview"
        ? api.getDocumentPreview(effectiveDocId)
        : api.getDocumentIndex(effectiveDocId);

    fetcher
      .then((res) => {
        if (cancelled) return;
        setFullMdCache((prev) => ({
          docId: effectiveDocId,
          ...(prev?.docId === effectiveDocId ? prev : {}),
          [mdMode]: res.content,
        }));
      })
      .catch(() => {
        // Fallback handled in derived fullMdContent
      })
      .finally(() => {
        if (!cancelled) setFullMdLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeTab, mdView, mdMode, effectiveDocId, currentDocStatus, fullMdCache]);

  const handleClickBlock = (block: UnifiedBlock) => {
    const targetSheet = block.heading_path?.[0];
    if (targetSheet) setActiveSheet(targetSheet);
    const targetPage = block.provenance?.page_no ?? 1;
    setActivePage(targetPage);
    setHighlightedBlockId(block.id);
  };

  const handleSelectCanvasBlock = (block: UnifiedBlock) => {
    setHighlightedBlockId(block.id);
    setActiveTab("markdown");
    setTimeout(() => {
      const el = document.getElementById(`md-block-${block.id}`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 50);
  };

  const excludedCount = useMemo(() => {
    if (!payload?.blocks) return 0;
    return payload.blocks.filter((b) => b.include_in_markdown === false).length;
  }, [payload]);

  const visibleBlocks = useMemo(() => {
    if (!payload?.blocks) return [];
    return payload.blocks.filter((b) => {
      if (b.include_in_markdown === false) {
        return showExcluded && Boolean((b.text ?? "").trim());
      }
      const content = b.markdown?.[mdMode] ?? b.text ?? "";
      return content.trim().length > 0;
    });
  }, [payload, mdMode, showExcluded]);

  const fullMdContent = useMemo(() => {
    if (effectiveDocId && fullMdCache?.docId === effectiveDocId && fullMdCache[mdMode] !== undefined) {
      return fullMdCache[mdMode]!;
    }
    return visibleBlocks
      .map((b) => b.markdown?.[mdMode] ?? b.text ?? "")
      .filter(Boolean)
      .join("\n\n");
  }, [effectiveDocId, fullMdCache, mdMode, visibleBlocks]);

  const handleCopyMarkdown = () => {
    void navigator.clipboard.writeText(fullMdContent);
    setCopiedMd(true);
    window.setTimeout(() => setCopiedMd(false), 1500);
  };

  const filteredJsonText = useMemo(() => {
    if (!payload) return "";
    const raw = JSON.stringify(payload, null, 2);
    if (!jsonSearch.trim()) return raw;
    const q = jsonSearch.toLowerCase();
    return raw
      .split("\n")
      .filter((line) => line.toLowerCase().includes(q))
      .slice(0, 400)
      .join("\n");
  }, [payload, jsonSearch]);

  const imageAssets = useMemo(() => {
    if (!currentDoc) return [];
    return (currentDoc.output_files ?? [])
      .filter((f) => /\.(png|jpe?g|webp|svg)$/i.test(f) && !/(^|\/)_pages\//i.test(f))
      .map((f) => ({
        name: f,
        url: `/files/${encodeURIComponent(currentDoc.doc_id)}/${f
          .split("/")
          .map(encodeURIComponent)
          .join("/")}`,
      }));
  }, [currentDoc]);

  const diagramBlocks = useMemo(() => {
    if (!payload?.blocks) return [];
    return payload.blocks.filter((b) => {
      const md = b.markdown?.preview ?? "";
      return md.includes("```mermaid") || md.includes("```mxgraph");
    });
  }, [payload]);

  const handleDownloadMarkdown = async () => {
    if (!currentDoc) return;
    try {
      const res =
        mdMode === "preview"
          ? await api.getDocumentPreview(currentDoc.doc_id)
          : await api.getDocumentIndex(currentDoc.doc_id);
      downloadText(
        `${currentDoc.doc_id}.${mdMode}.md`,
        res.content,
        "text/markdown;charset=utf-8",
      );
    } catch {
      const fallback = visibleBlocks
        .map((b) => b.markdown?.[mdMode] ?? "")
        .filter(Boolean)
        .join("\n\n");
      downloadText(
        `${currentDoc.doc_id}.${mdMode}.md`,
        fallback,
        "text/markdown;charset=utf-8",
      );
    }
  };

  return (
    <div className="h-full w-full overflow-hidden">
      <Group orientation="horizontal">
        {/* Left column: Document Queue */}
        <Panel defaultSize="18%" minSize="15%" maxSize="28%">
          <div className="flex h-full flex-col border-r border-[#e7e7e7] bg-white">
            <div className="space-y-2 border-b border-[#e7e7e7] p-3">
              <div className="relative">
                <Search className="absolute top-2 left-2.5 h-3.5 w-3.5 text-[#777777]" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search files..."
                  className="w-full rounded-md border border-[#e7e7e7] bg-[#f7f7f8] py-1.5 pr-2.5 pl-8 text-xs text-[#171717] focus:border-[#7b35d8] focus:bg-white focus:outline-none"
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <select
                  value={typeFilter}
                  onChange={(e) => setTypeFilter(e.target.value)}
                  className="rounded-md border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] font-medium text-[#171717]"
                >
                  <option value="all">All ({documents.length})</option>
                  <option value="pdf">PDF</option>
                  <option value="docx">DOCX</option>
                  <option value="xlsx">XLSX</option>
                  <option value="pptx">PPTX</option>
                </select>
                <span className="text-[11px] text-[#777777]">
                  {currentDocIndex >= 0
                    ? `${currentDocIndex + 1}/${filteredDocs.length}`
                    : `0/${filteredDocs.length}`}
                </span>
              </div>
            </div>

            <div className="flex-1 space-y-2 overflow-y-auto p-2.5">
              {filteredDocs.map((doc) => {
                const selected = doc.doc_id === effectiveDocId;
                return (
                  <button
                    key={doc.doc_id}
                    type="button"
                    onClick={() => onSelectDoc(doc.doc_id)}
                    className={`w-full rounded-lg border p-2.5 text-left transition-all ${
                      selected
                        ? "border-[#171717] bg-[#f7f7f8] ring-1 ring-[#171717]"
                        : "border-[#e7e7e7] bg-white hover:border-[#cccccc]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <StatusPill
                        status={doc.status === "processing" ? doc.stage : doc.status}
                        compact
                      />
                      <span className="rounded bg-[#f7f7f8] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-[#777777]">
                        {getExt(doc.filename)}
                      </span>
                    </div>
                    <p className="mt-1.5 truncate text-xs font-medium text-[#171717]">
                      {doc.filename}
                    </p>
                    {doc.metrics?.total_latency_ms !== undefined && (
                      <p className="mt-0.5 text-[11px] text-[#777777]">
                        {(doc.metrics.total_latency_ms / 1000).toFixed(1)}s
                        {doc.metrics.tokens?.total
                          ? ` · ${doc.metrics.tokens.total.toLocaleString()} tok`
                          : ""}
                      </p>
                    )}
                  </button>
                );
              })}
              {filteredDocs.length === 0 && (
                <p className="p-4 text-center text-xs text-[#777777]">
                  No documents in queue.
                </p>
              )}
            </div>
          </div>
        </Panel>

        <Separator className="w-1 bg-[#e7e7e7] transition-colors hover:bg-[#7b35d8]" />

        {/* Center column: PDF + Bounding Box Viewer */}
        <Panel defaultSize="46%" minSize="30%">
          {error ? (
            <div className="flex h-full items-center justify-center bg-[#f7f7f8] p-6 text-xs text-[#d93645]">
              {error}
            </div>
          ) : currentDoc && (useUnifiedViewer || (payload && !loading)) ? (
            useUnifiedViewer ? (
              <UnifiedDocumentViewer
                docId={currentDoc.doc_id}
                filename={currentDoc.filename}
                pdfUrl={currentDoc.pdf_url}
                sourceUrl={currentDoc.source_url}
                pages={payload?.pages ?? []}
                numPages={payload?.document?.num_pages}
                blocks={visibleBlocks}
                activePage={activePage}
                onPageChange={setActivePage}
                activeSheet={activeSheet}
                onSheetChange={setActiveSheet}
                highlightedBlockId={highlightedBlockId}
                onSelectBlock={handleSelectCanvasBlock}
                isLoading={loading || !payload}
                headerRightExtra={
                  <button
                    type="button"
                    onClick={toggleUnifiedViewer}
                    className="rounded border border-[#7b35d8]/30 bg-[#f3ecfc] px-2 py-1 text-[10px] font-medium text-[#7b35d8] hover:bg-[#eadcfc]"
                    title="Experimental Unified Viewer (click to switch back to Classic)"
                  >
                    Unified (Beta)
                  </button>
                }
              />
            ) : (
              <div className="relative h-full w-full">
                <button
                  type="button"
                  onClick={toggleUnifiedViewer}
                  className="absolute top-2 right-2 z-30 rounded border border-[#e7e7e7] bg-white/90 px-2 py-1 text-[10px] font-medium text-[#555555] shadow-xs backdrop-blur-xs hover:bg-[#f7f7f8] hover:text-[#171717]"
                  title="Switch to Experimental Unified Viewer"
                >
                  Classic · Try Unified
                </button>
                {!currentDoc.pdf_url && getExt(currentDoc.filename) === "xlsx" ? (
                  <XlsxSheetViewer
                    docId={currentDoc.doc_id}
                    filename={currentDoc.filename}
                    sourceUrl={currentDoc.source_url}
                    blocks={visibleBlocks}
                    activeSheet={activeSheet}
                    onSheetChange={setActiveSheet}
                    activePage={activePage}
                    onPageChange={setActivePage}
                    highlightedBlockId={highlightedBlockId}
                    onSelectBlock={handleSelectCanvasBlock}
                  />
                ) : !currentDoc.pdf_url && getExt(currentDoc.filename) === "docx" ? (
                  <DocxPreviewViewer
                    filename={currentDoc.filename}
                    sourceUrl={currentDoc.source_url}
                  />
                ) : (
                  <PdfBboxViewer
                    docId={currentDoc.doc_id}
                    pdfUrl={currentDoc.pdf_url}
                    sourceUrl={currentDoc.source_url}
                    filename={currentDoc.filename}
                    pages={payload?.pages ?? []}
                    numPages={payload?.document?.num_pages}
                    blocks={visibleBlocks}
                    activePage={activePage}
                    onPageChange={setActivePage}
                    highlightedBlockId={highlightedBlockId}
                    onSelectBlock={handleSelectCanvasBlock}
                  />
                )}
              </div>
            )
          ) : loading ? (
            <div className="flex h-full items-center justify-center bg-[#f7f7f8] text-xs text-[#777777]">
              Loading document & unified JSON...
            </div>
          ) : (
            <div className="flex h-full items-center justify-center bg-[#f7f7f8] text-xs text-[#777777]">
              Select a completed document to preview.
            </div>
          )}
        </Panel>

        <Separator className="w-1 bg-[#e7e7e7] transition-colors hover:bg-[#7b35d8]" />

        {/* Right column: Extraction Inspector */}
        <Panel defaultSize="36%" minSize="24%">
          <div className="flex h-full flex-col border-l border-[#e7e7e7] bg-white">
            {/* Inspector Header */}
            <div className="border-b border-[#e7e7e7] px-4 py-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="truncate text-sm font-semibold text-[#171717]">
                    {currentDoc?.filename ?? "No document"}
                  </span>
                  {currentDoc && (
                    <StatusPill
                      status={currentDoc.status === "processing" ? currentDoc.stage : currentDoc.status}
                      compact
                    />
                  )}
                </div>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    aria-label="Previous document"
                    disabled={currentDocIndex <= 0}
                    onClick={() =>
                      currentDocIndex > 0 &&
                      onSelectDoc(filteredDocs[currentDocIndex - 1].doc_id)
                    }
                    className="rounded border border-[#e7e7e7] p-1 text-[#171717] hover:bg-[#f7f7f8] disabled:opacity-40"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Next document"
                    disabled={
                      currentDocIndex < 0 || currentDocIndex >= filteredDocs.length - 1
                    }
                    onClick={() =>
                      currentDocIndex < filteredDocs.length - 1 &&
                      onSelectDoc(filteredDocs[currentDocIndex + 1].doc_id)
                    }
                    className="rounded border border-[#e7e7e7] p-1 text-[#171717] hover:bg-[#f7f7f8] disabled:opacity-40"
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {/* Pill Tabs */}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      { id: "markdown", label: "Markdown", icon: FileText },
                      { id: "json", label: "JSON", icon: FileCode2 },
                      { id: "diagrams", label: "Diagrams", icon: GitBranch },
                      { id: "assets", label: "Assets", icon: ImageIcon },
                    ] as const
                  ).map(({ id, label, icon: Icon }) => {
                    const active = activeTab === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setActiveTab(id)}
                        className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                          active
                            ? "bg-[#171717] text-white"
                            : "text-[#777777] hover:bg-[#f7f7f8] hover:text-[#171717]"
                        }`}
                      >
                        <Icon className="h-3 w-3" />
                        <span>{label}</span>
                      </button>
                    );
                  })}
                </div>

                {activeTab === "markdown" && payload && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <div className="inline-flex rounded-md border border-[#e7e7e7] bg-[#f7f7f8] p-0.5 text-[11px]">
                      {(
                        [
                          { id: "blocks", label: "Blocks" },
                          { id: "full", label: "View" },
                          { id: "raw", label: "Markdown" },
                        ] as const
                      ).map(({ id, label }) => (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setMdView(id)}
                          className={`rounded px-2 py-0.5 font-medium ${
                            mdView === id
                              ? "bg-white text-[#171717] shadow-2xs"
                              : "text-[#777777] hover:text-[#171717]"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>

                    <div className="inline-flex rounded-md border border-[#e7e7e7] bg-[#f7f7f8] p-0.5 text-[11px]">
                      {(["preview", "index"] as const).map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => setMdMode(m)}
                          className={`rounded px-2 py-0.5 font-medium capitalize ${
                            mdMode === m
                              ? "bg-white text-[#171717] shadow-2xs"
                              : "text-[#777777] hover:text-[#171717]"
                          }`}
                        >
                          {m}
                        </button>
                      ))}
                    </div>

                    {mdView !== "blocks" && (
                      <button
                        type="button"
                        onClick={handleCopyMarkdown}
                        className="inline-flex items-center gap-1 rounded-md border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] text-[#171717] hover:bg-[#f7f7f8]"
                        title="Copy full Markdown"
                      >
                        <Copy className="h-3 w-3" />
                        <span>{copiedMd ? "Copied" : "Copy"}</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => void handleDownloadMarkdown()}
                      className="inline-flex items-center gap-1 rounded-md border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] text-[#171717] hover:bg-[#f7f7f8]"
                      title={`Download ${mdMode}.md`}
                    >
                      <Download className="h-3 w-3" />
                      <span>.md</span>
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Inspector Body */}
            <div className="flex-1 overflow-y-auto p-4">
              {!payload ? (
                <p className="text-xs text-[#777777]">
                  Waiting for parsed document payload...
                </p>
              ) : activeTab === "markdown" ? (
                mdView === "full" ? (
                  fullMdLoading ? (
                    <p className="text-xs text-[#777777]">Loading full {mdMode}.md...</p>
                  ) : (
                    <div className="rounded-lg border border-[#e7e7e7] bg-white p-4 text-xs">
                      <MarkdownRenderer content={fullMdContent} />
                    </div>
                  )
                ) : mdView === "raw" ? (
                  fullMdLoading ? (
                    <p className="text-xs text-[#777777]">Loading raw {mdMode}.md...</p>
                  ) : (
                    <pre className="max-h-[75vh] overflow-auto whitespace-pre-wrap break-words rounded-lg border border-[#e7e7e7] bg-[#f7f7f8] p-3 font-mono text-[11px] leading-relaxed text-[#171717]">
                      {fullMdContent}
                    </pre>
                  )
                ) : (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#777777]">
                      <span>
                        Click any block to jump to its source region ({visibleBlocks.length} blocks).
                      </span>
                      {excludedCount > 0 && (
                        <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[#777777] hover:text-[#171717]">
                          <input
                            type="checkbox"
                            checked={showExcluded}
                            onChange={(e) => setShowExcluded(e.target.checked)}
                            className="h-3 w-3 rounded accent-[#7b35d8]"
                          />
                          <span>Show header/footer ({excludedCount})</span>
                        </label>
                      )}
                    </div>
                    {visibleBlocks.map((block) => {
                      const isSelected = block.id === highlightedBlockId;
                      const isExcluded = block.include_in_markdown === false;
                      const mdText = isExcluded
                        ? (block.text ?? "")
                        : (block.markdown?.[mdMode] ?? block.text ?? "");
                      const pageNo = block.provenance?.page_no;
                      return (
                        <div
                          key={block.id}
                          id={`md-block-${block.id}`}
                          onClick={() => handleClickBlock(block)}
                          className={`cursor-pointer rounded-lg border p-2.5 text-xs transition-all ${
                            isSelected
                              ? "border-[#7b35d8] bg-[#f3ecfc]/50 ring-1 ring-[#7b35d8]"
                              : isExcluded
                                ? "border-dashed border-[#dcdcdc] bg-[#f7f7f8]/70 opacity-75 hover:opacity-100"
                                : "border-[#e7e7e7] bg-white hover:border-[#cccccc] hover:bg-[#f7f7f8]/60"
                          }`}
                        >
                          <div className="mb-1 flex items-center justify-between text-[10px] text-[#777777]">
                            <span className="inline-flex items-center gap-1.5 font-semibold uppercase tracking-wide">
                              <span>
                                {block.type}
                                {pageNo ? ` · p.${pageNo}` : ""}
                              </span>
                              {isExcluded && (
                                <span className="rounded bg-[#e7e7e7] px-1 py-0.2 text-[9px] font-medium normal-case text-[#555555]">
                                  excluded from MD
                                </span>
                              )}
                            </span>
                            <span className="font-mono text-[10px]">{block.id}</span>
                          </div>
                          <MarkdownRenderer content={mdText} />
                        </div>
                      );
                    })}
                  </div>
                )
              ) : activeTab === "json" ? (
                <div className="space-y-2.5">
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={jsonSearch}
                      onChange={(e) => setJsonSearch(e.target.value)}
                      placeholder="Filter JSON lines..."
                      className="flex-1 rounded-md border border-[#e7e7e7] bg-[#f7f7f8] px-2.5 py-1 text-xs focus:border-[#7b35d8] focus:bg-white focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        void navigator.clipboard.writeText(
                          JSON.stringify(payload, null, 2),
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-md border border-[#e7e7e7] px-2.5 py-1 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8]"
                    >
                      <Copy className="h-3 w-3" />
                      <span>Copy</span>
                    </button>
                    {currentDoc && (
                      <button
                        type="button"
                        onClick={() =>
                          downloadText(
                            `${currentDoc.doc_id}.json`,
                            JSON.stringify(payload, null, 2),
                            "application/json;charset=utf-8",
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-[#e7e7e7] px-2.5 py-1 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8]"
                      >
                        <Download className="h-3 w-3" />
                        <span>.json</span>
                      </button>
                    )}
                  </div>
                  <pre className="max-h-[70vh] overflow-auto rounded-lg border border-[#e7e7e7] bg-[#f7f7f8] p-3 font-mono text-[11px] leading-relaxed text-[#171717]">
                    {filteredJsonText}
                  </pre>
                </div>
              ) : activeTab === "diagrams" ? (
                <div className="space-y-2.5">
                  {diagramBlocks.length === 0 ? (
                    <p className="text-xs text-[#777777]">
                      No diagrams recovered for this document.
                    </p>
                  ) : (
                    <>
                      <h3 className="text-xs font-semibold text-[#171717]">
                        Recovered Diagrams ({diagramBlocks.length})
                      </h3>
                      {diagramBlocks.map((blk) => (
                        <div
                          key={blk.id}
                          onClick={() => handleClickBlock(blk)}
                          className="cursor-pointer rounded-lg border border-[#e7e7e7] p-3 hover:border-[#7b35d8]"
                        >
                          <div className="mb-1.5 flex items-center justify-between text-[11px] text-[#777777]">
                            <span className="font-semibold uppercase text-[#171717]">
                              {blk.type} ({blk.id})
                            </span>
                            {blk.provenance?.page_no && (
                              <span>Page {blk.provenance.page_no}</span>
                            )}
                          </div>
                          <MarkdownRenderer content={blk.markdown?.preview ?? ""} />
                        </div>
                      ))}
                    </>
                  )}
                </div>
              ) : (
                <div className="space-y-2.5">
                  {imageAssets.length === 0 ? (
                    <p className="text-xs text-[#777777]">
                      No image assets extracted for this document.
                    </p>
                  ) : (
                    <>
                      <h3 className="text-xs font-semibold text-[#171717]">
                        Extracted Image Assets ({imageAssets.length})
                      </h3>
                      <div className="grid grid-cols-1 gap-3">
                        {imageAssets.map((img) => (
                          <div
                            key={img.name}
                            className="overflow-hidden rounded-lg border border-[#e7e7e7] bg-[#f7f7f8]"
                          >
                            <div className="border-b border-[#e7e7e7] bg-white px-3 py-1.5 text-[11px] font-medium text-[#171717]">
                              {img.name}
                            </div>
                            <div className="flex justify-center p-2">
                              <img
                                src={img.url}
                                alt={img.name}
                                className="max-h-64 rounded object-contain"
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
        </Panel>
      </Group>
    </div>
  );
}
