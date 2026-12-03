import { Check, Download, FileWarning, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Group, Panel, Separator } from "react-resizable-panels";
import { api } from "../api/client";
import type {
  ConflictStatus,
  DocumentIRPayload,
  DocumentJobItem,
  Finding,
} from "../types/ir";
import { DocumentCanvas } from "./DocumentCanvas";
import { StatusPill } from "./StatusPill";

interface ConflictDashboardViewProps {
  jobId: string;
  documents: DocumentJobItem[];
  onFindingsCountChange?: (count: number) => void;
}

export function ConflictDashboardView({
  jobId,
  documents,
  onFindingsCountChange,
}: ConflictDashboardViewProps) {
  const [findings, setFindings] = useState<Finding[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [typeFilter, setTypeFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [fileFilter, setFileFilter] = useState("");
  const [minConf, setMinConf] = useState(0);
  const [payloadCache, setPayloadCache] = useState<Record<string, DocumentIRPayload>>({});
  const [sourcePages, setSourcePages] = useState<Record<string, number>>({});
  const [saving, setSaving] = useState(false);

  const loadConflicts = () => {
    api
      .listConflicts(jobId, {
        type: typeFilter || undefined,
        status: statusFilter || undefined,
        file: fileFilter || undefined,
        min_confidence: minConf,
      })
      .then((res) => {
        setFindings(res.findings);
        onFindingsCountChange?.(res.total);
        if (res.findings.length > 0 && !res.findings.some((f) => f.finding_id === selectedId)) {
          setSelectedId(res.findings[0].finding_id);
        }
      })
      .catch(() => { });
  };

  useEffect(() => {
    loadConflicts();
  }, [jobId, typeFilter, statusFilter, fileFilter, minConf]);

  const selectedFinding = useMemo(
    () => findings.find((f) => f.finding_id === selectedId) ?? findings[0] ?? null,
    [findings, selectedId],
  );

  // Fetch IR payloads for all evidence files in the selected finding
  useEffect(() => {
    if (!selectedFinding) return;
    selectedFinding.evidence.forEach((ev) => {
      const doc = documents.find((d) => d.file_name === ev.file);
      if (!doc || doc.stage !== "completed") return;
      setSourcePages((prev) => ({
        ...prev,
        [doc.doc_id]: ev.page ?? ev.slide ?? 1,
      }));
      if (!payloadCache[doc.doc_id]) {
        api
          .getDocumentIR(doc.doc_id)
          .then((irPayload) => {
            setPayloadCache((prev) => ({ ...prev, [doc.doc_id]: irPayload }));
          })
          .catch(() => { });
      }
    });
  }, [selectedFinding, documents]);

  const handleAction = async (status: ConflictStatus, resolvedFile?: string) => {
    if (!selectedFinding) return;
    setSaving(true);
    try {
      const updated = await api.updateConflict(jobId, selectedFinding.finding_id, {
        status,
        resolved_source_file: resolvedFile,
      });
      setFindings((prev) =>
        prev.map((f) => (f.finding_id === updated.finding_id ? updated : f)),
      );
    } finally {
      setSaving(false);
    }
  };

  const uniqueTypes = Array.from(new Set(findings.map((f) => f.type)));

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Filter Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#e7e7e7] bg-white px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            className="rounded-md border border-[#e7e7e7] bg-white px-2.5 py-1 text-xs text-[#171717]"
          >
            <option value="">All Types</option>
            {uniqueTypes.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>

          <select
            value={fileFilter}
            onChange={(e) => setFileFilter(e.target.value)}
            className="rounded-md border border-[#e7e7e7] bg-white px-2.5 py-1 text-xs text-[#171717]"
          >
            <option value="">All Files</option>
            {documents.map((d) => (
              <option key={d.doc_id} value={d.file_name}>
                {d.file_name}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-md border border-[#e7e7e7] bg-white px-2.5 py-1 text-xs text-[#171717]"
          >
            <option value="">All Statuses</option>
            <option value="open">Open</option>
            <option value="confirmed">Confirmed</option>
            <option value="resolved">Resolved</option>
            <option value="dismissed">Dismissed</option>
          </select>

          <label className="flex items-center gap-1.5 text-xs text-[#777777]">
            <span>Min conf: {minConf.toFixed(2)}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={minConf}
              onChange={(e) => setMinConf(Number(e.target.value))}
              className="w-20 accent-[#7b35d8]"
            />
          </label>
        </div>

        <div className="flex items-center gap-1.5">
          {(["json", "markdown", "csv"] as const).map((fmt) => (
            <a
              key={fmt}
              href={api.getExportUrl(jobId, fmt)}
              download
              className="inline-flex items-center gap-1 rounded-md border border-[#e7e7e7] bg-white px-2.5 py-1 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8]"
            >
              <Download className="h-3 w-3" />
              <span className="uppercase">{fmt}</span>
            </a>
          ))}
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="flex-1 overflow-hidden">
        <Group orientation="horizontal">
          {/* Left: Conflict Queue */}
          <Panel defaultSize="20%" minSize="16%" maxSize="32%">
            <div className="h-full space-y-2 overflow-y-auto border-r border-[#e7e7e7] bg-white p-3">
              {findings.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-12 text-center text-xs text-[#777777]">
                  <FileWarning className="mb-2 h-6 w-6 text-[#cccccc]" />
                  <p>No conflicts match the current filters.</p>
                </div>
              ) : (
                findings.map((f) => {
                  const selected = selectedFinding?.finding_id === f.finding_id;
                  return (
                    <button
                      key={f.finding_id}
                      type="button"
                      onClick={() => setSelectedId(f.finding_id)}
                      className={`w-full rounded-lg border p-2.5 text-left transition-all ${selected
                          ? "border-[#171717] bg-[#f7f7f8] ring-1 ring-[#171717]"
                          : "border-[#e7e7e7] bg-white hover:border-[#cccccc]"
                        }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <StatusPill status={f.status} compact />
                        <StatusPill status={f.severity} compact />
                      </div>
                      <p className="mt-1.5 line-clamp-2 text-xs font-medium text-[#171717]">
                        {f.description}
                      </p>
                      <div className="mt-1 flex items-center justify-between text-[11px] text-[#777777]">
                        <span>{f.type}</span>
                        <span className="tabular-nums">
                          conf {f.confidence.toFixed(2)}
                        </span>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </Panel>

          <Separator className="w-1 bg-[#e7e7e7] transition-colors hover:bg-[#7b35d8]" />

          {/* Center: Multi-Source Side-by-Side Comparison */}
          <Panel defaultSize="52%" minSize="30%">
            {selectedFinding && selectedFinding.evidence.length > 0 ? (
              <Group orientation="horizontal">
                {selectedFinding.evidence.map((ev, idx) => {
                  const doc = documents.find((d) => d.file_name === ev.file);
                  const payload = doc ? payloadCache[doc.doc_id] : undefined;
                  const elemId = ev.locator?.startsWith("elem:")
                    ? ev.locator.slice(5)
                    : null;
                  return (
                    <Panel key={`${ev.file}-${idx}`} minSize="25%">
                      <div className="flex h-full flex-col border-r border-[#e7e7e7] last:border-r-0">
                        <div className="flex items-center justify-between border-b border-[#e7e7e7] bg-white px-3 py-2 text-xs">
                          <span className="truncate font-semibold text-[#171717]">
                            Source {idx + 1}: {ev.file}
                          </span>
                          <span className="rounded bg-[#f3ecfc] px-2 py-0.5 text-[11px] font-medium text-[#7b35d8]">
                            {ev.raw || ev.cell || `p.${ev.page ?? ev.slide ?? 1}`}
                          </span>
                        </div>
                        <div className="flex-1 overflow-hidden">
                          {payload && doc ? (
                            <DocumentCanvas
                              payload={payload}
                              activePage={sourcePages[doc.doc_id] ?? ev.page ?? ev.slide ?? 1}
                              onPageChange={(p) =>
                                setSourcePages((prev) => ({ ...prev, [doc.doc_id]: p }))
                              }
                              highlightedElementId={elemId}
                              highlightedSourceRef={{
                                file: ev.file,
                                page: ev.page,
                                slide: ev.slide,
                                sheet: ev.sheet,
                                cell: ev.cell,
                                bbox: ev.bbox,
                              }}
                            />
                          ) : (
                            <div className="flex h-full items-center justify-center bg-[#f7f7f8] p-4 text-xs text-[#777777]">
                              Loading source preview...
                            </div>
                          )}
                        </div>
                      </div>
                    </Panel>
                  );
                })}
              </Group>
            ) : (
              <div className="flex h-full items-center justify-center bg-[#f7f7f8] text-xs text-[#777777]">
                Select a conflict to inspect sources side-by-side.
              </div>
            )}
          </Panel>

          <Separator className="w-1 bg-[#e7e7e7] transition-colors hover:bg-[#7b35d8]" />

          {/* Right: Conflict Inspector with Sticky Bottom Action Row */}
          <Panel defaultSize="28%" minSize="22%">
            <div className="flex h-full flex-col border-l border-[#e7e7e7] bg-white">
              {selectedFinding ? (
                <>
                  <div className="border-b border-[#e7e7e7] px-4 py-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#777777]">
                        {selectedFinding.finding_id}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <StatusPill status={selectedFinding.severity} compact />
                        <StatusPill status={selectedFinding.status} compact />
                      </div>
                    </div>
                    <h2 className="mt-1.5 text-sm font-semibold text-[#171717]">
                      {selectedFinding.description}
                    </h2>
                    <p className="mt-1 text-[11px] text-[#777777]">
                      Type: <code className="text-[#171717]">{selectedFinding.type}</code> ·
                      Confidence: <span className="tabular-nums">{selectedFinding.confidence.toFixed(2)}</span>
                    </p>
                  </div>

                  <div className="flex-1 space-y-4 overflow-y-auto p-4">
                    <div>
                      <h3 className="text-[11px] font-semibold uppercase tracking-wide text-[#777777]">
                        Extracted Evidence & Normalized Values
                      </h3>
                      <div className="mt-2 space-y-2.5">
                        {selectedFinding.evidence.map((ev, i) => (
                          <div
                            key={`${ev.file}-${i}`}
                            className="rounded-lg border border-[#e7e7e7] bg-[#f7f7f8]/60 p-3 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-[#171717]">
                                {ev.file}
                              </span>
                              <span className="text-[11px] text-[#777777]">
                                {ev.sheet
                                  ? `${ev.sheet}!${ev.cell ?? ""}`
                                  : `p.${ev.page ?? ev.slide ?? 1}`}
                              </span>
                            </div>
                            {ev.normalized && (
                              <div className="mt-1.5 inline-flex items-center gap-1.5 rounded bg-[#f3ecfc] px-2 py-0.5 text-[11px] font-medium text-[#7b35d8]">
                                <span>Normalized:</span>
                                <span>
                                  {String(ev.normalized.value)} {ev.normalized.unit ?? ""}
                                </span>
                              </div>
                            )}
                            {ev.text && (
                              <p className="mt-1.5 text-[11px] leading-relaxed text-[#555555]">
                                {ev.text}
                              </p>
                            )}
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() => void handleAction("resolved", ev.file)}
                              className="mt-2 rounded border border-[#e7e7e7] bg-white px-2 py-1 text-[11px] font-medium text-[#171717] hover:border-[#7b35d8] hover:text-[#7b35d8]"
                            >
                              Keep this source as truth
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>

                    {selectedFinding.limitations && (
                      <div className="rounded-lg border border-[#e7e7e7] bg-[#fff7ea] p-3 text-[11px] text-[#8a5506]">
                        <strong>Note:</strong> {selectedFinding.limitations}
                      </div>
                    )}
                  </div>

                  {/* Sticky Bottom Action Row (per DESIGN.md) */}
                  <div className="flex items-center gap-2 border-t border-[#e7e7e7] bg-white p-3">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => void handleAction("dismissed")}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-[#fff0f1] px-3 py-2 text-xs font-medium text-[#d93645] hover:bg-[#ffe1e4] disabled:opacity-50"
                    >
                      <X className="h-3.5 w-3.5" />
                      <span>Dismiss</span>
                    </button>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => void handleAction("confirmed")}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-[#171717] px-3 py-2 text-xs font-medium text-white hover:bg-[#2d2d2d] disabled:opacity-50"
                    >
                      <Check className="h-3.5 w-3.5" />
                      <span>Confirm Conflict</span>
                    </button>
                  </div>
                </>
              ) : (
                <div className="flex h-full items-center justify-center p-4 text-xs text-[#777777]">
                  No conflict selected.
                </div>
              )}
            </div>
          </Panel>
        </Group>
      </div>
    </div>
  );
}
