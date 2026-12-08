import { AlertCircle, Check, ClipboardCopy, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api/client";
import type { DocumentRecord } from "../../types/ir";
import {
  formatAllRunsLogs,
  formatRunLogs,
  isCopyLogsEnabled,
  writeClipboard,
} from "./logExport";

interface CopyAllLogsButtonProps {
  documents: DocumentRecord[];
}

type CopyState =
  | { status: "idle" }
  | { status: "copying" }
  | { status: "success"; runs: number; lines: number }
  | { status: "error"; message: string };

/** Isolated one-click button to copy full, untruncated logs across all runs & files. */
export function CopyAllLogsButton({ documents }: CopyAllLogsButtonProps) {
  const [enabled] = useState<boolean>(() => isCopyLogsEnabled());
  const [copyState, setCopyState] = useState<CopyState>({ status: "idle" });

  useEffect(() => {
    if (copyState.status !== "success" && copyState.status !== "error") return;
    const timer = window.setTimeout(() => setCopyState({ status: "idle" }), 3500);
    return () => window.clearTimeout(timer);
  }, [copyState]);

  if (!enabled) return null;

  const handleCopyAll = async () => {
    setCopyState({ status: "copying" });
    try {
      let docsToExport = documents;
      try {
        docsToExport = await api.listDocuments();
      } catch {
        // Fallback to current in-memory documents if polling/fetch fails
      }

      const { text, runCount, lineCount } = formatAllRunsLogs(docsToExport);
      await writeClipboard(text);
      setCopyState({ status: "success", runs: runCount, lines: lineCount });
    } catch (err) {
      setCopyState({
        status: "error",
        message: err instanceof Error ? err.message : "Failed to copy logs",
      });
    }
  };

  const isDisabled = copyState.status === "copying" || documents.length === 0;

  return (
    <div className="flex items-center gap-2">
      {copyState.status === "success" && (
        <span className="inline-flex items-center gap-1 rounded bg-[#edf9f0] px-2 py-0.5 text-[11px] font-medium text-[#27934a]">
          <Check className="h-3 w-3" />
          <span>
            Copied {copyState.runs} run(s) · {copyState.lines} log line(s)
          </span>
        </span>
      )}
      {copyState.status === "error" && (
        <span
          className="inline-flex items-center gap-1 rounded bg-[#fff0f1] px-2 py-0.5 text-[11px] font-medium text-[#d93645]"
          title={copyState.message}
        >
          <AlertCircle className="h-3 w-3" />
          <span>Copy failed: {copyState.message}</span>
        </span>
      )}

      <button
        type="button"
        disabled={isDisabled}
        onClick={() => void handleCopyAll()}
        className="inline-flex items-center gap-1.5 rounded-lg border border-[#e7e7e7] bg-white px-2.5 py-1 text-xs font-medium text-[#171717] hover:bg-[#f7f7f8] disabled:cursor-not-allowed disabled:opacity-45"
        title="Copy full logs of all files and runs to clipboard"
      >
        <ClipboardCopy className="h-3.5 w-3.5 text-[#777777]" />
        <span>{copyState.status === "copying" ? "Copying..." : "Copy All Logs"}</span>
      </button>
    </div>
  );
}

/** Compact inline copy button placed inside the per-file Logs control. */
export function CopyDocLogsButton({ doc }: { doc: DocumentRecord }) {
  const [enabled] = useState<boolean>(() => isCopyLogsEnabled());
  const [status, setStatus] = useState<"idle" | "copied" | "error">("idle");

  useEffect(() => {
    if (status === "idle") return;
    const timer = window.setTimeout(() => setStatus("idle"), 2000);
    return () => window.clearTimeout(timer);
  }, [status]);

  if (!enabled) return null;

  const handleCopyDoc = async (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await writeClipboard(formatRunLogs(doc));
      setStatus("copied");
    } catch {
      setStatus("error");
    }
  };

  return (
    <>
      <span className="h-4 w-px bg-[#e7e7e7]" />
      <button
        type="button"
        onClick={(e) => void handleCopyDoc(e)}
        className={`inline-flex items-center justify-center px-1.5 py-1 transition-colors ${
          status === "copied"
            ? "bg-[#edf9f0] text-[#27934a]"
            : status === "error"
              ? "bg-[#fff0f1] text-[#d93645]"
              : "text-[#777777] hover:bg-[#f7f7f8] hover:text-[#171717]"
        }`}
        title={
          status === "copied"
            ? "Copied logs for this file"
            : status === "error"
              ? "Failed to copy logs"
              : "Copy logs for this file"
        }
      >
        {status === "copied" ? (
          <Check className="h-3 w-3" />
        ) : status === "error" ? (
          <AlertCircle className="h-3 w-3" />
        ) : (
          <Copy className="h-3 w-3" />
        )}
      </button>
    </>
  );
}
