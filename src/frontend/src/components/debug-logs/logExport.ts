import type { DocumentRecord } from "../../types/ir";

const FEATURE_STORAGE_KEY = "documind:feature:copy-all-logs";

/**
 * Runtime feature flag check without modifying source code:
 * 1. URL query param `?copyAllLogs=0|1` (persisted to localStorage)
 * 2. localStorage key `documind:feature:copy-all-logs` (`"false"` disables)
 * 3. Env var `VITE_ENABLE_COPY_ALL_LOGS` (`"false"` disables)
 */
export function isCopyLogsEnabled(): boolean {
  try {
    const params = new URLSearchParams(window.location.search);
    const qp = params.get("copyAllLogs");
    if (qp === "0" || qp === "false") {
      window.localStorage.setItem(FEATURE_STORAGE_KEY, "false");
      return false;
    }
    if (qp === "1" || qp === "true") {
      window.localStorage.setItem(FEATURE_STORAGE_KEY, "true");
      return true;
    }
    const stored = window.localStorage.getItem(FEATURE_STORAGE_KEY);
    if (stored === "false") return false;
    if (stored === "true") return true;
  } catch {
    // Ignore storage/URL access errors
  }
  return import.meta.env.VITE_ENABLE_COPY_ALL_LOGS !== "false";
}

function formatTime(ts: string): string {
  const ms = Date.parse(ts);
  if (Number.isNaN(ms)) return ts;
  return new Date(ms).toLocaleTimeString([], {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatRunLogs(doc: DocumentRecord, runNumber?: number): string {
  const sepMajor = "=".repeat(80);
  const sepMinor = "-".repeat(80);
  const logs = doc.logs ?? [];
  const latency =
    doc.metrics?.total_latency_ms !== undefined
      ? `${(doc.metrics.total_latency_ms / 1000).toFixed(2)}s`
      : "n/a";
  const tokens = doc.metrics?.tokens?.total
    ? `${doc.metrics.tokens.total.toLocaleString()} tok`
    : "n/a";
  const prefix = runNumber !== undefined ? `[RUN #${runNumber}] ` : "";

  const lines: string[] = [
    sepMajor,
    `${prefix}File: ${doc.filename || doc.doc_id} | doc_id: ${doc.doc_id}`,
    `Status: ${doc.status} | Stage: ${doc.stage} | Latency: ${latency} | Tokens: ${tokens}`,
  ];
  if (doc.created_at || doc.finished_at) {
    lines.push(`Created: ${doc.created_at ?? "n/a"} | Finished: ${doc.finished_at ?? "n/a"}`);
  }
  if (doc.red_flags && doc.red_flags.length > 0) {
    lines.push(`Red Flags: ${doc.red_flags.join(", ")}`);
  }
  if (doc.error) {
    lines.push(`Error: ${doc.error}`);
  }
  lines.push(sepMinor);

  if (logs.length === 0) {
    lines.push("(no logs recorded for this run)");
  } else {
    logs.forEach((entry, idx) => {
      const prevTs = idx > 0 ? Date.parse(logs[idx - 1].ts) : NaN;
      const curTs = Date.parse(entry.ts);
      const delta =
        !Number.isNaN(prevTs) && !Number.isNaN(curTs)
          ? `+${((curTs - prevTs) / 1000).toFixed(1)}s`
          : "+0.0s";
      const timeStr = formatTime(entry.ts);
      lines.push(
        `${entry.ts} (${timeStr} | ${delta.padStart(6, " ")}) [${entry.stage}/${entry.action}] ${entry.message}`,
      );
    });
  }
  lines.push(sepMajor);
  return lines.join("\n");
}

export function formatAllRunsLogs(docs: DocumentRecord[]): {
  text: string;
  runCount: number;
  lineCount: number;
} {
  const sepMajor = "=".repeat(80);
  const totalLines = docs.reduce((acc, d) => acc + (d.logs?.length ?? 0), 0);
  const statusCounts = docs.reduce<Record<string, number>>((acc, d) => {
    acc[d.status] = (acc[d.status] ?? 0) + 1;
    return acc;
  }, {});

  const parts: string[] = [
    sepMajor,
    `DOCUMIND PIPELINE LOGS EXPORT`,
    `Exported At : ${new Date().toISOString()}`,
    `Total Runs  : ${docs.length} (${
      Object.entries(statusCounts)
        .map(([k, v]) => `${k}: ${v}`)
        .join(", ") || "none"
    })`,
    `Total Lines : ${totalLines}`,
    sepMajor,
  ];

  docs.forEach((doc, runIdx) => {
    parts.push("");
    parts.push(formatRunLogs(doc, runIdx + 1));
  });

  return {
    text: parts.join("\n"),
    runCount: docs.length,
    lineCount: totalLines,
  };
}

export async function writeClipboard(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  document.body.removeChild(ta);
  if (!ok) {
    throw new Error("Clipboard copy was rejected by the browser");
  }
}

