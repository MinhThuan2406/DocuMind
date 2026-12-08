import { AlertCircle, CheckCircle2, Clock, Loader2, ShieldAlert, XCircle } from "lucide-react";

interface StatusPillProps {
  status?: string | null;
  compact?: boolean;
}

const STYLES: Record<string, { bg: string; text: string; label: string }> = {
  done: { bg: "bg-[#edf9f0]", text: "text-[#27934a]", label: "Done" },
  completed: { bg: "bg-[#edf9f0]", text: "text-[#27934a]", label: "Parsed" },
  confirmed: { bg: "bg-[#edf9f0]", text: "text-[#27934a]", label: "Confirmed" },
  resolved: { bg: "bg-[#f3ecfc]", text: "text-[#7b35d8]", label: "Resolved" },
  open: { bg: "bg-[#fff7ea]", text: "text-[#b87108]", label: "Open" },
  queued: { bg: "bg-[#f7f7f8]", text: "text-[#777777]", label: "Queued" },
  processing: { bg: "bg-[#fff7ea]", text: "text-[#b87108]", label: "Processing" },
  pre: { bg: "bg-[#fff7ea]", text: "text-[#b87108]", label: "Pre" },
  core: { bg: "bg-[#f3ecfc]", text: "text-[#7b35d8]", label: "Core" },
  post: { bg: "bg-[#f3ecfc]", text: "text-[#7b35d8]", label: "Post" },
  parsing: { bg: "bg-[#fff7ea]", text: "text-[#b87108]", label: "Parsing" },
  recovery: { bg: "bg-[#f3ecfc]", text: "text-[#7b35d8]", label: "Recovery" },
  indexing: { bg: "bg-[#f3ecfc]", text: "text-[#7b35d8]", label: "Indexing" },
  dismissed: { bg: "bg-[#f7f7f8]", text: "text-[#777777]", label: "Dismissed" },
  error: { bg: "bg-[#fff0f1]", text: "text-[#d93645]", label: "Error" },
  high: { bg: "bg-[#fff0f1]", text: "text-[#d93645]", label: "High" },
  medium: { bg: "bg-[#fff7ea]", text: "text-[#b87108]", label: "Medium" },
  low: { bg: "bg-[#f7f7f8]", text: "text-[#777777]", label: "Low" },
};

export function StatusPill({ status, compact = false }: StatusPillProps) {
  const safeStatus = (status ?? "unknown").toString();
  const key = safeStatus.toLowerCase();
  const cfg = STYLES[key] ?? {
    bg: "bg-[#f7f7f8]",
    text: "text-[#555555]",
    label: safeStatus,
  };

  const renderIcon = () => {
    if (key === "done" || key === "completed" || key === "confirmed" || key === "resolved") {
      return <CheckCircle2 className="h-3 w-3 shrink-0" />;
    }
    if (
      key === "processing" ||
      key === "pre" ||
      key === "core" ||
      key === "post" ||
      key === "parsing" ||
      key === "recovery" ||
      key === "indexing"
    ) {
      return <Loader2 className="h-3 w-3 shrink-0 animate-spin" />;
    }
    if (key === "error" || key === "high") {
      return <XCircle className="h-3 w-3 shrink-0" />;
    }
    if (key === "open" || key === "medium") {
      return <ShieldAlert className="h-3 w-3 shrink-0" />;
    }
    if (key === "dismissed") {
      return <AlertCircle className="h-3 w-3 shrink-0" />;
    }
    return <Clock className="h-3 w-3 shrink-0" />;
  };

  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full font-medium whitespace-nowrap ${cfg.bg} ${cfg.text} ${compact ? "px-1.5 py-0.5 text-[11px]" : "px-2 py-0.5 text-xs"
        }`}
    >
      {renderIcon()}
      <span>{cfg.label}</span>
    </span>
  );
}
