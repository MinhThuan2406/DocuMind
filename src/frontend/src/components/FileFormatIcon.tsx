import {
  File,
  FileCode2,
  FileImage,
  FileSpreadsheet,
  FileText,
  FileType,
  Presentation,
} from "lucide-react";

interface FileFormatIconProps {
  filename?: string | null;
  className?: string;
}

export function FileFormatIcon({ filename, className = "h-4 w-4" }: FileFormatIconProps) {
  const lower = (filename ?? "").toLowerCase();

  if (lower.endsWith(".pdf")) {
    return <FileType className={`shrink-0 text-[#dc2626] ${className}`} />;
  }
  if (/\.(xlsx|xls|ods|csv|tsv)$/.test(lower)) {
    return <FileSpreadsheet className={`shrink-0 text-[#27934a] ${className}`} />;
  }
  if (/\.(docx|doc|odt|rtf)$/.test(lower)) {
    return <FileText className={`shrink-0 text-[#2563eb] ${className}`} />;
  }
  if (/\.(pptx|ppt|odp)$/.test(lower)) {
    return <Presentation className={`shrink-0 text-[#ea580c] ${className}`} />;
  }
  if (/\.(png|jpe?g|webp|bmp|tiff?)$/.test(lower)) {
    return <FileImage className={`shrink-0 text-[#0891b2] ${className}`} />;
  }
  if (/\.(md|html?)$/.test(lower)) {
    return <FileCode2 className={`shrink-0 text-[#7b35d8] ${className}`} />;
  }
  return <File className={`shrink-0 text-[#777777] ${className}`} />;
}
