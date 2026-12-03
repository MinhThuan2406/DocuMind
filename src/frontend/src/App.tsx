import { FileSearch, GitCompareArrows, Layers, Upload } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { ParsingReviewView } from "./components/ParsingReviewView";
import { UploadView } from "./components/UploadView";
import type { DocumentRecord } from "./types/ir";

type WorkspaceTab = "upload" | "review" | "conflicts";

export function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("upload");
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const fetchDocuments = useCallback(async () => {
    try {
      const list = await api.listDocuments();
      setDocuments(list);
      setSelectedDocId((prev) => prev ?? list[0]?.doc_id ?? null);
    } catch {
      // Backend might be offline; keep current state
    }
  }, []);

  useEffect(() => {
    void fetchDocuments();
  }, [fetchDocuments]);

  // Poll every 1.5s while any document is still processing
  const hasProcessing = documents.some((d) => d.status === "processing");
  useEffect(() => {
    if (!hasProcessing) return;
    const timer = window.setInterval(() => {
      void fetchDocuments();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [hasProcessing, fetchDocuments]);

  const handleUploadFiles = async (files: File[], doEnrich: boolean) => {
    setIsUploading(true);
    setUploadError(null);
    try {
      const created: DocumentRecord[] = [];
      for (const file of files) {
        const rec = await api.uploadDocument(file, doEnrich);
        created.push(rec);
      }
      setDocuments((prev) => {
        const createdIds = new Set(created.map((c) => c.doc_id));
        return [...created, ...prev.filter((d) => !createdIds.has(d.doc_id))];
      });
      if (created[0]) {
        setSelectedDocId(created[0].doc_id);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    await api.deleteDocument(docId);
    setDocuments((prev) => prev.filter((d) => d.doc_id !== docId));
    setSelectedDocId((prev) => (prev === docId ? null : prev));
  };

  const selectedDoc = documents.find((d) => d.doc_id === selectedDocId) ?? null;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-white text-[#171717]">
      {/* Primary Dark Navigation Bar */}
      <header className="flex h-11 shrink-0 items-center justify-between bg-[#171717] px-4 text-xs text-white">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 font-semibold tracking-tight">
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-[#7b35d8] text-white">
              <Layers className="h-3.5 w-3.5" />
            </span>
            <span>DocuMind</span>
          </div>

          <nav className="flex items-center gap-1">
            {(
              [
                { id: "upload", label: "Upload & Pipeline", icon: Upload },
                { id: "review", label: "Parsing Review", icon: FileSearch },
                { id: "conflicts", label: "Conflict Dashboard", icon: GitCompareArrows },
              ] as const
            ).map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium whitespace-nowrap transition-colors ${
                    active
                      ? "bg-white/15 text-white"
                      : "text-white/65 hover:bg-white/10 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Workspace Breadcrumb Header */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[#e7e7e7] bg-white px-4 text-xs">
        <div className="flex items-center gap-1.5 text-[#777777]">
          <span>Workspace</span>
          <span>›</span>
          <span className="font-medium text-[#171717]">
            {selectedDoc?.filename ?? "All documents"}
          </span>
          <span>›</span>
          <span className="capitalize text-[#171717]">{activeTab}</span>
        </div>
        <span className="text-[11px] text-[#777777]">
          {documents.length} document(s)
          {hasProcessing ? " · Processing..." : ""}
        </span>
      </div>

      {/* Main Content */}
      <main className="flex-1 overflow-hidden">
        {activeTab === "upload" && (
          <UploadView
            documents={documents}
            isUploading={isUploading}
            uploadError={uploadError}
            onUploadFiles={handleUploadFiles}
            onRefresh={() => void fetchDocuments()}
            onOpenDocument={(docId) => {
              setSelectedDocId(docId);
              setActiveTab("review");
            }}
            onDeleteDocument={handleDeleteDocument}
          />
        )}

        {activeTab === "review" && (
          <ParsingReviewView
            documents={documents}
            selectedDocId={selectedDocId}
            onSelectDoc={setSelectedDocId}
          />
        )}

        {activeTab === "conflicts" && (
          <div className="flex h-full flex-col items-center justify-center bg-[#f7f7f8] p-6 text-center">
            <GitCompareArrows className="h-8 w-8 text-[#777777]" />
            <p className="mt-3 text-sm font-medium text-[#171717]">
              Cross-Document Conflict Dashboard
            </p>
            <p className="mt-1 max-w-md text-xs text-[#777777]">
              The current <code className="rounded bg-white px-1 py-0.5">demo</code> backend
              currently serves the Parsing API (<code className="rounded bg-white px-1 py-0.5">/api/documents</code>).
              Once <code className="rounded bg-white px-1 py-0.5">src/backend/indexing/</code> and
              consistency endpoints are added, cross-document conflicts will appear here.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
