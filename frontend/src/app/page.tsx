"use client";

import { useState, useEffect } from "react";
import { useAppStore } from "@/lib/store";
import {
  listDatasets,
  getDataset,
  getDatasetTables,
  createSession,
  listSessions,
  getLLMConfig,
} from "@/lib/api";
import { FileUpload } from "@/components/FileUpload";
import { DataOverview } from "@/components/DataOverview";
import { ChatWindow } from "@/components/ChatWindow";
import { Header } from "@/components/Header";
import { DatasetSwitcher } from "@/components/DatasetSwitcher";
import { SessionHistory } from "@/components/SessionHistory";
import { DatabaseConnect } from "@/components/DatabaseConnect";
import { TableRelationshipView } from "@/components/TableRelationshipView";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Database, Table2 } from "lucide-react";

export default function Home() {
  const {
    activeDataset,
    setActiveDataset,
    setActiveSession,
    setMessages,
    setDatasets,
    setSessions,
    datasets,
    setLlmConfig,
    tables,
    setTables,
    activeTable,
  } = useAppStore();
  const [loading, setLoading] = useState(true);
  const [showDbConnect, setShowDbConnect] = useState(false);
  const [processingStatus, setProcessingStatus] = useState<string | null>(null);

  useEffect(() => {
    loadDatasets();
  }, []);

  async function loadDatasets() {
    try {
      const [list, config] = await Promise.all([
        listDatasets(),
        getLLMConfig().catch(() => null),
      ]);
      setDatasets(list);
      if (config) setLlmConfig(config);
    } catch {
      // Backend may not be running yet
    } finally {
      setLoading(false);
    }
  }

  async function loadTables(datasetId: string) {
    try {
      const tableList = await getDatasetTables(datasetId);
      setTables(tableList);
    } catch {
      setTables([]);
    }
  }

  async function handleDatasetSelect(id: string) {
    const detail = await getDataset(id);
    setActiveDataset(detail);

    // Load tables
    await loadTables(id);

    // Create a new session automatically
    const session = await createSession(id);
    setActiveSession(session);
    setMessages([]);

    try {
      const sessionList = await listSessions(id);
      setSessions(sessionList);
    } catch {
      // Sessions may not be available
    }
  }

  async function handleUploadComplete(datasetId: string) {
    await loadDatasets();
    pollDataset(datasetId);
  }

  async function pollDataset(id: string) {
    const poll = async () => {
      const detail = await getDataset(id);
      setProcessingStatus(detail.status);
      await loadDatasets(); // refresh the list so badge updates
      if (detail.status === "ready") {
        setProcessingStatus(null);
        setActiveDataset(detail);
        await loadTables(id);
        const session = await createSession(id);
        setActiveSession(session);
        setMessages([]);
      } else if (detail.status === "error") {
        setProcessingStatus(null);
        // Stop polling
      } else {
        setTimeout(poll, 3000);
      }
    };
    poll();
  }

  function handleAskQuestion(question: string) {
    // This will be passed to the chat input
    // For now, we can use the store or a ref — simplest: just focus the textarea
    const textarea = document.querySelector<HTMLTextAreaElement>("textarea");
    if (textarea) {
      const nativeInputValueSetter = Object.getOwnPropertyDescriptor(
        window.HTMLTextAreaElement.prototype,
        "value"
      )?.set;
      nativeInputValueSetter?.call(textarea, question);
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
      textarea.focus();
    }
  }

  // Analysis view
  if (activeDataset && activeDataset.status === "ready") {
    return (
      <div className="flex flex-col h-screen">
        <Header
          datasetName={activeDataset.name}
          activeTableName={activeTable ?? undefined}
          onBack={() => {
            setActiveDataset(null);
            setActiveSession(null);
            setMessages([]);
            setTables([]);
          }}
        />
        <div className="flex flex-1 overflow-hidden">
          <aside className="w-80 border-r border-border overflow-y-auto bg-sidebar">
            <DatasetSwitcher
              onSelect={handleDatasetSelect}
              onUploadNew={() => {
                setActiveDataset(null);
                setActiveSession(null);
                setMessages([]);
                setTables([]);
              }}
            />

            {/* Table Relationship View for multi-table datasets */}
            {tables.length >= 2 && (
              <TableRelationshipView
                tables={tables}
                relationships={activeDataset.semantic_model?.relationships ?? []}
                onAskQuestion={handleAskQuestion}
              />
            )}

            <SessionHistory datasetId={activeDataset.id} />
            <DataOverview dataset={activeDataset} onAskQuestion={handleAskQuestion} />
          </aside>
          <main className="flex-1 min-h-0">
            <ChatWindow />
          </main>
        </div>
      </div>
    );
  }

  // Landing / upload view
  return (
    <div className="flex flex-col h-screen">
      <Header />
      <main className="flex-1 flex items-center justify-center p-8 bg-dot-pattern">
        <div className="max-w-2xl w-full space-y-8">
          <div className="text-center space-y-3 animate-fade-in">
            <h1 className="text-4xl font-bold tracking-tight font-[family-name:var(--font-heading)]">
              data<span className="bg-gradient-to-r from-primary to-emerald-500 bg-clip-text text-transparent">Genie</span>
            </h1>
            <p className="text-muted-foreground text-lg">
              AI-powered data analytics that explains itself
            </p>
          </div>

          <div className="animate-slide-up">
            <FileUpload onUploadComplete={handleUploadComplete} processingStatus={processingStatus} />
          </div>

          <div className="flex justify-center animate-slide-up" style={{ animationDelay: "100ms" }}>
            <Button
              variant="outline"
              onClick={() => setShowDbConnect(true)}
              className="gap-2"
            >
              <Database size={16} />
              Or connect a database
            </Button>
          </div>

          <DatabaseConnect
            open={showDbConnect}
            onClose={() => setShowDbConnect(false)}
            onImportStarted={(datasetId) => {
              setShowDbConnect(false);
              handleUploadComplete(datasetId);
            }}
          />

          {datasets.length > 0 && (
            <div className="space-y-3 animate-slide-up" style={{ animationDelay: "200ms" }}>
              <h2 className="text-sm font-medium text-muted-foreground uppercase tracking-wide">
                Recent Datasets
              </h2>
              <div className="space-y-2">
                {datasets.map((ds) => (
                  <Card
                    key={ds.id}
                    className={`p-4 cursor-pointer transition-colors hover:border-primary/50 ${
                      ds.status !== "ready" ? "opacity-50 cursor-not-allowed" : ""
                    }`}
                    onClick={() => ds.status === "ready" && handleDatasetSelect(ds.id)}
                  >
                    <div className="flex justify-between items-center">
                      <div className="flex items-center gap-3">
                        <div className="w-9 h-9 rounded-lg bg-primary/10 flex items-center justify-center shrink-0">
                          <Table2 size={18} className="text-primary" />
                        </div>
                        <div>
                          <span className="font-medium">{ds.name}</span>
                          {ds.row_count && (
                            <p className="text-sm text-muted-foreground">
                              {ds.row_count.toLocaleString()} rows &middot;{" "}
                              {ds.column_count} columns
                              {ds.quality_score !== null && (
                                <> &middot; Quality: {ds.quality_score.toFixed(0)}/100</>
                              )}
                            </p>
                          )}
                        </div>
                      </div>
                      <StatusBadge status={ds.status} />
                    </div>
                  </Card>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const variants: Record<string, "default" | "secondary" | "destructive" | "outline"> = {
    ready: "default",
    processing: "secondary",
    profiling: "secondary",
    understanding: "secondary",
    error: "destructive",
  };
  return (
    <Badge variant={variants[status] || "secondary"} className="text-[10px]">
      {status}
    </Badge>
  );
}
