"use client";

import { useRef, useState } from "react";
import {
  Upload,
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  X,
  ArrowRight,
  Layers,
} from "lucide-react";
import { uploadDataset, uploadDatasetBatch } from "@/lib/api";
import { useAppStore } from "@/lib/store";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Input } from "@/components/ui/input";
import { toast } from "sonner";

interface FileUploadProps {
  onUploadComplete: (datasetId: string) => void;
  /** Current processing status from parent polling (e.g. "parsing", "profiling", "understanding") */
  processingStatus?: string | null;
}

type UploadStage = "idle" | "files-ready" | "uploading" | "processing" | "done";

const ALLOWED_EXTENSIONS = [".csv", ".xlsx", ".xls", ".pdf"];

function getFileExtBadge(name: string) {
  const ext = name.slice(name.lastIndexOf(".")).toLowerCase();
  const colors: Record<string, string> = {
    ".csv": "bg-emerald-100 text-emerald-800 dark:bg-emerald-900 dark:text-emerald-200",
    ".xlsx": "bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200",
    ".xls": "bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200",
    ".pdf": "bg-red-100 text-red-800 dark:bg-red-900 dark:text-red-200",
  };
  return (
    <span className={`px-1.5 py-0.5 rounded text-[10px] font-medium uppercase ${colors[ext] || ""}`}>
      {ext.replace(".", "")}
    </span>
  );
}

function stemName(filename: string) {
  return filename.replace(/\.[^.]+$/, "").replace(/[-_]/g, " ");
}

export function FileUpload({ onUploadComplete, processingStatus }: FileUploadProps) {
  const { isUploading, setIsUploading } = useAppStore();
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState<UploadStage>("idle");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [workspaceName, setWorkspaceName] = useState("");
  const [uploadPhase, setUploadPhase] = useState(0);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const uploadPhases = [
    "Uploading files...",
    "Parsing & profiling...",
    "Understanding your data...",
  ];

  function handleFilesSelected(files: FileList | File[]) {
    const fileArray = Array.from(files);
    if (fileArray.length === 0) return;

    const valid: File[] = [];
    const rejected: string[] = [];
    for (const file of fileArray) {
      const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
      if (ALLOWED_EXTENSIONS.includes(ext)) {
        valid.push(file);
      } else {
        rejected.push(file.name);
      }
    }

    if (rejected.length > 0) {
      setError(`Unsupported: ${rejected.join(", ")}. Use CSV, Excel, or PDF.`);
    } else {
      setError(null);
    }

    if (valid.length === 0) return;

    setSelectedFiles(valid);
    setStage("files-ready");
  }

  function removeFile(index: number) {
    const newFiles = selectedFiles.filter((_, i) => i !== index);
    if (newFiles.length === 0) {
      setStage("idle");
    }
    setSelectedFiles(newFiles);
  }

  async function handleUpload() {
    if (selectedFiles.length === 0) return;

    setStage("uploading");
    setIsUploading(true);
    setUploadPhase(0);
    setUploadProgress(10);

    // Simulate progress phases
    const phaseTimer1 = setTimeout(() => {
      setUploadPhase(1);
      setUploadProgress(45);
    }, 1500);
    const phaseTimer2 = setTimeout(() => {
      setUploadPhase(2);
      setUploadProgress(75);
    }, 3500);

    try {
      const result =
        selectedFiles.length === 1
          ? await uploadDataset(selectedFiles[0])
          : await uploadDatasetBatch(
              selectedFiles,
              workspaceName || undefined
            );

      clearTimeout(phaseTimer1);
      clearTimeout(phaseTimer2);
      setUploadProgress(100);
      setStage("processing");
      setIsUploading(false);
      toast.success("Files uploaded", {
        description: "Processing and profiling your data...",
      });
      if (inputRef.current) inputRef.current.value = "";
      onUploadComplete(result.id);
    } catch (e) {
      clearTimeout(phaseTimer1);
      clearTimeout(phaseTimer2);
      const msg = e instanceof Error ? e.message : "Upload failed";
      setError(msg);
      toast.error("Upload failed", { description: msg });
      setStage("files-ready");
      setIsUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  function handleInputChange(e: React.ChangeEvent<HTMLInputElement>) {
    if (e.target.files && e.target.files.length > 0) {
      handleFilesSelected(e.target.files);
    }
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFilesSelected(e.dataTransfer.files);
    }
  }

  // === IDLE STAGE ===
  if (stage === "idle") {
    return (
      <div className="space-y-3">
        <div
          className={`upload-zone-border ${isDragOver ? "drag-over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={handleDrop}
        >
          <label
            htmlFor="file-upload-input"
            className="block p-12 text-center cursor-pointer rounded-xl bg-background"
          >
            <input
              id="file-upload-input"
              ref={inputRef}
              type="file"
              multiple
              accept=".csv,.xlsx,.xls,.pdf"
              onChange={handleInputChange}
              className="sr-only"
            />
            <div className="flex flex-col items-center gap-4">
              <div className="relative">
                <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center">
                  <Upload size={28} className="text-primary" />
                </div>
              </div>
              <div className="space-y-2">
                <h3 className="text-lg font-semibold font-[family-name:var(--font-heading)]">
                  Create your data workspace
                </h3>
                <p className="text-sm text-muted-foreground max-w-md mx-auto">
                  Multiple files become tables in one unified workspace.
                  Drop your CSV, Excel, or PDF files here.
                </p>
              </div>
              <div className="flex items-center gap-6 text-xs text-muted-foreground mt-2">
                <span className="flex items-center gap-1.5">
                  <FileSpreadsheet size={14} />
                  CSV, Excel, PDF
                </span>
                <span className="flex items-center gap-1.5">
                  <Layers size={14} />
                  Multi-file support
                </span>
              </div>
            </div>
          </label>
        </div>

        {error && (
          <div className="flex items-center gap-2 p-3 rounded-lg bg-destructive/10 text-destructive text-sm">
            <AlertCircle size={16} />
            {error}
          </div>
        )}
      </div>
    );
  }

  // === FILES READY STAGE ===
  if (stage === "files-ready") {
    return (
      <div className="space-y-4 animate-fade-in">
        <div className="space-y-2">
          <h3 className="text-lg font-semibold font-[family-name:var(--font-heading)]">
            Your workspace tables
          </h3>
          <p className="text-sm text-muted-foreground">
            {selectedFiles.length} file{selectedFiles.length > 1 ? "s" : ""} will become
            {selectedFiles.length > 1 ? " connected tables" : " a table"} in your workspace.
          </p>
        </div>

        {/* File cards */}
        <div className="space-y-2">
          {selectedFiles.map((file, i) => (
            <Card key={`${file.name}-${file.size}-${i}`} className="p-3 flex items-center gap-3">
              <div className="w-9 h-9 rounded-lg bg-primary/10 flex items-center justify-center shrink-0">
                <FileSpreadsheet size={18} className="text-primary" />
              </div>
              <div className="flex-1 min-w-0">
                <p className="font-medium text-sm truncate">{stemName(file.name)}</p>
                <p className="text-xs text-muted-foreground">{(file.size / 1024).toFixed(0)} KB</p>
              </div>
              {getFileExtBadge(file.name)}
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7 shrink-0"
                onClick={() => removeFile(i)}
              >
                <X size={14} />
              </Button>
            </Card>
          ))}
        </div>

        {/* Connector visual */}
        {selectedFiles.length > 1 && (
          <div className="flex items-center justify-center py-1">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <div className="w-8 h-px bg-border" />
              <Layers size={14} className="text-primary" />
              <span>Unified workspace</span>
              <div className="w-8 h-px bg-border" />
            </div>
          </div>
        )}

        {/* Workspace name */}
        <Input
          value={workspaceName}
          onChange={(e) => setWorkspaceName(e.target.value)}
          placeholder="Workspace name (optional)"
          className="text-sm"
        />

        {/* Add more + Upload */}
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => inputRef.current?.click()}
            className="text-sm"
          >
            Add more files
          </Button>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".csv,.xlsx,.xls,.pdf"
            onChange={(e) => {
              if (e.target.files) {
                const newFiles = [...selectedFiles, ...Array.from(e.target.files)];
                setSelectedFiles(newFiles);
              }
            }}
            className="sr-only"
          />
          <div className="flex-1" />
          <Button onClick={handleUpload} className="gap-2">
            Create Workspace
            <ArrowRight size={16} />
          </Button>
        </div>

        {error && (
          <div className="flex items-center gap-2 p-3 rounded-lg bg-destructive/10 text-destructive text-sm">
            <AlertCircle size={16} />
            {error}
          </div>
        )}
      </div>
    );
  }

  // === UPLOADING STAGE ===
  if (stage === "uploading") {
    return (
      <div className="space-y-6 animate-fade-in">
        <div className="text-center space-y-2">
          <div className="w-12 h-12 rounded-2xl bg-primary/10 flex items-center justify-center mx-auto">
            <Layers size={24} className="text-primary animate-pulse" />
          </div>
          <h3 className="text-lg font-semibold font-[family-name:var(--font-heading)]">
            Building your workspace
          </h3>
          <p className="text-sm text-muted-foreground">
            {uploadPhases[uploadPhase]}
          </p>
        </div>

        <Progress value={uploadProgress} className="h-2" />

        <div className="space-y-1">
          {uploadPhases.map((phase, i) => (
            <div
              key={`phase-${phase}`}
              className={`flex items-center gap-2 text-sm px-3 py-1.5 rounded ${
                i < uploadPhase
                  ? "text-muted-foreground"
                  : i === uploadPhase
                    ? "text-foreground font-medium"
                    : "text-muted-foreground/50"
              }`}
            >
              {i < uploadPhase ? (
                <CheckCircle2 size={14} className="text-primary" />
              ) : i === uploadPhase ? (
                <div className="w-3.5 h-3.5 rounded-full border-2 border-primary border-t-transparent animate-spin" />
              ) : (
                <div className="w-3.5 h-3.5 rounded-full border-2 border-muted" />
              )}
              {phase}
            </div>
          ))}
        </div>
      </div>
    );
  }

  // === PROCESSING STAGE (backend is parsing/profiling/understanding) ===
  if (stage === "processing") {
    const STATUS_LABELS: Record<string, string> = {
      processing: "Parsing files...",
      parsing: "Parsing files...",
      normalizing: "Normalizing data...",
      profiling: "Profiling columns...",
      understanding: "AI is understanding your data...",
    };
    const statusLabel = processingStatus
      ? STATUS_LABELS[processingStatus] || `${processingStatus}...`
      : "Processing...";

    return (
      <div className="space-y-6 animate-fade-in">
        <div className="text-center space-y-2">
          <div className="w-12 h-12 rounded-2xl bg-primary/10 flex items-center justify-center mx-auto">
            <Layers size={24} className="text-primary animate-pulse" />
          </div>
          <h3 className="text-lg font-semibold font-[family-name:var(--font-heading)]">
            Building your workspace
          </h3>
          <p className="text-sm text-muted-foreground">
            {statusLabel}
          </p>
          <p className="text-xs text-muted-foreground">
            Large datasets with many columns may take a few minutes for AI understanding.
          </p>
        </div>
        <div className="flex justify-center">
          <div className="flex gap-1">
            <span className="typing-dot" />
            <span className="typing-dot" />
            <span className="typing-dot" />
          </div>
        </div>
      </div>
    );
  }

  // === DONE STAGE ===
  return (
    <div className="text-center space-y-4 animate-scale-in">
      <div className="w-12 h-12 rounded-2xl bg-emerald-100 dark:bg-emerald-900/30 flex items-center justify-center mx-auto">
        <CheckCircle2 size={24} className="text-emerald-600 dark:text-emerald-400" />
      </div>
      <div>
        <h3 className="text-lg font-semibold font-[family-name:var(--font-heading)]">
          Workspace ready!
        </h3>
        <p className="text-sm text-muted-foreground">
          Launching analysis view...
        </p>
      </div>
    </div>
  );
}
