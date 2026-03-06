"use client";

import { useState } from "react";
import {
  Download,
  Loader2,
  Image,
  FileSpreadsheet,
  FileText,
  FileCode,
  Copy,
  Check,
} from "lucide-react";
import {
  exportChart,
  exportData,
  exportReport,
  type ChatMessage,
} from "@/lib/api";
import { useAppStore } from "@/lib/store";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

interface ExportButtonsProps {
  message: ChatMessage;
}

export function ExportButtons({ message }: ExportButtonsProps) {
  const [loading, setLoading] = useState<string | null>(null);
  const [copiedMd, setCopiedMd] = useState(false);
  const { activeDataset, activeSession } = useAppStore();

  const hasChart = message.chart && message.chart.data && message.chart.data.length > 0;
  const hasTable = message.result_table && message.result_table.length > 0;
  const isAssistant = message.role === "assistant";

  if (!hasChart && !hasTable && !isAssistant) return null;

  function downloadBlob(blob: Blob, filename: string) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleExportChart(format: "png" | "svg") {
    if (!message.chart) return;
    setLoading(`chart-${format}`);
    try {
      const blob = await exportChart({
        chart_spec: message.chart,
        format,
        width: 800,
        height: 500,
      });
      downloadBlob(blob, `chart-${Date.now()}.${format}`);
    } catch {
      // Export may not be available
    } finally {
      setLoading(null);
    }
  }

  async function handleExportData(format: "csv" | "excel") {
    if (!activeDataset) return;
    setLoading(`data-${format}`);
    try {
      const blob = await exportData({
        dataset_id: activeDataset.id,
        format,
        query: message.reasoning?.sql_query ?? undefined,
      });
      const ext = format === "excel" ? "xlsx" : "csv";
      downloadBlob(blob, `data-${Date.now()}.${ext}`);
    } catch {
      // Export may not be available
    } finally {
      setLoading(null);
    }
  }

  async function handleCopyMarkdown() {
    await navigator.clipboard.writeText(message.content);
    setCopiedMd(true);
    setTimeout(() => setCopiedMd(false), 2000);
  }

  async function handleExportReport() {
    if (!activeSession) return;
    setLoading("report");
    try {
      const blob = await exportReport({
        session_id: activeSession.id,
        include_charts: true,
      });
      downloadBlob(blob, `report-${Date.now()}.html`);
    } catch {
      // Export may not be available
    } finally {
      setLoading(null);
    }
  }

  const isLoading = loading !== null;

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          className="h-6 px-2 text-xs text-muted-foreground"
          disabled={isLoading}
        >
          {isLoading ? (
            <Loader2 size={12} className="animate-spin mr-1" />
          ) : (
            <Download size={12} className="mr-1" />
          )}
          Export
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-48">
        {hasChart && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="text-xs">Chart</DropdownMenuLabel>
            <DropdownMenuItem onClick={() => handleExportChart("png")}>
              <Image size={14} />
              PNG Image
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => handleExportChart("svg")}>
              <FileCode size={14} />
              SVG Vector
            </DropdownMenuItem>
          </DropdownMenuGroup>
        )}

        {hasChart && hasTable && <DropdownMenuSeparator />}

        {hasTable && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="text-xs">Data</DropdownMenuLabel>
            <DropdownMenuItem onClick={() => handleExportData("csv")}>
              <FileText size={14} />
              CSV
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => handleExportData("excel")}>
              <FileSpreadsheet size={14} />
              Excel (.xlsx)
            </DropdownMenuItem>
          </DropdownMenuGroup>
        )}

        {isAssistant && (hasChart || hasTable) && <DropdownMenuSeparator />}

        {isAssistant && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="text-xs">Answer</DropdownMenuLabel>
            <DropdownMenuItem onClick={handleCopyMarkdown}>
              {copiedMd ? <Check size={14} /> : <Copy size={14} />}
              {copiedMd ? "Copied!" : "Copy as Markdown"}
            </DropdownMenuItem>
            {activeSession && (
              <DropdownMenuItem onClick={handleExportReport}>
                <FileText size={14} />
                HTML Report
              </DropdownMenuItem>
            )}
          </DropdownMenuGroup>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
