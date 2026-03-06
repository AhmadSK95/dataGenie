"use client";

import { useState } from "react";
import { Plus, ChevronDown, ChevronUp } from "lucide-react";
import { useAppStore } from "@/lib/store";
import type { DatasetSummary } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";

interface DatasetSwitcherProps {
  onSelect: (id: string) => void;
  onUploadNew: () => void;
}

const STATUS_VARIANT: Record<string, "default" | "secondary" | "destructive" | "outline"> = {
  ready: "default",
  processing: "secondary",
  profiling: "secondary",
  understanding: "secondary",
  error: "destructive",
};

export function DatasetSwitcher({ onSelect, onUploadNew }: DatasetSwitcherProps) {
  const [expanded, setExpanded] = useState(false);
  const { activeDataset, datasets } = useAppStore();

  return (
    <Collapsible open={expanded} onOpenChange={setExpanded} className="border-b border-border">
      <CollapsibleTrigger className="w-full flex items-center justify-between px-4 py-3 text-sm hover:bg-accent/50 transition-colors">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-medium truncate">
            {activeDataset?.name ?? "Select dataset"}
          </span>
        </div>
        {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
      </CollapsibleTrigger>

      <CollapsibleContent>
        <div className="px-2 pb-2 space-y-1">
          {datasets.map((ds: DatasetSummary) => (
            <button
              key={ds.id}
              onClick={() => {
                if (ds.status === "ready") {
                  onSelect(ds.id);
                  setExpanded(false);
                }
              }}
              disabled={ds.status !== "ready"}
              className={`w-full text-left px-3 py-2 rounded-lg text-sm transition-colors disabled:opacity-50 disabled:cursor-not-allowed ${
                activeDataset?.id === ds.id
                  ? "bg-primary/10 border border-primary/30"
                  : "hover:bg-accent/50"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium truncate">{ds.name}</span>
                <Badge variant={STATUS_VARIANT[ds.status] || "secondary"} className="text-[9px]">
                  {ds.status}
                </Badge>
              </div>
              {ds.row_count != null && (
                <p className="text-xs text-muted-foreground mt-0.5">
                  {ds.row_count.toLocaleString()} rows
                  {ds.column_count != null && <> &middot; {ds.column_count} cols</>}
                </p>
              )}
            </button>
          ))}

          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start gap-2 text-muted-foreground"
            onClick={() => {
              onUploadNew();
              setExpanded(false);
            }}
          >
            <Plus size={14} />
            Upload new
          </Button>
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
