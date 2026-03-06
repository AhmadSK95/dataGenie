"use client";

import { type TableInfo, type Relationship } from "@/lib/api";
import { Table2, Link2 } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

interface TableRelationshipViewProps {
  tables: TableInfo[];
  relationships: Relationship[];
  onAskQuestion?: (question: string) => void;
}

export function TableRelationshipView({
  tables,
  relationships,
  onAskQuestion,
}: TableRelationshipViewProps) {
  if (tables.length < 2) return null;

  // Figure out which tables are connected by which relationships
  // (relationships reference column names; we try to match them to tables)
  const tableColumnMap = new Map<string, string>();
  for (const table of tables) {
    for (const col of table.columns) {
      // Map "column_name" -> table display_name
      // If columns share names across tables, last one wins (okay for display)
      tableColumnMap.set(`${table.display_name}.${col.name}`, table.display_name);
    }
  }

  return (
    <div className="p-4 space-y-3">
      <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground">
        <Link2 size={14} /> Schema Map
      </h3>

      {/* Table cards in a flex layout */}
      <div className="flex flex-wrap gap-3">
        {tables.map((table) => (
          <Card
            key={table.view_name}
            className="p-3 min-w-[120px] flex-1 hover:border-primary/50 transition-colors"
          >
            <div className="flex items-center gap-2 mb-2">
              <div className="w-7 h-7 rounded-md bg-primary/10 flex items-center justify-center">
                <Table2 size={14} className="text-primary" />
              </div>
              <div>
                <p className="font-medium text-sm">{table.display_name}</p>
                <p className="text-[10px] text-muted-foreground">
                  {table.columns.length} cols &middot; {table.row_count.toLocaleString()} rows
                </p>
              </div>
            </div>
          </Card>
        ))}
      </div>

      {/* Relationship connectors */}
      {relationships.length > 0 && (
        <div className="space-y-1.5">
          {relationships.map((rel, i) => (
            <button
              key={i}
              onClick={() => {
                if (onAskQuestion) {
                  onAskQuestion(
                    `Join the data on ${rel.column_a} and ${rel.column_b} and show me an analysis.`
                  );
                }
              }}
              className="w-full flex items-center gap-2 p-2 rounded-lg border bg-card hover:border-primary/50 transition-colors text-xs"
            >
              <Badge variant="outline" className="font-mono text-[9px]">
                {rel.column_a}
              </Badge>
              <div className="flex-1 flex items-center gap-1">
                <div className="flex-1 h-px bg-border" />
                <Link2 size={10} className="text-primary shrink-0" />
                <div className="flex-1 h-px bg-border" />
              </div>
              <Badge variant="outline" className="font-mono text-[9px]">
                {rel.column_b}
              </Badge>
              <Badge variant="secondary" className="text-[9px]">
                {rel.type.replace("_", " ")}
              </Badge>
            </button>
          ))}
        </div>
      )}

      {relationships.length === 0 && tables.length >= 2 && (
        <p className="text-xs text-muted-foreground text-center py-2">
          No detected relationships between tables yet.
        </p>
      )}
    </div>
  );
}
