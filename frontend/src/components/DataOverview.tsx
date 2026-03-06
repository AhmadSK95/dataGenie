"use client";

import { type DatasetDetail, type TableInfo } from "@/lib/api";
import { useAppStore } from "@/lib/store";
import { BarChart3, Database, AlertTriangle, Lightbulb, Columns3, Link2, Table2 } from "lucide-react";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";

interface DataOverviewProps {
  dataset: DatasetDetail;
  onAskQuestion?: (question: string) => void;
}

const TYPE_COLORS: Record<string, string> = {
  VARCHAR: "bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300",
  INTEGER: "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  BIGINT: "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  DOUBLE: "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  FLOAT: "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  BOOLEAN: "bg-purple-100 text-purple-700 dark:bg-purple-900 dark:text-purple-300",
  DATE: "bg-pink-100 text-pink-700 dark:bg-pink-900 dark:text-pink-300",
  TIMESTAMP: "bg-pink-100 text-pink-700 dark:bg-pink-900 dark:text-pink-300",
};

function getTypeColor(type: string) {
  const upper = type.toUpperCase();
  for (const [key, val] of Object.entries(TYPE_COLORS)) {
    if (upper.includes(key)) return val;
  }
  return "bg-secondary text-secondary-foreground";
}

export function DataOverview({ dataset, onAskQuestion }: DataOverviewProps) {
  const profile = dataset.profile;
  const semantic = dataset.semantic_model;
  const insights = dataset.insights;
  const { tables } = useAppStore();

  // Build a map of column descriptions for quick lookup
  const colDescMap = new Map(
    (semantic?.columns ?? []).map((c) => [c.column_name, c])
  );

  // Identify potential FK columns from relationships
  const fkColumns = new Set(
    (semantic?.relationships ?? [])
      .filter((r) => r.type === "potential_foreign_key")
      .flatMap((r) => [r.column_a, r.column_b])
  );

  return (
    <ScrollArea className="h-full">
      <div className="p-4 space-y-5 text-sm">
        {/* Workspace header */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-semibold font-[family-name:var(--font-heading)] text-base truncate">
              {dataset.name}
            </h3>
            {semantic?.domain && (
              <Badge variant="outline" className="text-[10px] shrink-0">
                {semantic.domain}
              </Badge>
            )}
          </div>
          {profile && (
            <div className="space-y-2">
              <div className="grid grid-cols-3 gap-2">
                <Stat label="Rows" value={profile.row_count.toLocaleString()} />
                <Stat label="Columns" value={profile.column_count.toString()} />
                <Stat label="Tables" value={(tables.length || profile.table_count || 1).toString()} />
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-muted-foreground">Quality</span>
                  <span className="font-medium">{profile.quality_score.toFixed(0)}/100</span>
                </div>
                <Progress value={profile.quality_score} className="h-1.5" />
              </div>
            </div>
          )}
        </section>

        {/* Tables section (if we have table data) */}
        {tables.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <Table2 size={14} /> Tables
            </h3>
            <Accordion type="multiple" className="space-y-1">
              {tables.map((table) => (
                <AccordionItem
                  key={table.view_name}
                  value={table.view_name}
                  className="border rounded-lg px-3 bg-card"
                >
                  <AccordionTrigger className="py-2 hover:no-underline">
                    <div className="flex items-center gap-2 text-left">
                      <Table2 size={14} className="text-primary shrink-0" />
                      <div className="min-w-0">
                        <span className="font-medium text-sm block truncate">
                          {table.display_name}
                        </span>
                        <span className="text-xs text-muted-foreground">
                          {table.row_count.toLocaleString()} rows &middot; {table.columns.length} cols
                        </span>
                      </div>
                    </div>
                  </AccordionTrigger>
                  <AccordionContent>
                    <div className="space-y-1.5 pb-1">
                      {table.columns.map((col, colIdx) => {
                        const desc = colDescMap.get(col.name);
                        const isFK = fkColumns.has(col.name);
                        return (
                          <div key={`${table.view_name}-${col.name}-${colIdx}`} className="flex items-start gap-2 py-1">
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-1.5">
                                <span className="font-mono text-xs truncate">{col.name}</span>
                                {isFK && (
                                  <Link2 size={10} className="text-primary shrink-0" />
                                )}
                              </div>
                              {desc && (
                                <p className="text-xs text-muted-foreground mt-0.5 line-clamp-1">
                                  {desc.description}
                                </p>
                              )}
                            </div>
                            <Badge
                              variant="secondary"
                              className={`text-[9px] shrink-0 ${getTypeColor(col.type)}`}
                            >
                              {col.type}
                            </Badge>
                          </div>
                        );
                      })}
                    </div>
                  </AccordionContent>
                </AccordionItem>
              ))}
            </Accordion>
          </section>
        )}

        {/* Flat column list fallback (no tables available) */}
        {tables.length === 0 && semantic && semantic.columns.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <Columns3 size={14} /> Columns
            </h3>
            <div className="space-y-1.5">
              {semantic.columns.map((col, idx) => (
                <div key={`${col.column_name}-${idx}`} className="p-2 rounded-lg bg-card border">
                  <div className="flex justify-between items-center">
                    <span className="font-medium font-mono text-xs">{col.column_name}</span>
                    <Badge variant="secondary" className="text-[9px]">
                      {col.semantic_type}
                    </Badge>
                  </div>
                  <p className="text-muted-foreground text-xs mt-1">{col.description}</p>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Relationships */}
        {semantic && semantic.relationships.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <Link2 size={14} /> Relationships
            </h3>
            <div className="space-y-1.5">
              {semantic.relationships.map((rel, i) => (
                <button
                  key={`${rel.column_a}-${rel.column_b}-${i}`}
                  onClick={() => {
                    if (onAskQuestion) {
                      onAskQuestion(
                        `How are ${rel.column_a} and ${rel.column_b} related? Show me a cross-table analysis.`
                      );
                    }
                  }}
                  className="w-full text-left p-2 rounded-lg bg-card border hover:border-primary/50 transition-colors"
                >
                  <div className="flex items-center gap-2 text-xs">
                    <Badge variant="outline" className="text-[9px] font-mono">
                      {rel.column_a}
                    </Badge>
                    <span className="text-muted-foreground">&harr;</span>
                    <Badge variant="outline" className="text-[9px] font-mono">
                      {rel.column_b}
                    </Badge>
                  </div>
                  <p className="text-xs text-muted-foreground mt-1">{rel.description}</p>
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Insights */}
        {insights && insights.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <Lightbulb size={14} /> Key Insights
            </h3>
            <div className="space-y-2">
              {insights.slice(0, 5).map((insight, i) => (
                <Card
                  key={`insight-${insight.title}-${i}`}
                  className="p-3 cursor-pointer hover:border-primary/50 transition-colors"
                  onClick={() => {
                    if (onAskQuestion && insight.suggested_question) {
                      onAskQuestion(insight.suggested_question);
                    }
                  }}
                >
                  <div className="flex items-start gap-2">
                    <div className="flex-1 min-w-0">
                      <p className="font-medium text-xs">{insight.title}</p>
                      <p className="text-muted-foreground text-xs mt-1 line-clamp-2">
                        {insight.description}
                      </p>
                    </div>
                    <Badge variant="secondary" className="text-[9px] shrink-0">
                      {insight.category}
                    </Badge>
                  </div>
                </Card>
              ))}
            </div>
          </section>
        )}

        {/* Quality Issues */}
        {profile && profile.quality_issues.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <AlertTriangle size={14} /> Quality Alerts
            </h3>
            <div className="space-y-1.5">
              {profile.quality_issues.slice(0, 5).map((issue, i) => (
                <div key={`quality-${issue.column_name}-${i}`} className="flex items-start gap-2 p-2 rounded-lg bg-card border">
                  <Badge
                    variant={
                      issue.severity === "critical"
                        ? "destructive"
                        : issue.severity === "warning"
                          ? "outline"
                          : "secondary"
                    }
                    className="text-[9px] shrink-0 mt-0.5"
                  >
                    {issue.severity}
                  </Badge>
                  <div className="min-w-0">
                    <span className="font-mono text-xs font-medium">{issue.column_name}</span>
                    <p className="text-xs text-muted-foreground">{issue.description}</p>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Correlations */}
        {profile && profile.correlations.length > 0 && (
          <section>
            <h3 className="flex items-center gap-2 font-semibold text-xs uppercase tracking-wide text-muted-foreground mb-2">
              <BarChart3 size={14} /> Correlations
            </h3>
            <div className="space-y-1">
              {profile.correlations.map((corr, i) => (
                <div key={`corr-${corr.column_a}-${corr.column_b}-${i}`} className="text-xs flex justify-between items-center p-2 rounded-lg bg-card border">
                  <span className="font-mono">
                    {corr.column_a} &harr; {corr.column_b}
                  </span>
                  <Badge
                    variant={corr.strength === "strong" ? "default" : "secondary"}
                    className="text-[9px]"
                  >
                    r={corr.pearson}
                  </Badge>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </ScrollArea>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="p-2 rounded-lg bg-card border text-center">
      <p className="text-[10px] text-muted-foreground uppercase">{label}</p>
      <p className="font-semibold text-sm">{value}</p>
    </div>
  );
}
