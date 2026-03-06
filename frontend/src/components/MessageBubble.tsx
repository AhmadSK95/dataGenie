"use client";

import { useState } from "react";
import dynamic from "next/dynamic";
import ReactMarkdown from "react-markdown";
import {
  Shield,
  Code,
  Eye,
  Copy,
  Check,
} from "lucide-react";
import type { ChatMessage } from "@/lib/api";
import { ExportButtons } from "./ExportButtons";
import { AgentStepViewer } from "./AgentStepViewer";
import { PredictivePanel } from "./PredictivePanel";
import { PaginatedDataTable } from "./PaginatedDataTable";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Progress } from "@/components/ui/progress";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

interface MessageBubbleProps {
  message: ChatMessage;
  onFollowUp: (question: string) => void;
}

export function MessageBubble({ message, onFollowUp }: MessageBubbleProps) {
  const [showSql, setShowSql] = useState(false);
  const [copied, setCopied] = useState(false);
  const [accordionValue, setAccordionValue] = useState<string>("");
  const [expanded, setExpanded] = useState(false);

  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[70%] px-4 py-3 rounded-2xl rounded-br-md bg-primary text-primary-foreground text-sm">
          {message.content}
        </div>
      </div>
    );
  }

  const confidence = message.confidence;
  const reasoning = message.reasoning;
  const chart = message.chart;

  function confidenceColor(score: number) {
    if (score >= 75) return "confidence-high";
    if (score >= 50) return "confidence-medium";
    return "confidence-low";
  }

  async function copyToClipboard(text: string) {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  function buildFallbackTraces(c: NonNullable<typeof chart>): Record<string, unknown>[] {
    const CHART_TYPE_MAP: Record<string, string> = {
      bar: "bar",
      line: "scatter",
      scatter: "scatter",
      histogram: "histogram",
      pie: "pie",
      box: "box",
      heatmap: "heatmap",
    };
    const plotlyType = CHART_TYPE_MAP[c.chart_type] ?? "bar";
    const base: Record<string, unknown> = { type: plotlyType };

    if (c.chart_type === "pie") {
      base.labels = c.x_column ? c.data.map((r) => r[c.x_column!]) : [];
      base.values = c.y_column ? c.data.map((r) => r[c.y_column!]) : [];
      base.textinfo = "label+percent";
    } else if (c.chart_type === "line") {
      base.mode = "lines+markers";
      base.x = c.x_column ? c.data.map((r) => r[c.x_column!]) : undefined;
      base.y = c.y_column ? c.data.map((r) => r[c.y_column!]) : undefined;
    } else if (c.chart_type === "scatter") {
      base.mode = "markers";
      base.x = c.x_column ? c.data.map((r) => r[c.x_column!]) : undefined;
      base.y = c.y_column ? c.data.map((r) => r[c.y_column!]) : undefined;
    } else if (c.chart_type === "histogram") {
      base.x = c.x_column ? c.data.map((r) => r[c.x_column!]) : undefined;
    } else if (c.chart_type === "box") {
      base.y = c.y_column ? c.data.map((r) => r[c.y_column!]) : undefined;
    } else {
      base.x = c.x_column ? c.data.map((r) => r[c.x_column!]) : undefined;
      base.y = c.y_column ? c.data.map((r) => r[c.y_column!]) : undefined;
    }

    if (!["pie", "histogram", "box"].includes(c.chart_type)) {
      base.marker = { color: "oklch(0.55 0.18 195)" };
    }

    return [base];
  }

  return (
    <div className="space-y-3 max-w-[85%]">
      {/* Main content */}
      <Card className="px-4 py-3 text-sm">
        <ReactMarkdown
          components={{
            p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
            strong: ({ children }) => (
              <strong className="font-semibold">{children}</strong>
            ),
            ul: ({ children }) => (
              <ul className="list-disc ml-4 mb-2">{children}</ul>
            ),
            li: ({ children }) => <li className="mb-1">{children}</li>,
          }}
        >
          {message.content.length > 2000 && !expanded
            ? message.content.slice(0, 2000) + "..."
            : message.content}
        </ReactMarkdown>
        {message.content.length > 2000 && (
          <button
            onClick={() => setExpanded(!expanded)}
            className="text-xs text-primary hover:underline mt-1"
          >
            {expanded ? "Show less" : "Show more"}
          </button>
        )}
      </Card>

      {/* Primary chart — use plotly_spec when available, fallback to ChartSpec */}
      {(message.plotly_spec || (chart && chart.data && chart.data.length > 0)) && (
        <Card className="overflow-hidden p-2">
          <div className="flex items-center gap-2 px-2 pb-1">
            <Badge variant="secondary" className="text-[9px]">
              {chart?.chart_type ?? "chart"}
            </Badge>
          </div>
          <Plot
            data={
              (message.plotly_spec?.data as Record<string, unknown>[]) ??
              buildFallbackTraces(chart!)
            }
            layout={{
              ...((message.plotly_spec?.layout as Record<string, unknown>) ?? {}),
              title: message.plotly_spec?.layout
                ? ((message.plotly_spec.layout as Record<string, unknown>).title as Record<string, unknown>)
                : { text: chart?.title ?? "" },
              autosize: true,
              height: 350,
              margin: { l: 50, r: 30, t: 40, b: 50 },
              font: { size: 12, family: "IBM Plex Sans, system-ui, sans-serif" },
            }}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%" }}
          />
        </Card>
      )}

      {/* Additional charts from specialist agents */}
      {message.additional_charts?.map((chartSpec, i) => (
        <Card key={`chart-${i}`} className="overflow-hidden p-2">
          <Plot
            data={(chartSpec.data ?? []) as Record<string, unknown>[]}
            layout={{
              ...((chartSpec.layout ?? {}) as Record<string, unknown>),
              autosize: true,
              height: 300,
              margin: { l: 50, r: 30, t: 40, b: 50 },
              font: { size: 12, family: "IBM Plex Sans, system-ui, sans-serif" },
            }}
            config={{ responsive: true, displayModeBar: false }}
            style={{ width: "100%" }}
          />
        </Card>
      ))}

      {/* Result table */}
      {message.result_table && message.result_table.length > 0 && (
        <Card className="p-3">
          <PaginatedDataTable
            data={message.result_table}
            pageSize={10}
            maxHeight="400px"
            searchable={message.result_table.length > 20}
            columnToggle={Object.keys(message.result_table[0] ?? {}).length > 8}
          />
        </Card>
      )}

      {/* Confidence + controls bar */}
      {(confidence || reasoning) && (
        <div className="flex items-center gap-3 text-xs">
          {confidence && (
            <span className={`flex items-center gap-1 ${confidenceColor(confidence.overall)}`}>
              <Shield size={12} />
              {confidence.overall.toFixed(0)}% confident
            </span>
          )}

          {confidence && (
            <div className="w-16">
              <Progress value={confidence.overall} className="h-1" />
            </div>
          )}

          {reasoning && (
            <Button
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs text-muted-foreground"
              onClick={() => setAccordionValue(accordionValue ? "" : "explanation")}
            >
              <Eye size={12} className="mr-1" />
              Explain
            </Button>
          )}

          {reasoning?.sql_query && (
            <Button
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs text-muted-foreground"
              onClick={() => setShowSql(!showSql)}
            >
              <Code size={12} className="mr-1" />
              SQL
            </Button>
          )}

          <ExportButtons message={message} />

          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 ml-auto text-muted-foreground"
            onClick={() => copyToClipboard(message.content)}
          >
            {copied ? <Check size={12} /> : <Copy size={12} />}
          </Button>
        </div>
      )}

      {/* Explanation panel */}
      {reasoning && (
        <Accordion type="single" collapsible value={accordionValue} onValueChange={setAccordionValue}>
          <AccordionItem value="explanation" className="border rounded-lg">
            <AccordionTrigger className="px-4 py-2 text-sm hover:no-underline">
              How I arrived at this answer
            </AccordionTrigger>
            <AccordionContent className="px-4 pb-4 space-y-3 text-xs">
              <div>
                <p className="font-medium text-muted-foreground">Question Interpretation</p>
                <p>{reasoning.question_interpretation}</p>
              </div>

              {reasoning.data_selected.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Data Selected</p>
                  {reasoning.data_selected.map((col, i) => (
                    <p key={`data-sel-${col.name}-${i}`}>
                      <code className="bg-muted px-1 rounded text-xs font-mono">{col.name}</code>{" "}
                      &mdash; {col.reason}
                    </p>
                  ))}
                </div>
              )}

              <div>
                <p className="font-medium text-muted-foreground">Method</p>
                <p>
                  <strong>{reasoning.method_chosen}</strong>: {reasoning.method_justification}
                </p>
              </div>

              <div>
                <p className="font-medium text-muted-foreground">Computation</p>
                <p>{reasoning.computation_description}</p>
              </div>

              {reasoning.assumptions.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Assumptions</p>
                  <ul className="list-disc ml-4">
                    {reasoning.assumptions.map((a, i) => (
                      <li key={`assumption-${i}`}>{a}</li>
                    ))}
                  </ul>
                </div>
              )}

              {reasoning.limitations.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Limitations</p>
                  <ul className="list-disc ml-4">
                    {reasoning.limitations.map((l, i) => (
                      <li key={`limitation-${i}`}>{l}</li>
                    ))}
                  </ul>
                </div>
              )}

              {confidence && (
                <div>
                  <p className="font-medium text-muted-foreground">Confidence Breakdown</p>
                  <p>{confidence.explanation}</p>
                  <div className="flex gap-4 mt-1">
                    <span>Data quality: {(confidence.data_quality_factor * 100).toFixed(0)}%</span>
                    <span>Method fit: {(confidence.method_fit_factor * 100).toFixed(0)}%</span>
                    <span>Sample size: {(confidence.sample_size_factor * 100).toFixed(0)}%</span>
                  </div>
                </div>
              )}

              {/* Agent Steps section */}
              {reasoning.agent_steps && reasoning.agent_steps.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Agent Steps ({reasoning.agent_steps.length})</p>
                  <div className="space-y-1 mt-1 max-h-48 overflow-y-auto">
                    {reasoning.agent_steps.map((step, i) => (
                      <div key={`agent-step-${i}`} className="flex gap-2">
                        <Badge variant="outline" className="text-[9px] h-4 min-w-[24px] justify-center">{step.step_number}</Badge>
                        <span className="text-xs">{step.thought}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Specialist Reports section */}
              {reasoning.specialist_reports && reasoning.specialist_reports.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Specialist Reports</p>
                  {reasoning.specialist_reports.map((report, i) => (
                    <div key={`specialist-${i}`} className="mt-1">
                      <Badge variant="secondary" className="text-[9px] mb-1">{report.specialist}</Badge>
                      <p className="text-xs ml-2">{report.findings}</p>
                    </div>
                  ))}
                </div>
              )}

              {/* Data Quality Notes */}
              {reasoning.data_quality_notes && reasoning.data_quality_notes.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Data Quality Notes</p>
                  <ul className="list-disc ml-4">
                    {reasoning.data_quality_notes.map((note, i) => (
                      <li key={`dq-${i}`}>{note}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Statistical Findings */}
              {reasoning.statistical_findings && reasoning.statistical_findings.length > 0 && (
                <div>
                  <p className="font-medium text-muted-foreground">Statistical Findings</p>
                  <ul className="list-disc ml-4">
                    {reasoning.statistical_findings.map((finding, i) => (
                      <li key={`stat-${i}`}>{finding}</li>
                    ))}
                  </ul>
                </div>
              )}
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      )}

      {/* Agent step viewer (for legacy agentic_react method) */}
      {reasoning && reasoning.method_chosen === "agentic_react" && (
        <AgentStepViewer reasoning={reasoning} />
      )}

      {/* Predictive panel */}
      <PredictivePanel message={message} />

      {/* SQL view */}
      {showSql && reasoning?.sql_query && (
        <Card className="p-3 bg-muted">
          <div className="flex items-center justify-between mb-2">
            <Badge variant="secondary" className="text-[9px]">SQL</Badge>
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={() => copyToClipboard(reasoning.sql_query!)}
            >
              <Copy size={12} />
            </Button>
          </div>
          <pre className="text-xs font-mono overflow-x-auto whitespace-pre-wrap">
            {reasoning.sql_query}
          </pre>
        </Card>
      )}

      {/* Follow-up questions */}
      {message.follow_up_questions.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {message.follow_up_questions.map((q, i) => (
            <Badge
              key={`followup-${i}`}
              variant="outline"
              className="cursor-pointer hover:bg-accent/50 transition-colors text-xs py-1.5 px-3"
              onClick={() => onFollowUp(q)}
            >
              {q}
            </Badge>
          ))}
        </div>
      )}
    </div>
  );
}
