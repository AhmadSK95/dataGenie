"use client";

import { useState } from "react";
import dynamic from "next/dynamic";
import type { ChatMessage } from "@/lib/api";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

interface PredictivePanelProps {
  message: ChatMessage;
}

export function PredictivePanel({ message }: PredictivePanelProps) {
  const [periods, setPeriods] = useState(5);
  const chart = message.chart;

  if (!chart || chart.chart_type !== "line" || !chart.data || chart.data.length === 0) {
    return null;
  }

  const isForecast =
    message.reasoning?.method_chosen?.includes("arima") ||
    message.reasoning?.method_chosen?.includes("forecast") ||
    message.reasoning?.computation_description?.toLowerCase().includes("forecast");

  if (!isForecast) return null;

  const xCol = chart.x_column;
  const yCol = chart.y_column;
  if (!xCol || !yCol) return null;

  const xValues = chart.data.map((r) => r[xCol]);
  const yValues = chart.data.map((r) => r[yCol] as number);

  const actualCount = Math.max(0, yValues.length - periods);
  const actualX = xValues.slice(0, actualCount);
  const actualY = yValues.slice(0, actualCount);
  const predictedX = xValues.slice(actualCount);
  const predictedY = yValues.slice(actualCount);

  const tealColor = "oklch(0.55 0.18 195)";
  const amberColor = "oklch(0.75 0.18 75)";

  const traces: Record<string, unknown>[] = [
    {
      x: actualX,
      y: actualY,
      type: "scatter",
      mode: "lines+markers",
      name: "Actual",
      line: { color: tealColor },
      marker: { size: 4 },
    },
    {
      x: predictedX,
      y: predictedY,
      type: "scatter",
      mode: "lines+markers",
      name: "Predicted",
      line: { color: amberColor, dash: "dash" },
      marker: { size: 4 },
    },
  ];

  if (predictedX.length > 0 && predictedY.length > 0) {
    const upperBand = predictedY.map((v) => (v as number) * 1.1);
    const lowerBand = predictedY.map((v) => (v as number) * 0.9);

    traces.push({
      x: [...predictedX, ...[...predictedX].reverse()],
      y: [...upperBand, ...[...lowerBand].reverse()],
      fill: "toself",
      fillcolor: "rgba(245, 158, 11, 0.1)",
      line: { color: "transparent" },
      type: "scatter",
      name: "Confidence Band",
      showlegend: true,
    });
  }

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center gap-2 px-4 pt-3">
        <Badge variant="secondary" className="text-[9px]">forecast</Badge>
      </div>
      <div className="p-2">
        <Plot
          data={traces}
          layout={{
            title: { text: chart.title || "Forecast" },
            autosize: true,
            height: 350,
            margin: { l: 50, r: 30, t: 40, b: 50 },
            font: { size: 12, family: "IBM Plex Sans, system-ui, sans-serif" },
            legend: { orientation: "h", y: -0.2 },
          }}
          config={{ responsive: true, displayModeBar: false }}
          style={{ width: "100%" }}
        />
      </div>

      <div className="px-4 py-3 border-t bg-muted">
        <div className="flex items-center gap-4">
          <label className="text-xs font-medium text-muted-foreground">
            Forecast periods
          </label>
          <input
            type="range"
            min={1}
            max={20}
            value={periods}
            onChange={(e) => setPeriods(parseInt(e.target.value, 10))}
            className="flex-1 accent-primary"
          />
          <span className="text-xs font-mono w-6 text-center">{periods}</span>
        </div>
      </div>
    </Card>
  );
}
