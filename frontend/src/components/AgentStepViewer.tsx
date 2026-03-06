"use client";

import { Zap } from "lucide-react";
import type { ReasoningTrace } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { useState } from "react";

interface AgentStepViewerProps {
  reasoning: ReasoningTrace;
}

interface ParsedStep {
  number: number;
  content: string;
}

function parseSteps(description: string): ParsedStep[] {
  const lines = description.split("\n").filter((l) => l.trim());
  const steps: ParsedStep[] = [];
  const stepPattern = /^Step\s+(\d+):\s*(.+)/i;

  for (const line of lines) {
    const match = line.match(stepPattern);
    if (match) {
      steps.push({ number: parseInt(match[1], 10), content: match[2] });
    }
  }

  return steps;
}

export function AgentStepViewer({ reasoning }: AgentStepViewerProps) {
  const [open, setOpen] = useState(false);
  const steps = parseSteps(reasoning.computation_description);

  if (steps.length === 0) return null;

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="rounded-lg border overflow-hidden text-xs">
      <CollapsibleTrigger className="w-full flex items-center gap-2 px-3 py-2 bg-muted hover:bg-muted/80 transition-colors">
        <Zap size={12} className="text-primary" />
        <span className="font-medium">{steps.length}-step analysis</span>
        <Badge variant="secondary" className="text-[9px] ml-auto">
          {open ? "Hide" : "Show"}
        </Badge>
      </CollapsibleTrigger>

      <CollapsibleContent>
        <div className="p-3 space-y-2 bg-card">
          {steps.map((step) => (
            <div key={step.number} className="flex gap-3">
              <div className="flex flex-col items-center">
                <Badge className="w-5 h-5 rounded-full flex items-center justify-center text-[10px] p-0">
                  {step.number}
                </Badge>
                {step.number < steps.length && (
                  <div className="w-px flex-1 bg-border mt-1" />
                )}
              </div>
              <p className="text-foreground pb-2">{step.content}</p>
            </div>
          ))}
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
