"use client";

import { useState } from "react";
import { useAppStore } from "@/lib/store";
import { updateLLMConfig } from "@/lib/api";
import type { LLMConfig } from "@/lib/api";
import { ArrowLeft, Moon, Sun, Settings, ChevronDown, Check } from "lucide-react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { Badge } from "@/components/ui/badge";

interface HeaderProps {
  datasetName?: string;
  activeTableName?: string;
  onBack?: () => void;
}

const PROVIDER_OPTIONS: { value: LLMConfig["active_provider"]; label: string; description: string }[] = [
  { value: "claude", label: "Claude", description: "Anthropic" },
  { value: "openai", label: "OpenAI", description: "GPT models" },
  { value: "ollama", label: "Ollama", description: "Local models" },
];

function getModelDisplayName(config: LLMConfig): string {
  switch (config.active_provider) {
    case "claude":
      return config.claude_model || "Claude";
    case "openai":
      return config.openai_model || "OpenAI";
    case "ollama":
      return config.ollama_model || "Ollama";
    default:
      return "Unknown";
  }
}

export function Header({ datasetName, activeTableName, onBack }: HeaderProps) {
  const { theme, toggleTheme, llmConfig, setLlmConfig } = useAppStore();
  const [switching, setSwitching] = useState(false);

  async function handleProviderSwitch(provider: LLMConfig["active_provider"]) {
    if (!llmConfig || provider === llmConfig.active_provider) return;

    setSwitching(true);
    try {
      const updated = await updateLLMConfig({ ...llmConfig, active_provider: provider });
      setLlmConfig(updated);
    } catch {
      // Silently fail
    } finally {
      setSwitching(false);
    }
  }

  return (
    <header className="h-14 border-b border-border bg-background flex items-center px-4 shrink-0">
      <div className="flex items-center gap-3 flex-1 min-w-0">
        {onBack && (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="ghost" size="icon" className="h-8 w-8" onClick={onBack}>
                <ArrowLeft size={18} />
              </Button>
            </TooltipTrigger>
            <TooltipContent>Back to datasets</TooltipContent>
          </Tooltip>
        )}
        <span className="font-semibold text-lg font-[family-name:var(--font-heading)]">dataGenie</span>
        {datasetName && (
          <div className="flex items-center gap-2 min-w-0 text-sm">
            <span className="text-muted-foreground">/</span>
            <span className="text-muted-foreground truncate">{datasetName}</span>
            {activeTableName && (
              <>
                <span className="text-muted-foreground">/</span>
                <Badge variant="secondary" className="text-xs font-mono">
                  {activeTableName}
                </Badge>
              </>
            )}
          </div>
        )}
      </div>

      <div className="flex items-center gap-1">
        {/* LLM Provider Pill */}
        {llmConfig && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs rounded-full px-3" disabled={switching}>
                <span className="w-2 h-2 rounded-full bg-emerald-500 shrink-0" />
                <span className="truncate max-w-[120px]">{getModelDisplayName(llmConfig)}</span>
                <ChevronDown size={12} />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-52">
              {PROVIDER_OPTIONS.map((opt) => (
                <DropdownMenuItem
                  key={opt.value}
                  onClick={() => handleProviderSwitch(opt.value)}
                  className="flex items-center justify-between"
                >
                  <div>
                    <div className="font-medium">{opt.label}</div>
                    <div className="text-xs text-muted-foreground">{opt.description}</div>
                  </div>
                  {llmConfig.active_provider === opt.value && (
                    <Check size={14} className="text-primary" />
                  )}
                </DropdownMenuItem>
              ))}
              <DropdownMenuSeparator />
              <DropdownMenuItem asChild>
                <Link href="/settings" className="w-full text-muted-foreground">
                  Full settings...
                </Link>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        )}

        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="icon" className="h-8 w-8" asChild>
              <Link href="/settings">
                <Settings size={18} />
              </Link>
            </Button>
          </TooltipTrigger>
          <TooltipContent>Settings</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="icon" className="h-8 w-8" onClick={toggleTheme}>
              {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{theme === "light" ? "Dark mode" : "Light mode"}</TooltipContent>
        </Tooltip>
      </div>
    </header>
  );
}
