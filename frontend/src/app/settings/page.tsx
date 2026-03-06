"use client";

import { useState, useEffect } from "react";
import { Header } from "@/components/Header";
import {
  getLLMConfig,
  updateLLMConfig,
  testLLMConnection,
  type LLMConfig,
  type LLMTestResult,
} from "@/lib/api";
import { CheckCircle, XCircle, Loader2 } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";

export default function SettingsPage() {
  const [config, setConfig] = useState<LLMConfig>({
    active_provider: "claude",
    claude_model: "claude-sonnet-4-6",
    openai_model: "gpt-4o",
    ollama_model: "llama3.1",
    ollama_base_url: "http://localhost:11434",
  });
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, LLMTestResult>>({});

  useEffect(() => {
    getLLMConfig()
      .then(setConfig)
      .catch(() => {});
  }, []);

  async function handleSave() {
    setSaving(true);
    try {
      await updateLLMConfig(config);
      toast.success("Settings saved");
    } catch {
      toast.error("Failed to save settings");
    } finally {
      setSaving(false);
    }
  }

  async function handleTest(provider: string) {
    setTesting(provider);
    try {
      const result = await testLLMConnection(provider);
      setTestResults((prev) => ({ ...prev, [provider]: result }));
      if (result.success) {
        toast.success(`${provider} connected`, {
          description: result.latency_ms ? `${result.latency_ms.toFixed(0)}ms latency` : undefined,
        });
      } else {
        toast.error(`${provider} failed`, { description: result.error ?? undefined });
      }
    } finally {
      setTesting(null);
    }
  }

  return (
    <div className="flex flex-col h-screen">
      <Header />
      <main className="flex-1 overflow-y-auto p-8">
        <div className="max-w-2xl mx-auto space-y-8">
          <div>
            <h1 className="text-2xl font-bold font-[family-name:var(--font-heading)]">Settings</h1>
            <p className="text-sm text-muted-foreground mt-1">Configure your LLM providers and preferences</p>
          </div>

          {/* Active Provider */}
          <Card className="p-6 space-y-4">
            <h2 className="text-lg font-semibold font-[family-name:var(--font-heading)]">Active Provider</h2>
            <div className="flex gap-2">
              {(["claude", "openai", "ollama"] as const).map((provider) => (
                <Button
                  key={provider}
                  variant={config.active_provider === provider ? "default" : "outline"}
                  size="sm"
                  onClick={() => setConfig({ ...config, active_provider: provider })}
                >
                  {provider === "claude"
                    ? "Claude"
                    : provider === "openai"
                      ? "OpenAI"
                      : "Ollama (Local)"}
                </Button>
              ))}
            </div>
          </Card>

          {/* Provider Tabs */}
          <Tabs defaultValue="claude">
            <TabsList className="w-full">
              <TabsTrigger value="claude" className="flex-1">Claude</TabsTrigger>
              <TabsTrigger value="openai" className="flex-1">OpenAI</TabsTrigger>
              <TabsTrigger value="ollama" className="flex-1">Ollama</TabsTrigger>
            </TabsList>

            {(["claude", "openai", "ollama"] as const).map((provider) => (
              <TabsContent key={provider} value={provider}>
                <Card className="p-6 space-y-4">
                  <div className="flex justify-between items-center">
                    <h3 className="font-medium capitalize">
                      {provider === "ollama" ? "Ollama (Local)" : provider}
                    </h3>
                    <div className="flex items-center gap-2">
                      {testResults[provider] && (
                        testResults[provider].success ? (
                          <Badge variant="default" className="gap-1 text-xs">
                            <CheckCircle size={12} /> Connected
                            {testResults[provider].latency_ms && (
                              <> ({testResults[provider].latency_ms!.toFixed(0)}ms)</>
                            )}
                          </Badge>
                        ) : (
                          <Badge variant="destructive" className="gap-1 text-xs">
                            <XCircle size={12} /> {testResults[provider].error}
                          </Badge>
                        )
                      )}
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => handleTest(provider)}
                        disabled={testing === provider}
                      >
                        {testing === provider ? (
                          <Loader2 size={14} className="animate-spin" />
                        ) : (
                          "Test"
                        )}
                      </Button>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <div className="space-y-2">
                      <label className="text-sm text-muted-foreground">Model</label>
                      <Input
                        value={
                          provider === "claude"
                            ? config.claude_model
                            : provider === "openai"
                              ? config.openai_model
                              : config.ollama_model
                        }
                        onChange={(e) => {
                          const key =
                            provider === "claude"
                              ? "claude_model"
                              : provider === "openai"
                                ? "openai_model"
                                : "ollama_model";
                          setConfig({ ...config, [key]: e.target.value });
                        }}
                      />
                    </div>

                    {provider === "ollama" && (
                      <div className="space-y-2">
                        <label className="text-sm text-muted-foreground">Base URL</label>
                        <Input
                          value={config.ollama_base_url}
                          onChange={(e) =>
                            setConfig({ ...config, ollama_base_url: e.target.value })
                          }
                        />
                      </div>
                    )}
                  </div>
                </Card>
              </TabsContent>
            ))}
          </Tabs>

          <Button onClick={handleSave} disabled={saving} className="w-full sm:w-auto">
            {saving ? (
              <>
                <Loader2 size={16} className="animate-spin mr-2" />
                Saving...
              </>
            ) : (
              "Save Settings"
            )}
          </Button>
        </div>
      </main>
    </div>
  );
}
