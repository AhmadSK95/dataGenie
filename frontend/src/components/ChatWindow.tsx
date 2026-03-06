"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import { Send } from "lucide-react";
import { useAppStore } from "@/lib/store";
import { sendMessage } from "@/lib/api";
import { MessageBubble } from "@/components/MessageBubble";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";

export function ChatWindow() {
  const {
    activeSession,
    messages,
    addMessage,
    isSending,
    setIsSending,
    activeDataset,
    tables,
  } = useAppStore();
  const [input, setInput] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const isNearBottomRef = useRef(true);

  const handleScroll = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    isNearBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 100;
  }, []);

  useEffect(() => {
    if (isNearBottomRef.current) {
      messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  async function handleSend() {
    if (!input.trim() || !activeSession || isSending) return;

    const content = input.trim();
    setInput("");
    setIsSending(true);

    addMessage({
      id: `temp-${Date.now()}`,
      role: "user",
      content,
      chart: null,
      plotly_spec: null,
      additional_charts: [],
      result_table: null,
      confidence: null,
      reasoning: null,
      follow_up_questions: [],
      created_at: new Date().toISOString(),
    });

    try {
      const response = await sendMessage(activeSession.id, content);
      addMessage(response);
    } catch (e) {
      addMessage({
        id: `error-${Date.now()}`,
        role: "assistant",
        content: `Error: ${e instanceof Error ? e.message : "Something went wrong"}`,
        chart: null,
        plotly_spec: null,
        additional_charts: [],
        result_table: null,
        confidence: null,
        reasoning: null,
        follow_up_questions: [],
        created_at: new Date().toISOString(),
      });
    } finally {
      setIsSending(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  function handleFollowUp(question: string) {
    setInput(question);
    inputRef.current?.focus();
  }

  const suggestedQuestions =
    activeDataset?.insights
      ?.filter((i) => i.suggested_question)
      .map((i) => i.suggested_question)
      .slice(0, 4) || [];

  return (
    <div className="flex flex-col h-full">
      {/* Messages area */}
      <div ref={scrollContainerRef} onScroll={handleScroll} className="flex-1 min-h-0 overflow-y-auto">
        <div className="p-4 space-y-4">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center min-h-[60vh] text-center space-y-6">
              <div className="space-y-2 animate-fade-in">
                <p className="text-xl font-semibold font-[family-name:var(--font-heading)]">
                  Ask anything about your data
                </p>
                <p className="text-muted-foreground">
                  I understand your dataset and can answer questions, create charts, and explain my reasoning.
                </p>
              </div>
              {suggestedQuestions.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-lg animate-slide-up">
                  {suggestedQuestions.map((q, i) => (
                    <Button
                      key={i}
                      variant="outline"
                      className="h-auto py-3 px-4 text-sm text-left whitespace-normal justify-start"
                      onClick={() => handleFollowUp(q)}
                    >
                      {q}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} className="animate-slide-up">
              <MessageBubble message={msg} onFollowUp={handleFollowUp} />
            </div>
          ))}

          {isSending && (
            <div className="flex items-center gap-3 text-muted-foreground text-sm py-2">
              <div className="flex gap-1">
                <span className="typing-dot" />
                <span className="typing-dot" />
                <span className="typing-dot" />
              </div>
              Analyzing...
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input area */}
      <div className="border-t border-border p-4 bg-background">
        {/* Table context indicator */}
        {tables.length > 0 && (
          <div className="flex items-center gap-1.5 mb-2 text-xs text-muted-foreground">
            <span>Asking about:</span>
            {tables.slice(0, 3).map((t) => (
              <Badge key={t.view_name} variant="secondary" className="text-[10px] font-mono">
                {t.display_name}
              </Badge>
            ))}
            {tables.length > 3 && (
              <span>+{tables.length - 3} more</span>
            )}
          </div>
        )}

        <div className="flex gap-2 items-end max-w-3xl mx-auto">
          <Textarea
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question about your data..."
            rows={1}
            className="min-h-[44px] max-h-[120px] resize-none text-sm"
            onInput={(e) => {
              const target = e.target as HTMLTextAreaElement;
              target.style.height = "auto";
              target.style.height = Math.min(target.scrollHeight, 120) + "px";
            }}
          />
          <Button
            size="icon"
            onClick={handleSend}
            disabled={!input.trim() || isSending}
          >
            <Send size={18} />
          </Button>
        </div>
      </div>
    </div>
  );
}
