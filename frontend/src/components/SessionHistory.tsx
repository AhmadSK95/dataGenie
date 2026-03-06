"use client";

import { useEffect, useState } from "react";
import { MessageSquare, Plus, ChevronDown, ChevronUp } from "lucide-react";
import { useAppStore } from "@/lib/store";
import { listSessions, getSession, createSession } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";

interface SessionHistoryProps {
  datasetId: string;
}

function relativeTime(dateStr: string): string {
  const date = new Date(dateStr);
  const now = new Date();
  const diffMs = now.getTime() - date.getTime();
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay}d ago`;
}

export function SessionHistory({ datasetId }: SessionHistoryProps) {
  const [expanded, setExpanded] = useState(false);
  const { activeSession, setActiveSession, setMessages, sessions, setSessions } = useAppStore();

  useEffect(() => {
    loadSessions();
  }, [datasetId]);

  async function loadSessions() {
    try {
      const result = await listSessions(datasetId);
      setSessions(result);
    } catch {
      // Sessions may not be available
    }
  }

  async function handleSelectSession(sessionId: string) {
    try {
      const detail = await getSession(sessionId);
      setActiveSession({
        id: detail.id,
        dataset_id: detail.dataset_id,
        title: detail.title,
        message_count: detail.messages.length,
        created_at: detail.created_at,
        updated_at: detail.updated_at,
      });
      setMessages(detail.messages);
    } catch {
      // Failed to load session
    }
  }

  async function handleNewChat() {
    try {
      const session = await createSession(datasetId);
      setActiveSession(session);
      setMessages([]);
      await loadSessions();
    } catch {
      // Failed to create session
    }
  }

  return (
    <Collapsible open={expanded} onOpenChange={setExpanded} className="border-b border-border">
      <CollapsibleTrigger className="w-full flex items-center justify-between px-4 py-3 text-sm hover:bg-accent/50 transition-colors">
        <span className="font-medium text-muted-foreground">Chat History</span>
        {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
      </CollapsibleTrigger>

      <CollapsibleContent>
        <div className="px-2 pb-2 space-y-1">
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start gap-2 text-primary font-medium"
            onClick={handleNewChat}
          >
            <Plus size={14} />
            New chat
          </Button>

          <ScrollArea className={sessions.length > 5 ? "h-48" : ""}>
            <div className="space-y-1">
              {sessions.map((session) => (
                <button
                  key={session.id}
                  onClick={() => handleSelectSession(session.id)}
                  className={`w-full text-left px-3 py-2 rounded-lg text-sm transition-colors ${
                    activeSession?.id === session.id
                      ? "bg-primary/10 border-l-2 border-primary"
                      : "hover:bg-accent/50"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <MessageSquare size={12} className="text-muted-foreground shrink-0" />
                    <span className="truncate">{session.title || "Untitled"}</span>
                  </div>
                  <div className="flex items-center gap-2 mt-0.5 text-xs text-muted-foreground">
                    <span>{session.message_count} messages</span>
                    <span>&middot;</span>
                    <span>{relativeTime(session.updated_at)}</span>
                  </div>
                </button>
              ))}

              {sessions.length === 0 && (
                <p className="px-3 py-2 text-xs text-muted-foreground">No chat history yet</p>
              )}
            </div>
          </ScrollArea>
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
