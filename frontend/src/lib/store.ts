/**
 * Zustand stores for global state management.
 */
import { create } from "zustand";
import type {
  DatasetDetail,
  DatasetSummary,
  ChatMessage,
  SessionSummary,
  DatabaseConnection,
  LLMConfig,
  TableInfo,
} from "./api";

interface AppState {
  // Theme
  theme: "light" | "dark";
  toggleTheme: () => void;

  // Active dataset
  activeDataset: DatasetDetail | null;
  setActiveDataset: (dataset: DatasetDetail | null) => void;

  // Active session
  activeSession: SessionSummary | null;
  setActiveSession: (session: SessionSummary | null) => void;

  // Messages for active session
  messages: ChatMessage[];
  addMessage: (msg: ChatMessage) => void;
  setMessages: (msgs: ChatMessage[]) => void;

  // Loading states
  isUploading: boolean;
  setIsUploading: (v: boolean) => void;
  isSending: boolean;
  setIsSending: (v: boolean) => void;

  // Dataset list for switcher
  datasets: DatasetSummary[];
  setDatasets: (ds: DatasetSummary[]) => void;

  // Session list for sidebar
  sessions: SessionSummary[];
  setSessions: (s: SessionSummary[]) => void;

  // Database connections
  dbConnections: DatabaseConnection[];
  setDbConnections: (c: DatabaseConnection[]) => void;

  // LLM config
  llmConfig: LLMConfig | null;
  setLlmConfig: (config: LLMConfig | null) => void;

  // Tables for active dataset
  tables: TableInfo[];
  setTables: (t: TableInfo[]) => void;
  activeTable: string | null;
  setActiveTable: (t: string | null) => void;

  // UI state
  showExplanation: string | null; // message ID whose explanation is expanded
  toggleExplanation: (msgId: string) => void;
  showSqlView: boolean;
  toggleSqlView: () => void;
}

export const useAppStore = create<AppState>((set) => ({
  theme: "light",
  toggleTheme: () =>
    set((s) => {
      const next = s.theme === "light" ? "dark" : "light";
      if (typeof document !== "undefined") {
        document.documentElement.classList.toggle("dark", next === "dark");
      }
      return { theme: next };
    }),

  activeDataset: null,
  setActiveDataset: (dataset) => set({ activeDataset: dataset }),

  activeSession: null,
  setActiveSession: (session) => set({ activeSession: session }),

  messages: [],
  addMessage: (msg) => set((s) => ({ messages: [...s.messages, msg] })),
  setMessages: (msgs) => set({ messages: msgs }),

  isUploading: false,
  setIsUploading: (v) => set({ isUploading: v }),
  isSending: false,
  setIsSending: (v) => set({ isSending: v }),

  datasets: [],
  setDatasets: (ds) => set({ datasets: ds }),

  sessions: [],
  setSessions: (s) => set({ sessions: s }),

  dbConnections: [],
  setDbConnections: (c) => set({ dbConnections: c }),

  llmConfig: null,
  setLlmConfig: (config) => set({ llmConfig: config }),

  tables: [],
  setTables: (t) => set({ tables: t }),
  activeTable: null,
  setActiveTable: (t) => set({ activeTable: t }),

  showExplanation: null,
  toggleExplanation: (msgId) =>
    set((s) => ({
      showExplanation: s.showExplanation === msgId ? null : msgId,
    })),
  showSqlView: false,
  toggleSqlView: () => set((s) => ({ showSqlView: !s.showSqlView })),
}));
