/**
 * API client for communicating with the dataGenie backend.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...options?.headers },
    ...options,
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `API error: ${res.status}`);
  }

  return res.json();
}

// === Datasets ===

export async function uploadDataset(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/v1/datasets/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || "Upload failed");
  }

  return res.json();
}

export async function uploadDatasetBatch(files: File[], name?: string) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  if (name) {
    formData.append("name", name);
  }

  const res = await fetch(`${API_BASE}/api/v1/datasets/upload-batch`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || "Batch upload failed");
  }

  return res.json();
}

export async function listDatasets() {
  return request<DatasetSummary[]>("/api/v1/datasets/");
}

export async function getDataset(id: string) {
  return request<DatasetDetail>(`/api/v1/datasets/${id}`);
}

export async function previewDataset(id: string) {
  return request<{ columns: string[]; rows: Record<string, unknown>[] }>(
    `/api/v1/datasets/${id}/preview`
  );
}

export async function deleteDataset(id: string) {
  return request(`/api/v1/datasets/${id}`, { method: "DELETE" });
}

// === Tables ===

export interface TableInfo {
  view_name: string;
  display_name: string;
  columns: { name: string; type: string; nullable: boolean }[];
  row_count: number;
}

export async function getDatasetTables(datasetId: string) {
  return request<TableInfo[]>(`/api/v1/datasets/${datasetId}/tables`);
}

// === Chat ===

export async function createSession(datasetId: string) {
  return request<SessionSummary>("/api/v1/chat/sessions", {
    method: "POST",
    body: JSON.stringify({ dataset_id: datasetId }),
  });
}

export async function listSessions(datasetId?: string) {
  const query = datasetId ? `?dataset_id=${datasetId}` : "";
  return request<SessionSummary[]>(`/api/v1/chat/sessions${query}`);
}

export async function getSession(sessionId: string) {
  return request<SessionDetail>(`/api/v1/chat/sessions/${sessionId}`);
}

export async function sendMessage(sessionId: string, content: string) {
  return request<ChatMessage>(`/api/v1/chat/sessions/${sessionId}/messages`, {
    method: "POST",
    body: JSON.stringify({ content }),
  });
}

// === Config ===

export async function getLLMConfig() {
  return request<LLMConfig>("/api/v1/config/llm");
}

export async function updateLLMConfig(config: LLMConfig) {
  return request<LLMConfig>("/api/v1/config/llm", {
    method: "PUT",
    body: JSON.stringify(config),
  });
}

export async function testLLMConnection(provider?: string) {
  return request<LLMTestResult>(
    `/api/v1/config/llm/test${provider ? `?provider=${provider}` : ""}`,
    { method: "POST" }
  );
}

// === Types ===

export interface DatasetSummary {
  id: string;
  name: string;
  source_type: string;
  row_count: number | null;
  column_count: number | null;
  quality_score: number | null;
  status: string;
  created_at: string;
}

export interface DatasetDetail extends DatasetSummary {
  profile: DatasetProfile | null;
  semantic_model: SemanticModel | null;
  insights: Insight[];
}

export interface DatasetProfile {
  dataset_id: string;
  row_count: number;
  column_count: number;
  table_count: number;
  completeness: number;
  quality_score: number;
  quality_issues: QualityIssue[];
  columns: ColumnProfile[];
  correlations: Correlation[];
}

export interface ColumnProfile {
  name: string;
  arrow_type: string;
  total_count: number;
  null_count: number;
  null_percentage: number;
  unique_count: number;
  unique_percentage: number;
  inferred_role: string;
  numeric_stats: Record<string, number> | null;
  string_stats: Record<string, unknown> | null;
  sample_values: unknown[];
}

export interface QualityIssue {
  issue_type: string;
  column_name: string;
  severity: "critical" | "warning" | "info";
  description: string;
}

export interface Correlation {
  column_a: string;
  column_b: string;
  pearson: number;
  strength: string;
}

export interface SemanticModel {
  columns: ColumnDescription[];
  relationships: Relationship[];
  domain: string;
}

export interface ColumnDescription {
  column_name: string;
  semantic_type: string;
  description: string;
  confidence: number;
  sample_interpretation: string;
}

export interface Relationship {
  type: string;
  column_a: string;
  column_b: string;
  description: string;
}

export interface Insight {
  title: string;
  description: string;
  category: string;
  importance: number;
  confidence: number;
  suggested_question: string;
}

export interface SessionSummary {
  id: string;
  dataset_id: string;
  title: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface SessionDetail extends SessionSummary {
  messages: ChatMessage[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  chart: ChartSpec | null;
  plotly_spec: Record<string, unknown> | null;
  additional_charts: Record<string, unknown>[];
  result_table: Record<string, unknown>[] | null;
  confidence: ConfidenceScore | null;
  reasoning: ReasoningTrace | null;
  follow_up_questions: string[];
  created_at: string;
}

export interface ChartSpec {
  chart_type: string;
  x_column: string | null;
  y_column: string | null;
  color_column?: string | null;
  title: string;
  data: Record<string, unknown>[];
}

export interface ConfidenceScore {
  overall: number;
  data_quality_factor: number;
  method_fit_factor: number;
  sample_size_factor: number;
  explanation: string;
}

export interface ReasoningTrace {
  question_interpretation: string;
  data_selected: { name: string; reason: string }[];
  method_chosen: string;
  method_justification: string;
  computation_description: string;
  assumptions: string[];
  limitations: string[];
  sql_query: string | null;
  agent_steps: AgentStep[];
  specialist_reports: { specialist: string; findings: string }[];
  data_quality_notes: string[];
  statistical_findings: string[];
}

export interface LLMConfig {
  active_provider: "claude" | "openai" | "ollama";
  claude_model: string;
  openai_model: string;
  ollama_model: string;
  ollama_base_url: string;
}

export interface LLMTestResult {
  provider: string;
  model: string;
  success: boolean;
  latency_ms: number | null;
  error: string | null;
}

// === Export Types ===

export interface ExportChartRequest {
  chart_spec: ChartSpec;
  format: "png" | "svg";
  width?: number;
  height?: number;
}

export interface ExportDataRequest {
  dataset_id: string;
  format: "csv" | "excel";
  query?: string;
}

export interface ExportReportRequest {
  session_id: string;
  title?: string;
  include_charts?: boolean;
}

// === Database Types ===

export interface DatabaseConnection {
  id: string;
  name: string;
  db_type: string;
  status: string;
  created_at: string;
}

export interface DatabaseConnectRequest {
  connection_string: string;
  db_type: string;
  name?: string;
}

export interface DatabaseConnectResponse {
  connection_id: string;
  name: string;
  status: string;
  schema: {
    tables: Record<
      string,
      { columns: { name: string; type: string }[]; row_count: number; column_count: number }
    >;
  };
}

export interface DatabaseImportRequest {
  connection_id: string;
  tables?: string[];
  query?: string;
  dataset_name?: string;
}

// === Agent Types ===

export interface AgentStep {
  step_number: number;
  thought: string;
  action?: string;
  observation?: string;
}

// === Export ===

export async function exportChart(req: ExportChartRequest): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/v1/export/chart`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error("Export failed");
  return res.blob();
}

export async function exportData(req: ExportDataRequest): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/v1/export/data`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error("Export failed");
  return res.blob();
}

export async function exportReport(req: ExportReportRequest): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/v1/export/report`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error("Export failed");
  return res.blob();
}

// === Database ===

export async function connectDatabase(req: DatabaseConnectRequest) {
  return request<DatabaseConnectResponse>("/api/v1/database/connect", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export async function importFromDatabase(req: DatabaseImportRequest) {
  return request<{ dataset_id: string; name: string; status: string }>(
    "/api/v1/database/import",
    {
      method: "POST",
      body: JSON.stringify(req),
    }
  );
}

export async function listConnections() {
  return request<DatabaseConnection[]>("/api/v1/database/connections");
}

export async function deleteConnection(id: string) {
  return request(`/api/v1/database/connections/${id}`, { method: "DELETE" });
}
