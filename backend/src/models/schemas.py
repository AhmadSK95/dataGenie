"""Pydantic models for API requests, responses, and internal data structures."""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# === Dataset Models ===


class DatasetCreate(BaseModel):
    """Returned immediately after upload."""

    id: str
    name: str
    source_type: Literal["csv", "excel", "pdf", "database"]
    status: str = "processing"


class ColumnProfile(BaseModel):
    name: str
    arrow_type: str
    total_count: int
    null_count: int
    null_percentage: float
    unique_count: int
    unique_percentage: float
    inferred_role: str = ""  # identifier, categorical, numeric, temporal, text, boolean
    numeric_stats: Optional[dict[str, Any]] = None
    string_stats: Optional[dict[str, Any]] = None
    temporal_stats: Optional[dict[str, Any]] = None
    sample_values: list[Any] = Field(default_factory=list)


class QualityIssue(BaseModel):
    issue_type: str
    column_name: str
    severity: Literal["critical", "warning", "info"]
    description: str = ""


class DatasetProfile(BaseModel):
    dataset_id: str
    row_count: int
    column_count: int
    table_count: int
    completeness: float  # 0-100
    quality_score: float  # 0-100
    quality_issues: list[QualityIssue] = Field(default_factory=list)
    columns: list[ColumnProfile] = Field(default_factory=list)
    correlations: list[dict[str, Any]] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    id: str
    name: str
    source_type: str
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    quality_score: Optional[float] = None
    status: str
    created_at: datetime


class DatasetDetail(BaseModel):
    id: str
    name: str
    source_type: str
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    quality_score: Optional[float] = None
    status: str
    created_at: datetime
    profile: Optional[DatasetProfile] = None
    semantic_model: Optional["SemanticModel"] = None
    insights: list["Insight"] = Field(default_factory=list)


# === Semantic Understanding Models ===


class ColumnDescription(BaseModel):
    column_name: str
    semantic_type: str  # e.g., "us_zip_code", "email", "currency_usd"
    description: str
    confidence: float  # 0-1
    sample_interpretation: str = ""


class Relationship(BaseModel):
    type: Literal["correlation", "potential_foreign_key", "semantic"]
    column_a: str
    column_b: str
    strength: str = ""
    confidence: float = 0.0
    description: str = ""


class SemanticModel(BaseModel):
    dataset_id: str
    columns: list[ColumnDescription] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    domain: str = ""  # e.g., "finance", "healthcare", "retail", "generic"
    domain_confidence: float = 0.0


class Insight(BaseModel):
    title: str
    description: str
    category: Literal["trend", "anomaly", "distribution", "correlation", "quality", "pattern"]
    importance: float  # 0-1
    confidence: float  # 0-1
    supporting_data: str = ""
    suggested_question: str = ""


# === Chat / Conversation Models ===


class SessionCreate(BaseModel):
    dataset_id: str


class SessionSummary(BaseModel):
    id: str
    dataset_id: str
    title: Optional[str] = None
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class MessageRequest(BaseModel):
    content: str


class ColumnUsage(BaseModel):
    name: str
    reason: str


class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "scatter", "histogram", "box", "heatmap", "pie"]
    x_column: Optional[str] = None
    y_column: Optional[str] = None
    color_column: Optional[str] = None
    title: str = ""
    data: list[dict[str, Any]] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)


class ReasoningTrace(BaseModel):
    question_interpretation: str
    data_selected: list[ColumnUsage] = Field(default_factory=list)
    method_chosen: str = ""
    method_justification: str = ""
    computation_description: str = ""
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    sql_query: Optional[str] = None
    agent_steps: list["AgentStep"] = Field(default_factory=list)
    specialist_reports: list[dict[str, Any]] = Field(default_factory=list)
    data_quality_notes: list[str] = Field(default_factory=list)
    statistical_findings: list[str] = Field(default_factory=list)


class ConfidenceScore(BaseModel):
    overall: float  # 0-100
    data_quality_factor: float = 0.0  # 0-1
    method_fit_factor: float = 0.0  # 0-1
    sample_size_factor: float = 0.0  # 0-1
    explanation: str = ""


class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    chart: Optional[ChartSpec] = None
    plotly_spec: Optional[dict[str, Any]] = None
    additional_charts: list[dict[str, Any]] = Field(default_factory=list)
    result_table: Optional[list[dict[str, Any]]] = None
    confidence: Optional[ConfidenceScore] = None
    reasoning: Optional[ReasoningTrace] = None
    follow_up_questions: list[str] = Field(default_factory=list)
    created_at: datetime


class SessionDetail(BaseModel):
    id: str
    dataset_id: str
    title: Optional[str] = None
    messages: list[ChatMessage] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


# === LLM Query Plan (internal, from Instructor) ===


class QueryPlan(BaseModel):
    """Structured output from LLM for analytical queries."""

    interpretation: str
    columns_used: list[ColumnUsage]
    sql: str
    method: str  # e.g., "descriptive_groupby", "correlation_pearson"
    method_rationale: str
    visualization: Optional[ChartSpec] = None
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class IntentResult(BaseModel):
    """Structured output from LLM for intent classification."""

    intent: Literal[
        "query", "explain_dataset", "explain_column", "suggest_questions",
        "clarify", "general", "trend_analysis", "anomaly_detection",
        "segmentation", "cross_table_query",
    ]
    confidence: float
    clarification_needed: Optional[str] = None
    target_column: Optional[str] = None


# === LLM Config Models ===


class LLMConfig(BaseModel):
    active_provider: Literal["claude", "openai", "ollama"] = "claude"
    claude_model: str = "claude-sonnet-4-6"
    openai_model: str = "gpt-4o"
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"


class LLMTestResult(BaseModel):
    provider: str
    model: str
    success: bool
    latency_ms: Optional[float] = None
    error: Optional[str] = None


# === Export Models ===


class ChartExportRequest(BaseModel):
    chart_spec: ChartSpec
    format: Literal["png", "svg"] = "png"
    width: int = 800
    height: int = 600


class DataExportRequest(BaseModel):
    dataset_id: str
    table_name: str = "main"
    format: Literal["csv", "excel"] = "csv"
    query: Optional[str] = None  # Export query result instead of full table


class ReportExportRequest(BaseModel):
    session_id: str
    include_charts: bool = True
    include_data: bool = True
    include_reasoning: bool = False


# === Advanced Analytics Models ===


class RegressionResult(BaseModel):
    slope: float
    intercept: float
    r_squared: float
    p_value: float
    std_error: float
    interpretation: str = ""


class ClusteringResult(BaseModel):
    n_clusters: int
    labels: list[int] = Field(default_factory=list)
    cluster_sizes: list[int] = Field(default_factory=list)
    silhouette_score: Optional[float] = None
    method: str = ""
    interpretation: str = ""


class TrendResult(BaseModel):
    direction: Literal["increasing", "decreasing", "stable"]
    slope: float
    r_squared: float
    change_points: list[int] = Field(default_factory=list)
    seasonality_detected: bool = False
    interpretation: str = ""


class ForecastResult(BaseModel):
    predicted_values: list[float] = Field(default_factory=list)
    confidence_intervals: list[dict[str, float]] = Field(default_factory=list)
    method: str = ""
    interpretation: str = ""


# === Agent / Agentic Models ===


class ToolCall(BaseModel):
    tool_name: str
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    result: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class AgentStep(BaseModel):
    step_number: int
    thought: str
    action: Optional[ToolCall] = None
    observation: str = ""


class ThoughtAction(BaseModel):
    thought: str
    tool_name: Optional[str] = None
    tool_arguments: Optional[dict[str, Any]] = None
    final_answer: Optional[str] = None


class ComplexityAssessment(BaseModel):
    is_complex: bool
    reasoning: str
    estimated_steps: int = 1
    suggested_specialists: list[str] = Field(default_factory=list)


class AgentResult(BaseModel):
    answer: str
    steps: list[AgentStep] = Field(default_factory=list)
    total_steps: int = 0
    tools_used: list[str] = Field(default_factory=list)
    confidence: Optional[ConfidenceScore] = None
    charts: list[ChartSpec] = Field(default_factory=list)
    data_tables: list[list[dict[str, Any]]] = Field(default_factory=list)


# === Database Connectivity Models ===


class DatabaseConnectionRequest(BaseModel):
    connection_string: str
    name: str = ""
    db_type: Literal["postgresql", "mysql", "sqlite", "mssql"] = "postgresql"


class DatabaseImportRequest(BaseModel):
    connection_id: str
    tables: list[str] = Field(default_factory=list)
    query: Optional[str] = None
    dataset_name: str = ""
