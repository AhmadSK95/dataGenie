# dataGenie — LLM Orchestration Design

## Overview

The LLM Orchestrator is the central intelligence layer that manages all interactions with language models. It handles provider routing, prompt management, context assembly, structured output extraction, and confidence scoring.

**Core principle**: The LLM is a reasoning engine, not a data engine. It never sees raw data at scale — it sees schemas, profiles, sample rows, and results. DuckDB/Polars handle computation.

---

## Provider Architecture

### Supported Providers

| Provider | Models | Use Case | Latency | Cost |
|----------|--------|----------|---------|------|
| **Claude** (Anthropic) | claude-sonnet-4-6, claude-haiku-4-5 | Primary cloud — best for reasoning, explainability | 1-5s | $3-15/M tokens |
| **OpenAI** | gpt-4o, gpt-4o-mini | Alternative cloud — strong at structured output | 1-5s | $2.50-10/M tokens |
| **Ollama** | llama3.1, mistral, codellama | Local/private — no data leaves machine | 2-30s | Free (compute only) |

### Provider Router

```python
class ProviderRouter:
    """Routes LLM calls to the active provider with capability awareness."""

    def route(self, task: LLMTask) -> LLMProvider:
        provider = self.get_active_provider()

        # Check if active provider can handle this task
        if not provider.supports(task.required_capabilities):
            # Try fallback chain
            for fallback in self.get_fallback_chain():
                if fallback.supports(task.required_capabilities):
                    return fallback

            # Degrade gracefully
            return self.degrade(task)

        return provider
```

### Capability Map

| Capability | Claude | GPT-4o | Llama 3.1 (8B) | Llama 3.1 (70B) | Mistral |
|-----------|--------|--------|-----------------|------------------|---------|
| Complex reasoning | Yes | Yes | Limited | Yes | Limited |
| Structured JSON output | Yes | Yes | Yes | Yes | Yes |
| Long context (100K+) | Yes | Yes | No (8K-128K) | Yes (128K) | Yes (32K) |
| Code generation | Yes | Yes | Limited | Yes | Yes |
| Vision (charts/images) | Yes | Yes | No | No | No |
| Streaming | Yes | Yes | Yes | Yes | Yes |
| Consistent Pydantic output | Yes | Yes | Needs retries | Yes | Needs retries |

### Fallback Strategy

```
Primary (user-selected) → Secondary cloud → Local Ollama → Graceful degradation

Example: User selects Claude
  ├─ Claude available → Use Claude
  ├─ Claude API error → Try OpenAI (if key configured)
  ├─ OpenAI unavailable → Try Ollama (if running)
  └─ All unavailable → Return error with clear message

Graceful degradation for limited models:
  ├─ Can't do complex reasoning → Simplify analysis, note limitations
  ├─ Can't do vision → Skip chart interpretation, note it
  └─ Short context window → Compress context more aggressively
```

---

## Prompt Architecture

### Prompt Categories

The system uses task-specific prompt templates, not a single monolithic prompt.

| Task | Prompt Template | Required Output |
|------|----------------|-----------------|
| **Intent Classification** | Classify user message as query/explain/suggest/clarify/general | `IntentResult` (Pydantic) |
| **Query Planning** | Generate SQL + analysis plan from natural language | `QueryPlan` (Pydantic) |
| **Result Summarization** | Summarize analytical results in natural language | Streamed text |
| **Column Understanding** | Describe columns from schema + sample data | `ColumnDescriptions` (Pydantic) |
| **Insight Generation** | Find patterns from data profile | `InsightSet` (Pydantic) |
| **Follow-up Suggestions** | Generate relevant next questions | `Suggestions` (Pydantic) |
| **Confidence Assessment** | Evaluate reliability of an answer | `ConfidenceScore` (Pydantic) |

### System Prompt Structure

Each task prompt follows this structure:

```
[ROLE]
You are dataGenie's {task} engine. {role description}

[CONTEXT]
Dataset: {name} ({row_count} rows, {col_count} columns)
Columns:
{for each column: name | type | semantic_type | description | sample_values}

[CONVERSATION HISTORY] (if applicable)
{last N turns, compressed}

[TASK INSTRUCTION]
{specific task description with output format}

[CONSTRAINTS]
- Only reference columns that exist in the schema above
- Use DuckDB SQL syntax
- Never fabricate data points
- State assumptions explicitly
{task-specific constraints}

[OUTPUT FORMAT]
{Pydantic model description for Instructor}
```

### Example: Query Planning Prompt

```
ROLE: You are dataGenie's query planner. You translate natural language
questions about data into precise analytical operations.

CONTEXT:
Dataset: "Q3 Sales Report" (12,847 rows, 15 columns)
Columns:
  - order_id | string | identifier | "Unique order identifier" | ["ORD-001", "ORD-002"]
  - revenue | float64 | currency_usd | "Transaction revenue in USD" | [150.00, 89.99]
  - region | string | geographic_region | "Sales region" | ["North", "South", "East", "West"]
  - order_date | date | temporal_date | "Date of order" | [2024-07-01, 2024-07-02]
  - product_category | string | categorical | "Product category" | ["Electronics", "Clothing"]
  ...

TASK: Generate a query plan for the user's question.

User: "What is the average revenue by region?"

OUTPUT: Return a QueryPlan with:
- interpretation: how you understood the question
- columns_used: which columns and why
- sql: DuckDB-compatible SQL query
- method: analytical method name
- method_rationale: why this method
- visualization: chart recommendation (type, axes, config)
- assumptions: any assumptions made
- limitations: any caveats about the answer
```

---

## Structured Output Models (Pydantic)

### Core Models

```python
class IntentResult(BaseModel):
    intent: Literal["query", "explain_dataset", "explain_column",
                     "suggest_questions", "clarify", "general"]
    confidence: float  # 0-1
    clarification_needed: Optional[str]  # If intent is "clarify"
    target_column: Optional[str]  # If intent is "explain_column"

class QueryPlan(BaseModel):
    interpretation: str  # How the system understood the question
    columns_used: list[ColumnUsage]
    sql: str  # DuckDB SQL
    method: str  # e.g., "descriptive_groupby", "correlation_pearson"
    method_rationale: str
    visualization: Optional[ChartSpec]
    assumptions: list[str]
    limitations: list[str]

class ColumnUsage(BaseModel):
    name: str
    reason: str  # Why this column was selected

class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "scatter", "histogram",
                         "box", "heatmap", "pie"]
    x_column: Optional[str]
    y_column: Optional[str]
    color_column: Optional[str]
    title: str
    config: dict  # Additional Plotly configuration

class ReasoningTrace(BaseModel):
    question_interpretation: str
    data_selected: list[ColumnUsage]
    method_chosen: str
    method_justification: str
    computation_description: str  # Plain language description of what was computed
    assumptions: list[str]
    limitations: list[str]
    sql_query: Optional[str]  # Shown only in technical view

class ConfidenceScore(BaseModel):
    overall: float  # 0-100
    data_quality_factor: float  # 0-1, based on nulls, quality issues
    method_fit_factor: float  # 0-1, how appropriate the method is
    sample_size_factor: float  # 0-1, statistical adequacy
    explanation: str  # "High confidence: large sample, clean data, appropriate method"

class ColumnDescription(BaseModel):
    column_name: str
    semantic_type: str  # e.g., "us_zip_code", "email", "currency_usd"
    description: str  # Human-readable description
    confidence: float  # 0-1
    sample_interpretation: str  # e.g., "Values like 94105 suggest US zip codes"

class Insight(BaseModel):
    title: str  # e.g., "Revenue shows strong upward trend"
    description: str  # Detailed explanation
    category: Literal["trend", "anomaly", "distribution", "correlation",
                       "quality", "pattern"]
    importance: float  # 0-1
    confidence: float  # 0-1
    supporting_data: str  # Brief data evidence
    suggested_question: str  # Follow-up question the user might ask

class ChatResponse(BaseModel):
    """Full response assembled from multiple LLM calls and computation."""
    natural_language: str  # Main answer text
    chart: Optional[ChartSpec]
    result_table: Optional[list[dict]]  # Rows for display
    confidence: ConfidenceScore
    reasoning: ReasoningTrace
    follow_up_questions: list[str]
```

---

## Context Management

### The Context Budget Problem

LLMs have finite context windows. We must fit: system prompt + dataset context + conversation history + task instruction + output space.

### Context Budget Allocation

| Component | Token Budget | Strategy |
|-----------|-------------|----------|
| System prompt + task instruction | ~1,000 | Fixed per task type |
| Dataset schema + descriptions | ~2,000 | All columns, compressed format |
| Data profile summary | ~500 | Key stats only |
| Conversation history | ~3,000 | Last N turns, older turns summarized |
| Sample data | ~1,000 | 5-10 representative rows |
| Output space | ~2,000 | Reserved for generation |
| **Total target** | **~10,000** | Fits comfortably in all models |

### Context Compression Strategies

1. **Column descriptions**: Only include columns likely relevant (use embedding similarity or keyword match)
2. **Conversation history**: Summarize turns older than 5 messages into a 2-3 sentence synopsis
3. **Data samples**: Smart sampling — include diverse representative rows, not just first N
4. **Profile data**: Include only top-level stats, not full distributions

### For Small Local Models (8K context)

```
Aggressive mode:
  - System prompt: 500 tokens
  - Schema only (no descriptions): 500 tokens
  - Last 2 conversation turns: 500 tokens
  - No sample data
  - Output: 1,000 tokens
  - Total: ~2,500 tokens
```

---

## Confidence Scoring Algorithm

```python
def compute_confidence(
    data_quality: DataQuality,
    method: str,
    result_size: int,
    total_rows: int,
    null_count: int,
) -> ConfidenceScore:
    # Factor 1: Data quality (0-1)
    completeness = 1 - (null_count / total_rows) if total_rows > 0 else 0
    quality_factor = data_quality.overall_score * completeness

    # Factor 2: Method appropriateness (0-1)
    # Simple aggregations = high confidence
    # Complex statistical tests = confidence depends on assumptions
    method_confidence = {
        "descriptive_groupby": 0.95,
        "descriptive_stats": 0.95,
        "correlation_pearson": 0.85,
        "correlation_spearman": 0.85,
        "regression_linear": 0.75,
        "hypothesis_ttest": 0.80,
        "anomaly_isolation_forest": 0.70,
        "clustering_kmeans": 0.65,
    }
    method_factor = method_confidence.get(method, 0.70)

    # Factor 3: Sample size adequacy (0-1)
    if result_size >= 1000:
        size_factor = 1.0
    elif result_size >= 100:
        size_factor = 0.9
    elif result_size >= 30:
        size_factor = 0.75
    elif result_size >= 10:
        size_factor = 0.5
    else:
        size_factor = 0.3

    # Weighted combination
    overall = (
        quality_factor * 0.35 +
        method_factor * 0.35 +
        size_factor * 0.30
    ) * 100  # Scale to 0-100

    return ConfidenceScore(
        overall=round(overall, 1),
        data_quality_factor=quality_factor,
        method_fit_factor=method_factor,
        sample_size_factor=size_factor,
        explanation=generate_explanation(overall, quality_factor, method_factor, size_factor)
    )
```

---

## LLM Call Optimization

### Batching
- Column understanding: batch all columns in one call (not one per column)
- Insight generation: single call with full profile

### Caching
- Semantic model cached per dataset (regenerate only on schema change or user correction)
- Query plans cached by normalized question hash + dataset version
- Cache stored in Redis with 1-hour TTL for query plans, indefinite for semantic models

### Streaming
- All user-facing responses streamed via SSE
- Natural language portion: token-by-token streaming
- Structured outputs (charts, tables, traces): sent as complete objects at end of stream

### Token Usage Tracking
- Every LLM call logs: provider, model, prompt_tokens, completion_tokens, latency_ms
- Stored in SQLite for user visibility ("This session used X tokens / $Y estimated cost")
- Helps users decide cloud vs local tradeoffs

---

## Error Recovery

### SQL Generation Failures

```
LLM generates SQL → Execute in DuckDB → Error?
  ├─ Yes → Send error message + original SQL back to LLM
  │        "The SQL you generated failed with: {error}. The table schema is: {schema}.
  │         Please fix the SQL."
  │        → Retry (max 1 retry)
  │        → If still fails: "I couldn't generate a valid query for this question.
  │                           Here's what I tried: {explanation}. Try rephrasing?"
  └─ No → Continue with results
```

### LLM Unavailable

```
LLM call fails (timeout, API error, rate limit)
  ├─ Retry once after 2s
  ├─ If fails again → Try fallback provider
  ├─ If no fallback → Return clear error:
  │   "I can't reach the AI model right now. Check your API key
  │    and network connection in Settings."
  └─ For non-LLM features (basic stats, SQL from cache): continue without LLM
```

### Hallucination Guards

1. **Schema validation**: Before executing, verify all column names in SQL exist in actual schema
2. **Result sanity checks**: If LLM claims "revenue increased 500%" but data shows 5%, flag discrepancy
3. **Assumption transparency**: Every answer lists assumptions — user can verify
4. **Confidence calibration**: Low data quality → low confidence → user sees warning
