# dataGenie — System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Next.js)                          │
│                                                                     │
│  ┌──────────┐  ┌──────────────┐  ┌───────────┐  ┌──────────────┐  │
│  │  Upload   │  │ Data Overview │  │   Chat    │  │  Explanation │  │
│  │  Panel    │  │    Panel     │  │  Window   │  │    Panel     │  │
│  └────┬─────┘  └──────┬───────┘  └─────┬─────┘  └──────┬───────┘  │
│       │               │                │                │          │
│       └───────────────┴────────────────┴────────────────┘          │
│                               │                                     │
│                        REST + WebSocket                             │
└───────────────────────────────┼─────────────────────────────────────┘
                                │
┌───────────────────────────────┼─────────────────────────────────────┐
│                        BACKEND (FastAPI)                            │
│                               │                                     │
│  ┌────────────────────────────┴────────────────────────────────┐   │
│  │                      API Gateway                             │   │
│  │         /api/datasets  /api/chat  /api/export  /api/config  │   │
│  └──┬──────────┬──────────────┬──────────────┬─────────────────┘   │
│     │          │              │              │                       │
│  ┌──┴───┐  ┌──┴─────────┐  ┌┴───────────┐  ┌┴──────────────┐     │
│  │Ingest│  │Conversation│  │  Analytics  │  │   Export      │     │
│  │Engine│  │  Engine     │  │   Engine    │  │   Engine      │     │
│  └──┬───┘  └──┬─────────┘  └┬───────────┘  └┬──────────────┘     │
│     │         │              │               │                      │
│  ┌──┴─────────┴──────────────┴───────────────┴──────────────────┐  │
│  │                    LLM Orchestrator                           │  │
│  │          (Prompt routing, context, structured output)         │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                              │                                      │
│  ┌───────────────────────────┴──────────────────────────────────┐  │
│  │                    Data Layer                                 │  │
│  │  ┌─────────┐  ┌────────┐  ┌────────┐  ┌──────────────────┐  │  │
│  │  │ DuckDB  │  │Polars  │  │PyArrow │  │ Parquet Storage  │  │  │
│  │  │ (query) │  │(transform)│(interchange)│ (persistence)  │  │  │
│  │  └─────────┘  └────────┘  └────────┘  └──────────────────┘  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    Metadata Store (SQLite)                    │  │
│  │  datasets | sessions | semantic_models | settings | exports  │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
         │                                    │
    ┌────┴────┐                          ┌────┴────┐
    │  Redis  │                          │  Celery │
    │ (cache/ │◄────────────────────────►│ Workers │
    │ broker) │                          │ (async) │
    └─────────┘                          └─────────┘
         │
    ┌────┴──────────────────────────────────────┐
    │          LLM Providers                     │
    │  ┌─────────┐  ┌────────┐  ┌────────────┐  │
    │  │ Claude  │  │ OpenAI │  │   Ollama   │  │
    │  │  API    │  │  API   │  │  (local)   │  │
    │  └─────────┘  └────────┘  └────────────┘  │
    └────────────────────────────────────────────┘
```

---

## Core Components

### 1. API Gateway (FastAPI Router)

The single entry point for all frontend requests. Handles authentication (future), rate limiting, request validation, and routing.

```
/api/v1/
  ├── datasets/
  │   ├── POST   /upload          Upload file (multipart)
  │   ├── POST   /connect         Connect to database
  │   ├── GET    /                 List datasets
  │   ├── GET    /:id             Get dataset details + profile
  │   ├── GET    /:id/preview     Get sample rows
  │   ├── GET    /:id/profile     Get full data profile
  │   ├── GET    /:id/insights    Get auto-generated insights
  │   ├── PUT    /:id/schema      Update column descriptions/types (user corrections)
  │   └── DELETE /:id             Delete dataset + all associated data
  │
  ├── chat/
  │   ├── POST   /sessions        Create new conversation session
  │   ├── GET    /sessions         List sessions
  │   ├── GET    /sessions/:id    Get session with message history
  │   ├── POST   /sessions/:id/messages   Send message (returns SSE stream)
  │   └── DELETE /sessions/:id    Delete session
  │
  ├── export/
  │   ├── POST   /chart           Export chart as PNG/SVG
  │   ├── POST   /data            Export data as CSV/Excel
  │   ├── POST   /report          Export conversation as PDF report
  │   └── POST   /clipboard       Get copyable content
  │
  └── config/
      ├── GET    /llm             Get LLM configuration
      ├── PUT    /llm             Update LLM configuration
      ├── POST   /llm/test        Test LLM connection
      └── GET    /llm/models      List available models (cloud + local)
```

---

### 2. Ingestion Engine

Handles all data input, normalization, and triggers proactive analysis.

```
Upload/Connect Request
  │
  ├─ File Type Detection (magic bytes + extension)
  │
  ├─ Format-Specific Parser
  │   ├─ CSV  → pyarrow.csv + clevercsv (dialect) + chardet (encoding)
  │   ├─ XLSX → openpyxl (per-sheet) → Arrow tables
  │   ├─ PDF  → unstructured.io → tables + text + images
  │   └─ DB   → connectorx → Arrow tables (schema introspection first)
  │
  ├─ Normalization
  │   ├─ Convert to Arrow table(s)
  │   ├─ Infer/coerce column types
  │   ├─ Handle nulls, encoding issues, date parsing
  │   └─ Preserve metadata (source, sheets, pages, DB schema)
  │
  ├─ Persist to Parquet
  │   └─ Store in /data/datasets/{dataset_id}/
  │
  └─ Trigger Async Pipeline (via Celery)
      ├─ Task: Data Profiling (F7.1)
      ├─ Task: Column Understanding (F7.2)
      └─ Task: Insight Generation (F7.3)
```

**Key Design Decision**: Upload returns immediately with dataset ID + basic info. Profiling/insights run async and the frontend polls or receives WebSocket updates.

---

### 3. Conversation Engine

Manages multi-turn conversations, translates natural language to analytical operations, and assembles rich responses.

```
User Message
  │
  ├─ Context Assembly
  │   ├─ Conversation history (last N turns)
  │   ├─ Dataset semantic model (column descriptions, types, relationships)
  │   ├─ Dataset profile summary (row count, key stats)
  │   └─ Active dataset schema
  │
  ├─ Intent Classification (via LLM)
  │   ├─ QUERY: analytical question → generate query plan
  │   ├─ EXPLAIN_DATASET: "tell me about this data" → return profile
  │   ├─ EXPLAIN_COLUMN: "what is column X?" → return column details
  │   ├─ SUGGEST: "what can I ask?" → return suggested questions
  │   ├─ CLARIFY: ambiguous question → ask follow-up
  │   └─ GENERAL: non-analytical → respond conversationally
  │
  ├─ Query Planning (for QUERY intent)
  │   ├─ LLM generates structured query plan (Pydantic model via Instructor)
  │   │   ├─ columns_used: list of columns and why
  │   │   ├─ operations: filter, group, aggregate, sort, limit
  │   │   ├─ sql_query: DuckDB-compatible SQL
  │   │   ├─ method: statistical method chosen + rationale
  │   │   ├─ visualization: chart type + config (if needed)
  │   │   └─ assumptions: list of assumptions made
  │   │
  │   ├─ SQL Validation (syntax check against actual schema)
  │   └─ SQL Execution (DuckDB)
  │
  ├─ Result Assembly
  │   ├─ Natural language answer (LLM summarizes results)
  │   ├─ Visualization (Plotly chart spec if applicable)
  │   ├─ Data table (result rows if applicable)
  │   ├─ Confidence score (computed from data quality + method fit + sample size)
  │   ├─ Reasoning trace (structured explanation of every step)
  │   └─ Follow-up suggestions (3-5 related questions)
  │
  └─ Stream Response (SSE)
      ├─ Token-by-token for natural language parts
      └─ Full objects for charts/tables/traces
```

---

### 4. Analytics Engine

Executes statistical analysis and pattern detection. Called by the Conversation Engine when analytical operations are needed.

```python
# Conceptual interface
class AnalyticsEngine:
    def execute_sql(query: str, dataset_id: str) -> ArrowTable
    def descriptive_stats(dataset_id: str, columns: list) -> StatsResult
    def correlation(dataset_id: str, col_a: str, col_b: str) -> CorrelationResult
    def hypothesis_test(dataset_id: str, test_type: str, params: dict) -> TestResult
    def detect_anomalies(dataset_id: str, column: str, method: str) -> AnomalyResult
    def cluster(dataset_id: str, columns: list, method: str) -> ClusterResult
    def trend_analysis(dataset_id: str, time_col: str, value_col: str) -> TrendResult
    def regression(dataset_id: str, target: str, features: list) -> RegressionResult
```

The LLM decides which methods to call based on the question. The Analytics Engine executes them and returns structured results.

---

### 5. LLM Orchestrator

Central component that manages all LLM interactions across the system.

```
┌──────────────────────────────────────────────────────────────┐
│                     LLM Orchestrator                         │
│                                                              │
│  ┌────────────────┐  ┌────────────────┐  ┌───────────────┐  │
│  │ Provider Router │  │ Prompt Manager │  │Context Manager│  │
│  │                │  │                │  │               │  │
│  │ Claude ←→ GPT  │  │ System prompts │  │ Token budget  │  │
│  │ ←→ Ollama      │  │ Task templates │  │ Conversation  │  │
│  │                │  │ Few-shot banks │  │ Dataset context│  │
│  │ Capability map │  │ Output schemas │  │ Compression   │  │
│  └────────────────┘  └────────────────┘  └───────────────┘  │
│                                                              │
│  ┌────────────────┐  ┌────────────────┐                     │
│  │ Structured Out  │  │ Confidence     │                     │
│  │ (Instructor)   │  │ Scorer         │                     │
│  │                │  │                │                     │
│  │ Pydantic models│  │ Data quality   │                     │
│  │ Retry logic    │  │ Method fit     │                     │
│  │ Validation     │  │ Sample size    │                     │
│  └────────────────┘  └────────────────┘                     │
└──────────────────────────────────────────────────────────────┘
```

See `03-llm-orchestration.md` for full design.

---

### 6. Data Layer

All persistent data lives in a structured filesystem with SQLite for metadata.

```
/data/
  ├── datasets/
  │   └── {dataset_id}/
  │       ├── raw/                    Original uploaded file
  │       ├── tables/                 Parquet files (one per table/sheet)
  │       │   ├── table_0.parquet
  │       │   └── table_1.parquet
  │       ├── profile.json            Data profile results
  │       ├── semantic_model.json     Column descriptions, types, relationships
  │       └── insights.json           Auto-generated insights
  │
  ├── sessions/
  │   └── {session_id}/
  │       └── messages.json           Conversation history
  │
  ├── exports/
  │   └── {export_id}/               Generated reports, chart images
  │
  └── app.db                         SQLite metadata database
```

### SQLite Schema (app.db)

```sql
CREATE TABLE datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,  -- 'csv', 'excel', 'pdf', 'database'
    source_name TEXT,           -- original filename or DB name
    row_count INTEGER,
    column_count INTEGER,
    size_bytes INTEGER,
    quality_score REAL,
    status TEXT DEFAULT 'processing',  -- 'processing', 'ready', 'error'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE dataset_tables (
    id TEXT PRIMARY KEY,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE CASCADE,
    name TEXT NOT NULL,          -- sheet name, table name, or 'main'
    parquet_path TEXT NOT NULL,
    row_count INTEGER,
    column_count INTEGER
);

CREATE TABLE columns (
    id TEXT PRIMARY KEY,
    table_id TEXT REFERENCES dataset_tables(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    data_type TEXT,              -- arrow type
    semantic_type TEXT,          -- inferred semantic type
    description TEXT,            -- AI-generated description
    description_confidence REAL, -- 0-1
    is_user_confirmed BOOLEAN DEFAULT FALSE,
    stats_json TEXT              -- per-column statistics
);

CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE CASCADE,
    title TEXT,
    message_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,          -- 'user' or 'assistant'
    content TEXT NOT NULL,       -- natural language content
    chart_spec_json TEXT,        -- Plotly chart specification
    table_data_json TEXT,        -- result table data
    confidence_score REAL,
    reasoning_trace_json TEXT,   -- structured explanation
    sql_query TEXT,              -- generated SQL
    follow_up_questions TEXT,    -- JSON array
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE llm_config (
    id TEXT PRIMARY KEY DEFAULT 'default',
    active_provider TEXT DEFAULT 'claude',  -- 'claude', 'openai', 'ollama'
    claude_api_key TEXT,
    claude_model TEXT DEFAULT 'claude-sonnet-4-6',
    openai_api_key TEXT,
    openai_model TEXT DEFAULT 'gpt-4o',
    ollama_base_url TEXT DEFAULT 'http://localhost:11434',
    ollama_model TEXT DEFAULT 'llama3.1'
);
```

---

## Data Flow Diagrams

### Flow 1: File Upload → Insights Ready

```
User drops CSV file
  │
  ├─[1] POST /api/v1/datasets/upload (multipart)
  │     → Backend validates, saves raw file
  │     → Creates dataset record (status: processing)
  │     → Returns dataset_id immediately
  │
  ├─[2] Celery Task: parse_and_normalize
  │     → Detect format, parse to Arrow
  │     → Save as Parquet
  │     → Update dataset record (row/col counts)
  │
  ├─[3] Celery Task: profile_dataset
  │     → Compute per-column stats (Polars)
  │     → Quality scoring
  │     → Save profile.json
  │
  ├─[4] Celery Task: understand_columns
  │     → Send schema + sample data to LLM
  │     → Get descriptions, semantic types, relationships
  │     → Save semantic_model.json
  │
  ├─[5] Celery Task: generate_insights
  │     → Send profile + semantic model to LLM
  │     → Get top patterns, anomalies, suggested questions
  │     → Save insights.json
  │     → Update dataset status: ready
  │
  └─[6] Frontend receives WebSocket notification
        → Renders data overview, column descriptions, insights
        → User can start asking questions
```

### Flow 2: User Asks a Question

```
User types: "What is the average revenue by region?"
  │
  ├─[1] POST /api/v1/chat/sessions/{id}/messages (SSE stream)
  │
  ├─[2] Context Assembly
  │     → Load semantic model (column descriptions)
  │     → Load recent conversation (last 10 messages)
  │     → Load dataset profile summary
  │
  ├─[3] LLM Call: Intent + Query Plan
  │     → Input: user question + context
  │     → Output (Instructor/Pydantic):
  │       {
  │         intent: "query",
  │         interpretation: "Calculate mean of 'revenue' grouped by 'region'",
  │         columns_used: [
  │           {name: "revenue", reason: "target metric for averaging"},
  │           {name: "region", reason: "grouping dimension"}
  │         ],
  │         sql: "SELECT region, AVG(revenue) as avg_revenue FROM main GROUP BY region ORDER BY avg_revenue DESC",
  │         method: "descriptive_groupby",
  │         method_rationale: "Simple aggregation — no statistical test needed",
  │         visualization: {type: "bar", x: "region", y: "avg_revenue"},
  │         assumptions: ["All rows included", "Nulls in revenue excluded (3 rows)"]
  │       }
  │
  ├─[4] SQL Execution (DuckDB)
  │     → Validate SQL against actual schema
  │     → Execute, get Arrow result table
  │
  ├─[5] LLM Call: Natural Language Summary
  │     → Input: query plan + result data
  │     → Output: "The South region leads with an average revenue of $45,230,
  │                followed by West at $38,100. The North region trails at $22,400."
  │
  ├─[6] Confidence Scoring
  │     → Data quality: 0.92 (3 nulls in 1000 rows)
  │     → Method fit: 0.95 (simple aggregation, appropriate)
  │     → Sample size: 0.88 (1000 rows, 4 regions)
  │     → Final: 0.92 (weighted average)
  │
  ├─[7] Stream Response
  │     → SSE: text tokens (natural language answer)
  │     → SSE: chart spec (Plotly JSON)
  │     → SSE: result table
  │     → SSE: confidence score
  │     → SSE: reasoning trace
  │     → SSE: follow-up suggestions
  │
  └─[8] Save to messages table
```

---

## Cross-Cutting Concerns

### Error Handling Strategy
- **Ingestion errors**: Best-effort parsing + clear error message to user about what failed
- **LLM errors**: Retry once with simplified prompt, then graceful degradation message
- **SQL errors**: Catch, send SQL + error back to LLM for self-correction (1 retry)
- **Timeout**: 30s for LLM calls, 60s for complex analysis, 120s for PDF processing

### Security
- Database credentials encrypted with Fernet (symmetric encryption) before SQLite storage
- File uploads validated (size limits, type checking via magic bytes)
- SQL injection prevented — DuckDB queries run against Parquet files, not user-facing DB
- No external network calls unless LLM API configured and user consents

### Observability
- Structured logging (JSON) for all API requests and background tasks
- Request timing for performance monitoring
- LLM call logging (prompt tokens, completion tokens, latency, model used)
- Background task status tracking via Redis

---

## Scalability Notes (Future)

The architecture is designed for single-user self-hosted but can scale:
- **Multi-user**: Add auth layer, tenant isolation on data directories
- **Larger datasets**: DuckDB handles multi-GB natively; add memory-mapped Parquet for 10GB+
- **High throughput**: Horizontal Celery workers, Redis cluster
- **Cloud deployment**: Same Docker Compose on any cloud VM or Kubernetes
