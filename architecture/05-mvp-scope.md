# dataGenie — MVP Scope Definition

## Phasing Strategy

The product is built in 3 phases. Each phase is a shippable increment that adds meaningful capability.

```
Phase 1 (MVP):     Upload CSV → Profile → Chat → Get Answers with Explanations
Phase 2 (Expand):  Excel + PDF + DB + richer analytics + export
Phase 3 (Polish):  Advanced ML, predictive, collaboration, enterprise features
```

---

## Phase 1: MVP — "CSV Chat Analytics"

**Goal**: A user can upload a CSV file, see an automatic data profile with AI-generated column descriptions and insights, ask natural language questions, get answers with charts and confidence scores, and see how the system arrived at each answer.

**Timeline target**: 6-8 weeks of focused development

### What's IN Phase 1

#### F1: Data Ingestion (CSV only)
- [x] CSV file upload via drag-and-drop
- [x] Auto-detection of delimiters, encoding, headers
- [x] Parse to Arrow → normalize → persist as Parquet
- [x] Register in DuckDB for querying
- [ ] ~~Excel~~ (Phase 2)
- [ ] ~~PDF~~ (Phase 2)
- [ ] ~~Database connections~~ (Phase 2)

#### F2: Conversational Analytics (Core)
- [x] Natural language questions about the uploaded data
- [x] Intent classification (query / explain / suggest / clarify)
- [x] LLM generates SQL query plans → DuckDB executes
- [x] Multi-turn conversation with context
- [x] Ambiguity handling (ask clarifying questions)
- [x] "Explain this dataset" / "What is column X?" / "What can I ask?"
- [x] Query types: descriptive, comparative, filtering, top-N, distribution
- [ ] ~~Trend analysis~~ (Phase 2 — needs temporal data handling)
- [ ] ~~Anomaly detection~~ (Phase 2)
- [ ] ~~Segmentation~~ (Phase 2)

#### F3: Analytics Engine (Basic)
- [x] SQL execution via DuckDB (aggregation, filtering, grouping, sorting)
- [x] Basic descriptive statistics (mean, median, std, min, max, percentiles)
- [x] Basic correlation (Pearson) when user asks
- [x] Auto-selected visualization (bar, line, scatter, histogram, pie)
- [x] Interactive charts (hover, zoom) via Plotly
- [ ] ~~Hypothesis testing~~ (Phase 2)
- [ ] ~~Regression~~ (Phase 2)
- [ ] ~~Clustering~~ (Phase 2)
- [ ] ~~Change point detection~~ (Phase 2)

#### F4: Explainability (Full — THE DIFFERENTIATOR)
- [x] Confidence score (0-100%) on every answer
- [x] Reasoning trace on every answer:
  - How it interpreted the question
  - What data it selected and why
  - What method it chose and why
  - What the raw computation was
  - What assumptions and limitations exist
- [x] Plain language explanations (default view)
- [x] Code/SQL view (toggle for semi-technical users)
- [x] Data lineage (which columns contributed)
- [x] Methodology naming

#### F5: User Interface (Essential)
- [x] Drag-and-drop file upload area
- [x] Data overview panel (rows, columns, quality score, sample preview)
- [x] Column explorer with AI descriptions
- [x] Chat window with rich responses (inline charts, tables)
- [x] Expandable explanation panel per response
- [x] Confidence indicator on every response
- [x] Suggested follow-up questions
- [x] Dark/light mode
- [ ] ~~Database connection form~~ (Phase 2)
- [ ] ~~Session history / resume~~ (Phase 2)

#### F6: Data Handling (Basic)
- [x] All processing local
- [x] No external data transmission without configured LLM API
- [x] Dataset stored persistently (survives restart)
- [x] Dataset deletion
- [ ] ~~Versioning~~ (Phase 2)
- [ ] ~~Session persistence across restarts~~ (Phase 2)

#### F7: Proactive Analysis (Full)
- [x] Auto data profile on upload (per-column stats, quality score)
- [x] Auto column understanding (AI descriptions, semantic types)
- [x] Auto insight generation (top 5-10 patterns, suggested questions)
- [x] All with confidence scores

#### F8: Export (Minimal)
- [x] Copy chart/table to clipboard
- [x] Export chart as PNG
- [ ] ~~SVG export~~ (Phase 2)
- [ ] ~~CSV/Excel data export~~ (Phase 2)
- [ ] ~~PDF report generation~~ (Phase 2)

#### F9: LLM Configuration (Full)
- [x] Claude API support
- [x] OpenAI API support
- [x] Ollama local model support
- [x] Switch between providers in settings
- [x] Test connection button
- [x] Capability-aware fallbacks

### Phase 1 Architecture

```
┌──────────────────────────────┐
│   Next.js Frontend           │
│   (Upload + Chat + Overview) │
└──────────┬───────────────────┘
           │ REST + SSE
┌──────────┴───────────────────┐
│   FastAPI Backend             │
│   ├── CSV Ingestion           │
│   ├── Profiling (Polars)      │
│   ├── Conversation Engine     │
│   ├── LLM Orchestrator        │
│   └── DuckDB Query Engine     │
└──────────┬───────────────────┘
           │
    ┌──────┴──────┐
    │ Redis +     │
    │ Celery      │
    └─────────────┘
```

### Phase 1 File Count Estimate

```
Backend (~35 files):
  src/
    api/            routes (5 files: datasets, chat, export, config, websocket)
    core/           config, dependencies, exceptions (3 files)
    ingestion/      csv_ingester, normalizer (2 files)
    profiling/      profiler, quality_scorer (2 files)
    understanding/  semantic_engine, insight_generator (2 files)
    conversation/   engine, intent_classifier, query_planner (3 files)
    analytics/      sql_executor, stats_engine, chart_generator (3 files)
    llm/            orchestrator, providers, prompts, models (4 files)
    explainability/ confidence_scorer, reasoning_tracer (2 files)
    storage/        parquet_store, metadata_db, duckdb_manager (3 files)
    models/         pydantic schemas (3 files)
    tasks/          celery tasks (2 files)
  tests/            (10+ files)

Frontend (~25 files):
  app/              pages (3: home, dataset, settings)
  components/       UI components (12: upload, overview, chat, explanation, chart, etc.)
  lib/              API client, stores, utils (5 files)
  styles/           tailwind config, globals (2 files)
```

---

## Phase 2: "Multi-Format + Deep Analytics"

**Goal**: Support all 4 data formats, add advanced statistical methods, export capabilities, and session persistence.

**Timeline target**: 6-8 weeks after Phase 1

### New in Phase 2

#### F1: Data Ingestion (Full)
- Excel multi-sheet with merged cell handling
- PDF with full document intelligence (tables, text, OCR)
- Database connections (PostgreSQL, MySQL, SQLite)
- Schema introspection for databases

#### F2: Conversational Analytics (Extended)
- Trend analysis (time series awareness)
- Anomaly detection queries
- Segmentation analysis
- Cross-table queries (for multi-sheet/multi-table datasets)

#### F3: Analytics Engine (Advanced)
- Correlation analysis (Pearson, Spearman)
- Hypothesis testing (t-test, chi-square, ANOVA)
- Linear regression
- Anomaly detection (IQR, Z-score, Isolation Forest)
- Clustering (K-means, DBSCAN)
- Change point detection
- Box plots, heatmaps added to visualization options

#### F5: User Interface (Extended)
- Database connection form
- Session history with resume
- Multi-dataset support (switch between datasets)
- Data quality alerts panel
- Relationship map visualization

#### F6: Data Handling (Extended)
- Dataset versioning (re-upload updated files)
- Session persistence across restarts
- Conversation history browsing

#### F8: Export (Full)
- Charts as PNG and SVG
- Data as CSV and Excel
- Full conversation as PDF report with branding
- Configurable report content (include/exclude reasoning traces)

---

## Phase 3: "Enterprise-Ready"

**Goal**: Predictive capabilities, advanced ML, multi-user foundations, and polish.

**Timeline target**: 8-12 weeks after Phase 2

### New in Phase 3

#### F3: Analytics (Predictive)
- Time series forecasting (Prophet/statsmodels)
- Classification predictions
- What-if scenario analysis

#### Advanced Features
- Multi-user support (authentication, tenant isolation)
- Collaboration (shared datasets, shared sessions)
- Data streaming / real-time connections
- Custom domain ontologies
- API access for programmatic use
- Plugin system for custom analytics
- Embedded analytics (iframe/SDK)

---

## Phase 1 Build Order

Within the MVP, the build sequence matters. Later components depend on earlier ones.

```
Week 1-2: Foundation
  ├── Project scaffolding (backend + frontend + Docker)
  ├── SQLite metadata schema + migrations
  ├── DuckDB manager (create, register views, query)
  ├── Redis + Celery setup
  ├── LLM provider clients (Claude, OpenAI, Ollama)
  ├── Instructor integration for structured output
  └── Basic API skeleton (FastAPI routes)

Week 3-4: Data Pipeline
  ├── CSV ingestion (parse, normalize, Parquet)
  ├── Data profiler (per-column stats, quality score)
  ├── Semantic understanding (LLM column descriptions)
  ├── Insight generation (LLM patterns + suggestions)
  ├── Celery task chain (upload → profile → understand → insights)
  └── WebSocket progress notifications

Week 5-6: Conversation + Analytics
  ├── Conversation engine (intent classification, context assembly)
  ├── Query planner (LLM → SQL generation via Instructor)
  ├── SQL execution + result formatting
  ├── Chart generation (Plotly specs from query plans)
  ├── Confidence scoring
  ├── Reasoning trace assembly
  └── SSE streaming for responses

Week 7-8: Frontend + Integration
  ├── Upload page (drag-and-drop, progress)
  ├── Data overview panel (profile, columns, insights)
  ├── Chat interface (message list, input, streaming display)
  ├── Rich response rendering (charts, tables, markdown)
  ├── Explanation panel (expandable traces, confidence indicator)
  ├── Settings page (LLM configuration)
  ├── Dark/light mode
  ├── Docker Compose for deployment
  └── End-to-end testing
```

---

## Success Criteria for MVP

### Functional
- [ ] Upload a 10MB CSV → see profile + insights in < 60 seconds
- [ ] Ask "What is the average X by Y?" → get correct answer + bar chart + explanation
- [ ] Ask 5 follow-up questions → context maintained throughout
- [ ] Confidence scores are reasonable (high for simple aggregations, lower for complex)
- [ ] Reasoning trace accurately reflects what the system did
- [ ] Switch LLM providers without restarting
- [ ] Works fully offline with Ollama

### Non-Functional
- [ ] API response time < 10s for simple queries (excluding LLM latency)
- [ ] Frontend renders charts in < 3s
- [ ] Handles malformed CSV gracefully (error message, not crash)
- [ ] Docker Compose `up` brings the entire system up
- [ ] Works on MacOS (dev) and Linux (deploy)

---

## What We're Explicitly NOT Building in MVP

To maintain focus, these are explicitly deferred:

1. **User authentication** — single user, no login
2. **Data streaming / real-time** — static datasets only
3. **Collaboration** — single user
4. **Custom dashboards** — chat is the interface, not dashboards
5. **Predictive analytics** — descriptive and diagnostic only
6. **Mobile UI** — desktop-first, tablet functional
7. **Plugin system** — fixed capability set
8. **API access** — UI only, no external API consumers
9. **Internationalization** — English only
10. **Billing/metering** — self-hosted, no usage tracking for billing
