# dataGenie — Progress Tracker

> Last updated: 2026-03-03

## Overall Status: **Phase 1 MVP — In Development**

```
Research & Requirements  ████████████████████  100%
Architecture & Design    ████████████████████  100%
Backend Core             ████████████░░░░░░░░   60%
Backend Pipeline         ████████░░░░░░░░░░░░   40%
Frontend                 ░░░░░░░░░░░░░░░░░░░░    0%
Test Suite               ░░░░░░░░░░░░░░░░░░░░    0%
Integration & Deploy     ░░░░░░░░░░░░░░░░░░░░    0%
─────────────────────────────────────────────
OVERALL MVP              ████████░░░░░░░░░░░░   35%
```

---

## Phase 0: Research & Requirements — COMPLETE

| Deliverable | Status | File |
|-------------|--------|------|
| Business landscape research | Done | `research/01-business-landscape.md` |
| AI in analytics research | Done | `research/02-ai-in-analytics.md` |
| Competitive analysis (20+ tools) | Done | `research/03-competitive-analysis.md` |
| Product requirements (F1-F9) | Done | `research/04-product-requirements.md` |
| Universal data understanding | Done | `research/05-universal-data-understanding.md` |
| All 12 product decisions confirmed | Done | — |

---

## Phase 0.5: Architecture & Design — COMPLETE

| Deliverable | Status | File |
|-------------|--------|------|
| Technology stack selection | Done | `architecture/01-technology-stack.md` |
| System architecture | Done | `architecture/02-system-architecture.md` |
| LLM orchestration design | Done | `architecture/03-llm-orchestration.md` |
| Data pipeline design | Done | `architecture/04-data-pipeline.md` |
| MVP scope definition | Done | `architecture/05-mvp-scope.md` |
| Agentic architecture plan | Done | `architecture/06-agentic-architecture.md` |

---

## Phase 1: MVP Build — IN PROGRESS

### Backend: Core Infrastructure

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| FastAPI app + routing | Done | `src/main.py` | Health check, CORS, router setup |
| Configuration (env/settings) | Done | `src/core/config.py` | Pydantic settings, .env support |
| Custom exceptions | Done | `src/core/exceptions.py` | |
| Pydantic schemas (all models) | Done | `src/models/schemas.py` | 25+ models: datasets, chat, LLM, export |
| SQLite metadata database | Done | `src/storage/metadata_db.py` | Schema, migrations, connection manager |
| DuckDB analytical engine | Done | `src/storage/duckdb_manager.py` | Register Parquet, execute SQL, schema introspection |
| .gitignore (secrets protection) | Done | `.gitignore` | .env files excluded |
| Dockerfile | Done | `backend/Dockerfile` | Python 3.12, system deps for PDF/OCR |
| docker-compose.yml | Done | `docker-compose.yml` | Backend + frontend + worker + Redis |

### Backend: Data Ingestion

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| CSV ingester (encoding, delimiter, headers) | Done | `src/ingestion/csv_ingester.py` | chardet + clevercsv + pyarrow |
| Data normalizer (clean, type-coerce, Parquet) | Done | `src/ingestion/normalizer.py` | Column name cleaning, type inference |
| Excel ingester | Not started | — | Phase 2 |
| PDF ingester | Not started | — | Phase 2 |
| Database connector | Not started | — | Phase 2 |

### Backend: Data Profiling & Understanding

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| Statistical profiler | Done | `src/profiling/profiler.py` | Per-column stats, quality score, correlations |
| Semantic understanding (LLM) | In progress | `src/understanding/` | Column descriptions, semantic types |
| Insight generation (LLM) | In progress | `src/understanding/` | Auto-generated patterns and suggestions |

### Backend: LLM Layer

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| Claude provider | Done | `src/llm/providers.py` | Async, structured output via Instructor |
| OpenAI provider | Done | `src/llm/providers.py` | Async, structured output via Instructor |
| Ollama provider | Done | `src/llm/providers.py` | Async, local models |
| LLM orchestrator (routing + fallback) | Done | `src/llm/orchestrator.py` | Provider chain, capability-aware |
| Prompt templates (all tasks) | Done | `src/llm/prompts.py` | 6 prompt templates |

### Backend: Analytics Engine

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| SQL executor | Done | `src/analytics/sql_executor.py` | Execute + validate against DuckDB |
| Stats engine | Done | `src/analytics/stats_engine.py` | Descriptive, correlation, hypothesis, anomaly |
| Chart generator | Done | `src/analytics/chart_generator.py` | Plotly specs for 7 chart types |

### Backend: Conversation & Explainability

| Component | Status | File(s) | Notes |
|-----------|--------|---------|-------|
| Conversation engine | In progress | `src/conversation/` | Intent → plan → execute → respond |
| Confidence scorer | Done | `src/explainability/confidence.py` | 3-factor weighted scoring |
| Reasoning trace builder | In progress | — | |

### Backend: API Endpoints

| Endpoint | Status | File | Notes |
|----------|--------|------|-------|
| POST /datasets/upload | Done (basic) | `src/api/datasets.py` | Saves file, needs pipeline trigger |
| GET /datasets/ | Done | `src/api/datasets.py` | List all datasets |
| GET /datasets/:id | Done | `src/api/datasets.py` | Full detail + profile + insights |
| GET /datasets/:id/preview | Done | `src/api/datasets.py` | Sample rows via DuckDB |
| DELETE /datasets/:id | Done | `src/api/datasets.py` | Cascading delete |
| POST /chat/sessions | Done | `src/api/chat.py` | Create session |
| GET /chat/sessions | Done | `src/api/chat.py` | List sessions |
| GET /chat/sessions/:id | Done | `src/api/chat.py` | Session + messages |
| POST /chat/sessions/:id/messages | Stub | `src/api/chat.py` | Needs conversation engine |
| GET /config/llm | Done | `src/api/config.py` | |
| PUT /config/llm | Done | `src/api/config.py` | |
| POST /export/* | Stub | `src/api/export.py` | Placeholder |

### Backend: Pipeline & Tasks

| Component | Status | Notes |
|-----------|--------|-------|
| Celery task chain (parse → profile → understand → insights) | Not started | Needs wiring |
| WebSocket progress notifications | Not started | |
| SSE streaming for chat responses | Not started | |

### Frontend (Next.js)

| Component | Status | Notes |
|-----------|--------|-------|
| Next.js project initialization | Not started | |
| Upload page (drag-and-drop) | Not started | |
| Data overview panel | Not started | |
| Chat interface | Not started | |
| Explanation panel | Not started | |
| Chart rendering (Plotly) | Not started | |
| Settings page (LLM config) | Not started | |
| Dark/light mode | Not started | |

### Test Suite

| Test Category | Status | Notes |
|---------------|--------|-------|
| CSV ingestion tests | Not started | |
| Profiling accuracy tests | Not started | |
| SQL execution tests | Not started | |
| Conversation flow tests | Not started | |
| Confidence scoring tests | Not started | |
| API endpoint tests | Not started | |
| LLM provider tests | Not started | |
| End-to-end pipeline tests | Not started | |

---

## Skills Installed (10/10)

- [x] nextjs-app-router-patterns
- [x] tailwind-design-system
- [x] shadcn-ui
- [x] fastapi-templates
- [x] async-python-patterns
- [x] docker-expert
- [x] python-performance-optimization
- [x] typescript-advanced-types
- [x] data-visualization
- [x] prompt-engineering

## Ollama Models Available (5)

- [x] llama3.1:8b (default for dataGenie)
- [x] mistral:7b
- [x] qwen2.5:14b-instruct (strongest local)
- [x] llama3.2 (lightweight)
- [x] nomic-embed-text (embeddings)

---

## What's Needed to Reach "Runnable MVP"

1. **Conversation engine** — connect chat to LLM → SQL → results
2. **Understanding module** — LLM generates column descriptions + insights
3. **Celery pipeline** — wire upload → profile → understand → insights
4. **SSE streaming** — stream LLM responses to frontend
5. **Next.js frontend** — upload, overview, chat, explanation panels
6. **Test suite** — product-essential tests
7. **Integration** — docker-compose up brings everything up
