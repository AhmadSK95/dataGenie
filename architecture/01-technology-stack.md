# dataGenie — Technology Stack Selection

## Decision Framework

Each technology choice is evaluated against:
1. **Fitness for product requirements** (F1-F9)
2. **Developer experience** — fast iteration, good docs, active ecosystem
3. **Self-hosted deployment** — must run standalone without cloud dependencies
4. **Performance** — handle 100MB+ datasets with sub-10s query response
5. **LLM compatibility** — works with both cloud APIs and local Ollama

---

## Backend: Python (FastAPI)

### Choice: **Python 3.12+ with FastAPI**

| Factor | Assessment |
|--------|-----------|
| Data science ecosystem | Unmatched — PyArrow, Polars, DuckDB, scikit-learn, scipy all native |
| LLM libraries | Best support — LangChain, LlamaIndex, Instructor, Anthropic/OpenAI SDKs |
| PDF processing | Only viable option — Unstructured.io, Camelot, pytesseract all Python |
| Async support | FastAPI is async-native, critical for LLM streaming + file processing |
| Type safety | Pydantic v2 for strict schema validation throughout |
| Performance | Hot path via DuckDB/Polars (Rust/C++ under the hood), not pure Python |

### Why not alternatives?
- **Node.js/TypeScript**: Weak data science ecosystem, no DuckDB native, limited PDF tooling
- **Go/Rust**: Fast but immature data science, no LLM orchestration libraries, poor PDF support
- **Java/Scala**: Heavy, slow iteration, overkill for single-user self-hosted app

### Key Backend Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `fastapi` | 0.115+ | Async API framework |
| `uvicorn` | 0.34+ | ASGI server |
| `pydantic` | 2.10+ | Data validation, settings, API schemas |
| `python-multipart` | 0.0.18+ | File upload handling |
| `websockets` | 13+ | Real-time streaming for LLM responses |
| `celery` | 5.4+ | Background task queue (profiling, PDF processing) |
| `redis` | 5+ | Celery broker + caching layer |

---

## Frontend: Next.js (React)

### Choice: **Next.js 15 with React 19 + TypeScript**

| Factor | Assessment |
|--------|-----------|
| Rich chat UI | React component model ideal for chat + inline charts + expandable panels |
| Visualization | Plotly.js, Recharts, D3 all React-native |
| Real-time streaming | Server-Sent Events / WebSocket support for LLM token streaming |
| File handling | Drag-and-drop, progress bars, preview — well-supported |
| Desktop-quality UX | shadcn/ui + Tailwind for clean, minimal design system |
| Self-hosted | `next start` runs standalone, no Vercel dependency |

### Why not alternatives?
- **Svelte/SvelteKit**: Smaller ecosystem for data viz, fewer chart libraries
- **Vue/Nuxt**: Viable but React has more LLM/AI-oriented UI components
- **Plain React (Vite)**: Loses SSR, API routes, built-in optimizations
- **Streamlit/Gradio**: Fast to prototype but impossible to build production UI, can't customize chat + explanation panels

### Key Frontend Libraries

| Library | Purpose |
|---------|---------|
| `next` 15 | Framework (App Router) |
| `react` 19 | UI library |
| `typescript` 5.7+ | Type safety |
| `tailwindcss` 4 | Utility-first CSS |
| `shadcn/ui` | Component library (Radix primitives) |
| `plotly.js` / `react-plotly.js` | Interactive charts (bar, line, scatter, heatmap, box, pie) |
| `react-dropzone` | File upload drag-and-drop |
| `react-markdown` | Render LLM responses with formatting |
| `zustand` | Lightweight state management |
| `tanstack-query` | Server state / API caching |
| `lucide-react` | Icons |

---

## Data Processing Layer

### Choice: **DuckDB + Polars + PyArrow**

This is the analytical core — all data manipulation, SQL, aggregation, and statistical computation runs here.

| Component | Role |
|-----------|------|
| **Apache Arrow (PyArrow)** | Canonical in-memory format. All ingested data becomes Arrow tables. Zero-copy interop with DuckDB and Polars. |
| **Polars** | Fast DataFrame operations (Rust-based, Arrow-native). Used for transformations, profiling, cleaning. 10-100x faster than pandas. |
| **DuckDB** | Embedded analytical SQL engine. Executes generated SQL against data. Native Arrow/Parquet support. No server required. |
| **Parquet** | On-disk persistence format. Columnar, compressed, schema-preserving. |

### Data Flow
```
Raw File → PyArrow (parse) → Polars (clean/transform) → Parquet (persist) → DuckDB (query)
                                                                              ↑
                                                                         Arrow (in-memory)
```

### Why this stack?
- **DuckDB** is the only embeddable analytical SQL engine that runs in-process — perfect for self-hosted
- **Polars** is Arrow-native and avoids the pandas GIL bottleneck
- **Arrow** as interchange format means zero serialization overhead between components
- All three handle 100MB+ datasets efficiently on a single machine

---

## Data Ingestion Libraries

| Format | Primary Library | Fallback | Notes |
|--------|----------------|----------|-------|
| CSV | `pyarrow.csv` | `clevercsv` (dialect detection) | `chardet` for encoding detection |
| Excel | `openpyxl` | `fastexcel` (Rust, for speed) | Per-sheet Arrow tables |
| PDF | `unstructured` | `camelot` + `pytesseract` | Full pipeline: layout → tables → OCR → text |
| Database | `connectorx` | `sqlalchemy` | ConnectorX: fastest DB-to-Arrow path |

### PDF Processing Pipeline (Deep)
```
PDF Input
  ├─ Native PDF → unstructured.io (layout parsing → element classification)
  │    ├─ Tables → structured Arrow tables
  │    ├─ Text → markdown/plain text
  │    ├─ Images → description (via LLM vision if available)
  │    └─ Charts → description + extracted data points
  └─ Scanned PDF → pytesseract/PaddleOCR → then same pipeline
```

---

## LLM Integration

### Choice: **Instructor + direct API clients (no LangChain)**

| Component | Role |
|-----------|------|
| `anthropic` SDK | Claude API calls |
| `openai` SDK | OpenAI API calls |
| `ollama` Python client | Local LLM calls |
| `instructor` | Structured output extraction (Pydantic models from LLM responses) |
| `tiktoken` / `anthropic-tokenizer` | Token counting for context management |

### Why not LangChain?
- LangChain adds abstraction overhead without proportional value for our use case
- We need precise control over prompts, context windows, and streaming
- Instructor gives us structured outputs (Pydantic) without the chain/agent framework
- Direct API clients are simpler to debug and maintain
- Our LLM orchestration is custom (see architecture doc) — LangChain patterns don't fit

### Why Instructor?
- Forces LLM outputs into Pydantic models — type-safe, validated
- Works with Claude, GPT, and Ollama
- Handles retries on malformed outputs automatically
- Critical for: confidence scores, reasoning traces, column descriptions, query plans

---

## Statistical & ML Libraries

| Library | Purpose |
|---------|---------|
| `scipy` | Hypothesis testing, distributions, statistical tests |
| `scikit-learn` | Clustering (KMeans, DBSCAN), regression, anomaly detection (IsolationForest) |
| `statsmodels` | Time series, regression diagnostics, ANOVA |
| `numpy` | Numerical computation foundation |

---

## Storage & State

| Component | Purpose |
|-----------|---------|
| **Parquet files** | Dataset persistence (columnar, compressed) |
| **SQLite** | Application metadata (datasets, sessions, settings, semantic models) |
| **Redis** | Task queue broker (Celery) + response caching |
| **File system** | Uploaded files, exported reports, chart images |

### Why SQLite for app metadata?
- Zero-configuration, self-hosted friendly
- Single file, easy backup/deletion
- More than sufficient for single-user app metadata
- No additional server process

---

## Export & Reporting

| Library | Purpose |
|---------|---------|
| `plotly` (backend) | Generate chart images (PNG/SVG via kaleido) |
| `kaleido` | Plotly static image export engine |
| `openpyxl` | Excel export |
| `reportlab` or `weasyprint` | PDF report generation |

---

## Development & Tooling

| Tool | Purpose |
|------|---------|
| `uv` | Python package manager (fast, replaces pip/poetry) |
| `pnpm` | Node.js package manager (fast, disk-efficient) |
| `ruff` | Python linter + formatter (replaces black/isort/flake8) |
| `mypy` | Python type checking |
| `pytest` | Python testing |
| `eslint` + `prettier` | Frontend linting/formatting |
| `vitest` | Frontend testing |
| `docker` + `docker-compose` | Self-hosted deployment packaging |

---

## Deployment

### Self-Hosted Architecture
```
docker-compose.yml
  ├─ datagenie-backend (FastAPI + Uvicorn)
  ├─ datagenie-frontend (Next.js)
  ├─ datagenie-worker (Celery worker)
  └─ redis (broker/cache)
```

### System Requirements (minimum)
- 4 CPU cores, 8GB RAM (16GB recommended)
- 10GB disk (plus dataset storage)
- Docker 24+ with Compose v2
- Optional: Ollama installed separately for local LLMs

---

## Version Summary

| Component | Technology | Version |
|-----------|-----------|---------|
| Language (backend) | Python | 3.12+ |
| Framework (backend) | FastAPI | 0.115+ |
| Language (frontend) | TypeScript | 5.7+ |
| Framework (frontend) | Next.js | 15 |
| Data engine | DuckDB | 1.2+ |
| DataFrame | Polars | 1.20+ |
| In-memory format | Apache Arrow | 18+ |
| LLM structured output | Instructor | 1.7+ |
| Task queue | Celery | 5.4+ |
| Cache/broker | Redis | 7+ |
| App metadata DB | SQLite | 3.45+ |
| Persistence format | Parquet | (via PyArrow) |
| Container | Docker | 24+ |
