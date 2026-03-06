# dataGenie

AI-powered data analytics platform that lets you upload datasets and explore them through natural language conversation. Ask questions in plain English and get answers with SQL queries, statistical analysis, and interactive Plotly charts.

## Features

- **Multi-format ingestion** — CSV, Excel (multi-sheet), PDF (table extraction), database connectors
- **Automatic profiling** — Statistical fingerprinting, data quality scoring, missing value detection
- **Semantic understanding** — LLM-powered column descriptions, relationship detection, domain classification
- **Natural language queries** — Ask questions like "Show me revenue trends by region" and get results
- **Agentic analysis** — Complex queries are decomposed and answered by 5 specialist agents (Data Quality, Statistical, Visualization, Explanation, Verification)
- **Interactive charts** — Plotly visualizations (bar, line, scatter, histogram, box, heatmap, pie)
- **Explainability** — Confidence scores, reasoning traces, SQL queries shown for transparency
- **Multi-provider LLM** — Claude, OpenAI, and Ollama with automatic fallback
- **Export** — Charts (PNG/SVG), data (CSV/Excel), and full PDF reports

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI (Python 3.12), async/await |
| Frontend | Next.js 16, React 19, TypeScript |
| UI | shadcn/ui, Tailwind CSS 4 |
| State | Zustand |
| Charts | Plotly.js via react-plotly.js |
| Metadata DB | SQLite |
| Analytics DB | DuckDB |
| Data Format | Apache Parquet (via PyArrow) |
| LLM | Anthropic Claude, OpenAI, Ollama |
| Task Queue | Celery + Redis |
| Containerization | Docker Compose |

## Project Structure

```
dataGenie/
├── backend/
│   ├── src/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── api/                    # Route handlers (datasets, chat, config, export)
│   │   ├── agent/                  # Agentic system (orchestrator + 5 specialists)
│   │   ├── analytics/              # SQL executor, stats engine, chart generator
│   │   ├── conversation/           # Intent classification & response assembly
│   │   ├── ingestion/              # CSV, Excel, PDF, database ingesters
│   │   ├── llm/                    # Multi-provider LLM layer with fallback
│   │   ├── profiling/              # Statistical data profiler
│   │   ├── understanding/          # Semantic engine & insight generator
│   │   ├── explainability/         # Confidence scoring
│   │   ├── export/                 # Chart, data, and report exporters
│   │   ├── storage/                # SQLite metadata + DuckDB manager
│   │   ├── tasks/                  # Celery async pipeline
│   │   ├── core/                   # Config & exceptions
│   │   └── models/                 # Pydantic schemas (25+ models)
│   ├── tests/                      # 448 tests (pytest)
│   ├── scripts/                    # Benchmark utilities
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/
│   ├── src/
│   │   ├── app/                    # Next.js pages (home, settings)
│   │   ├── components/             # React components (chat, upload, data views)
│   │   │   └── ui/                 # shadcn/ui primitives (15 components)
│   │   └── lib/                    # API client, Zustand store, utils
│   ├── Dockerfile
│   └── package.json
├── architecture/                   # Design documents (6 docs)
├── research/                       # Market research & requirements (5 docs)
├── docker-compose.yml              # Full stack orchestration
└── PROGRESS.md                     # Development progress tracker
```

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js 22+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- At least one LLM provider configured (Claude, OpenAI, or Ollama)

### Backend Setup

```bash
cd backend

# Create environment file
cp .env.example .env
# Edit .env and add your API keys (ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.)

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Start the server
uvicorn src.main:app --reload --port 8000
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

The frontend runs at `http://localhost:3000` and proxies API requests to `http://localhost:8000`.

### Docker (Full Stack)

```bash
# Configure backend secrets
cp backend/.env.example backend/.env
# Edit backend/.env with your API keys

# Start all services
docker compose up --build
```

This starts:
- **Backend** (FastAPI) — `http://localhost:8000`
- **Frontend** (Next.js) — `http://localhost:3000`
- **Worker** (Celery) — async task processing
- **Redis** — message broker

### Optional: Ollama (Local LLM)

```bash
# Install Ollama (https://ollama.ai)
ollama pull llama3.1:8b

# Set in backend/.env:
# DEFAULT_LLM_PROVIDER=ollama
# OLLAMA_BASE_URL=http://localhost:11434
# OLLAMA_MODEL=llama3.1
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check |
| `POST` | `/api/v1/datasets/upload` | Upload dataset (CSV, Excel, PDF) |
| `GET` | `/api/v1/datasets/` | List all datasets |
| `GET` | `/api/v1/datasets/{id}` | Get dataset details + profile |
| `GET` | `/api/v1/datasets/{id}/preview` | Preview sample rows |
| `DELETE` | `/api/v1/datasets/{id}` | Delete dataset |
| `POST` | `/api/v1/chat/sessions` | Create conversation session |
| `GET` | `/api/v1/chat/sessions` | List sessions |
| `GET` | `/api/v1/chat/sessions/{id}` | Get session with messages |
| `POST` | `/api/v1/chat/sessions/{id}/messages` | Send message & get AI response |
| `GET` | `/api/v1/config/llm` | Get LLM provider config |
| `PUT` | `/api/v1/config/llm` | Update LLM provider |

## Running Tests

```bash
cd backend
source .venv/bin/activate
pytest tests/ -v
```

All 448 tests pass covering ingestion, profiling, analytics, agents, conversation, LLM providers, export, API endpoints, and resilience.

## Architecture

The system follows a **hybrid routing** pattern:

1. **Simple queries** take the fast path: Intent Classification → Query Plan → SQL Execution → Response
2. **Complex queries** use the **Orchestrator Agent** which decomposes questions into sub-tasks and delegates to 5 parallel specialist agents (Data Quality, Statistical, Visualization, Explanation, Verification)

Each specialist uses a **ReAct loop** (Reason → Act → Observe) with access to 17 tools wrapping the analytics engine. Results are synthesized into a unified response with charts, explanations, and confidence scores.

For detailed design documentation, see the `architecture/` directory.

## License

Private — All rights reserved.
