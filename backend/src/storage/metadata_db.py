"""SQLite metadata database for datasets, sessions, and configuration."""

import sqlite3
from contextlib import contextmanager
from collections.abc import Generator

from src.core.config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_name TEXT,
    row_count INTEGER,
    column_count INTEGER,
    size_bytes INTEGER,
    quality_score REAL,
    status TEXT DEFAULT 'processing',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dataset_tables (
    id TEXT PRIMARY KEY,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    parquet_path TEXT NOT NULL,
    row_count INTEGER,
    column_count INTEGER
);

CREATE TABLE IF NOT EXISTS columns (
    id TEXT PRIMARY KEY,
    table_id TEXT REFERENCES dataset_tables(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    data_type TEXT,
    semantic_type TEXT,
    description TEXT,
    description_confidence REAL,
    is_user_confirmed BOOLEAN DEFAULT FALSE,
    stats_json TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE CASCADE,
    title TEXT,
    message_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    chart_spec_json TEXT,
    plotly_spec_json TEXT,
    additional_charts_json TEXT,
    table_data_json TEXT,
    confidence_json TEXT,
    reasoning_trace_json TEXT,
    sql_query TEXT,
    follow_up_questions TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS database_connections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    db_type TEXT NOT NULL,
    connection_string TEXT NOT NULL,
    status TEXT DEFAULT 'connected',
    schema_info TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS llm_config (
    id TEXT PRIMARY KEY DEFAULT 'default',
    active_provider TEXT DEFAULT 'claude',
    claude_api_key TEXT,
    claude_model TEXT DEFAULT 'claude-sonnet-4-6',
    openai_api_key TEXT,
    openai_model TEXT DEFAULT 'gpt-4o',
    ollama_base_url TEXT DEFAULT 'http://localhost:11434',
    ollama_model TEXT DEFAULT 'llama3.1'
);
"""


def _migrate_messages_table(db) -> None:
    """Add new columns to messages table if they don't exist (for existing databases)."""
    existing = {row[1] for row in db.execute("PRAGMA table_info(messages)").fetchall()}
    migrations = {
        "plotly_spec_json": "ALTER TABLE messages ADD COLUMN plotly_spec_json TEXT",
        "additional_charts_json": "ALTER TABLE messages ADD COLUMN additional_charts_json TEXT",
        "confidence_json": "ALTER TABLE messages ADD COLUMN confidence_json TEXT",
    }
    for col, sql in migrations.items():
        if col not in existing:
            db.execute(sql)


def init_db() -> None:
    """Initialize the SQLite database with schema."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with get_db() as db:
        db.executescript(SCHEMA_SQL)
        # Ensure default LLM config exists
        db.execute(
            "INSERT OR IGNORE INTO llm_config (id) VALUES ('default')"
        )
        # Run migrations for existing databases
        _migrate_messages_table(db)


@contextmanager
def get_db() -> Generator[sqlite3.Connection]:
    """Get a database connection with WAL mode and foreign keys enabled."""
    conn = sqlite3.connect(str(settings.db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
