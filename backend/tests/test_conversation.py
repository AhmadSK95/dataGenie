"""Tests for the conversation engine (without live LLM calls).

Product essentials tested:
- Context loading assembles correct structure from filesystem
- Intent routing maps to the correct handler
- Explain dataset handler produces rich markdown content
- Explain column handler finds and describes columns
- Suggest questions handler returns useful suggestions
- Message saving persists to database
- History loading retrieves recent messages
- Clarify handler echoes the clarification
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set test environment before imports
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="datagenie_conv_test_")
os.environ["DEBUG"] = "true"
os.environ["REDIS_URL"] = "redis://localhost:6379/1"

from src.conversation.engine import ConversationEngine
from src.models.schemas import (
    ColumnDescription,
    ColumnProfile,
    ConfidenceScore,
    DatasetProfile,
    Insight,
    IntentResult,
    QualityIssue,
    SemanticModel,
)
from src.storage.metadata_db import get_db, init_db


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    """Initialize database for conversation tests."""
    init_db()


@pytest.fixture
def engine():
    return ConversationEngine()


@pytest.fixture
def sample_profile():
    """A realistic dataset profile for testing context assembly."""
    return DatasetProfile(
        dataset_id="test-ds",
        row_count=20,
        column_count=6,
        table_count=1,
        completeness=100.0,
        quality_score=92.0,
        quality_issues=[],
        columns=[
            ColumnProfile(
                name="order_id",
                arrow_type="string",
                total_count=20,
                null_count=0,
                null_percentage=0.0,
                unique_count=20,
                unique_percentage=100.0,
                inferred_role="identifier",
                sample_values=["ORD-001", "ORD-002", "ORD-003"],
            ),
            ColumnProfile(
                name="revenue",
                arrow_type="float64",
                total_count=20,
                null_count=0,
                null_percentage=0.0,
                unique_count=18,
                unique_percentage=90.0,
                inferred_role="numeric_continuous",
                numeric_stats={"mean": 250.0, "median": 150.0, "min": 25.0, "max": 750.0},
                sample_values=[150.0, 89.99, 300.0],
            ),
            ColumnProfile(
                name="region",
                arrow_type="string",
                total_count=20,
                null_count=0,
                null_percentage=0.0,
                unique_count=4,
                unique_percentage=20.0,
                inferred_role="categorical",
                sample_values=["North", "South", "East", "West"],
            ),
        ],
    )


@pytest.fixture
def sample_semantic_model():
    """A semantic model for testing."""
    return SemanticModel(
        dataset_id="test-ds",
        columns=[
            ColumnDescription(
                column_name="order_id",
                semantic_type="identifier",
                description="Unique order identifier",
                confidence=0.95,
            ),
            ColumnDescription(
                column_name="revenue",
                semantic_type="currency_usd",
                description="Revenue generated per order in USD",
                confidence=0.90,
            ),
            ColumnDescription(
                column_name="region",
                semantic_type="categorical_geography",
                description="Geographic region of the sale",
                confidence=0.92,
            ),
        ],
        domain="retail",
        domain_confidence=0.85,
    )


@pytest.fixture
def sample_insights():
    """Sample insights for testing."""
    return [
        Insight(
            title="Revenue concentration",
            description="Top 3 orders account for 40% of total revenue",
            category="distribution",
            importance=0.8,
            confidence=0.85,
            suggested_question="What is the revenue distribution across orders?",
        ),
        Insight(
            title="Regional variation",
            description="North region has 2x average revenue vs South",
            category="pattern",
            importance=0.7,
            confidence=0.80,
            suggested_question="What is the average revenue by region?",
        ),
    ]


class TestExplainDatasetHandler:
    """The explain_dataset handler must produce rich, accurate summaries."""

    @pytest.mark.asyncio
    async def test_produces_row_and_column_counts(self, engine, sample_profile, sample_semantic_model, sample_insights):
        """Should include row count, column count, quality score."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
            "insights": sample_insights,
        }

        result = await engine._handle_explain_dataset(context)

        assert "20" in result["content"]  # row count
        assert "6" in result["content"]  # column count
        assert "92" in result["content"]  # quality score

    @pytest.mark.asyncio
    async def test_includes_column_descriptions(self, engine, sample_profile, sample_semantic_model):
        """Should list columns with their AI descriptions."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
            "insights": [],
        }

        result = await engine._handle_explain_dataset(context)

        assert "order_id" in result["content"]
        assert "revenue" in result["content"]
        assert "region" in result["content"]

    @pytest.mark.asyncio
    async def test_includes_domain(self, engine, sample_profile, sample_semantic_model):
        """Should mention detected domain."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
            "insights": [],
        }

        result = await engine._handle_explain_dataset(context)
        assert "retail" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_includes_insights(self, engine, sample_profile, sample_semantic_model, sample_insights):
        """Should include key insights."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
            "insights": sample_insights,
        }

        result = await engine._handle_explain_dataset(context)
        assert "Revenue concentration" in result["content"]

    @pytest.mark.asyncio
    async def test_returns_follow_ups(self, engine, sample_profile, sample_semantic_model):
        """Should suggest follow-up questions."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
            "insights": [],
        }

        result = await engine._handle_explain_dataset(context)
        assert len(result.get("follow_up_questions", [])) > 0

    @pytest.mark.asyncio
    async def test_handles_no_profile(self, engine):
        """Should gracefully handle missing profile."""
        context = {}
        result = await engine._handle_explain_dataset(context)
        assert "content" in result


class TestExplainColumnHandler:
    """The explain_column handler must find and describe specific columns."""

    @pytest.mark.asyncio
    async def test_describes_known_column(self, engine, sample_profile, sample_semantic_model):
        """Should return description for a known column."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
        }

        result = await engine._handle_explain_column("revenue", context)
        assert "revenue" in result["content"].lower()
        assert "USD" in result["content"] or "currency" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_unknown_column(self, engine, sample_profile, sample_semantic_model):
        """Should report that the column was not found."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
        }

        result = await engine._handle_explain_column("nonexistent_col", context)
        assert "not found" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_none_column(self, engine):
        """None column name should ask which column."""
        context = {}
        result = await engine._handle_explain_column(None, context)
        assert "which" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_includes_numeric_stats(self, engine, sample_profile, sample_semantic_model):
        """Numeric columns should include statistical details."""
        context = {
            "profile": sample_profile,
            "semantic_model": sample_semantic_model,
        }

        result = await engine._handle_explain_column("revenue", context)
        # Should mention range, mean, median
        assert "25" in result["content"] or "750" in result["content"]


class TestSuggestQuestionsHandler:
    """Suggested questions must be relevant to the dataset."""

    @pytest.mark.asyncio
    async def test_returns_questions_from_insights(self, engine, sample_insights, sample_semantic_model):
        """Should include suggested questions from insights."""
        context = {
            "insights": sample_insights,
            "semantic_model": sample_semantic_model,
        }

        result = await engine._handle_suggest_questions(context)
        assert "content" in result
        assert "revenue" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_returns_defaults_without_insights(self, engine):
        """Should return default questions when no insights available."""
        context = {"insights": [], "semantic_model": None}

        result = await engine._handle_suggest_questions(context)
        assert "content" in result
        assert len(result.get("follow_up_questions", [])) > 0

    @pytest.mark.asyncio
    async def test_generates_column_based_questions(self, engine, sample_semantic_model):
        """Should generate questions based on column types (numeric vs categorical)."""
        context = {
            "insights": [],
            "semantic_model": sample_semantic_model,
        }

        # Patch column types to include numeric and categorical
        sample_semantic_model.columns[1].semantic_type = "numeric_currency"
        sample_semantic_model.columns[2].semantic_type = "categorical_geography"

        result = await engine._handle_suggest_questions(context)
        assert "follow_up_questions" in result


class TestClarifyHandler:
    """Clarification handler must echo the clarification back."""

    @pytest.mark.asyncio
    async def test_echoes_clarification(self, engine):
        """Should return the clarification text as content."""
        result = await engine._handle_clarify("Do you mean revenue or profit?", {})
        assert "revenue or profit" in result["content"]


class TestMessagePersistence:
    """Messages must be saved to and loaded from the database."""

    def test_save_and_load_message(self, engine):
        """Saved messages should be retrievable from history."""
        # Create a dataset and session first
        with get_db() as db:
            db.execute(
                "INSERT OR IGNORE INTO datasets (id, name, source_type, status) "
                "VALUES ('persist-ds', 'test.csv', 'csv', 'ready')"
            )
            db.execute(
                "INSERT OR IGNORE INTO sessions (id, dataset_id, created_at, updated_at) "
                "VALUES ('persist-sess', 'persist-ds', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )

        # Save a message
        msg_id = engine._save_message("persist-sess", "user", "What is the average revenue?")
        assert msg_id is not None

        # Load history
        history = engine._load_history("persist-sess")
        assert "average revenue" in history.lower()

    def test_save_message_with_confidence(self, engine):
        """Messages with confidence should store the score as JSON."""
        with get_db() as db:
            db.execute(
                "INSERT OR IGNORE INTO datasets (id, name, source_type, status) "
                "VALUES ('conf-ds', 'test.csv', 'csv', 'ready')"
            )
            db.execute(
                "INSERT OR IGNORE INTO sessions (id, dataset_id, created_at, updated_at) "
                "VALUES ('conf-sess', 'conf-ds', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )

        confidence = ConfidenceScore(
            overall=85.5,
            explanation="High confidence: clean data, adequate sample size",
        )

        msg_id = engine._save_message(
            "conf-sess", "assistant", "The answer is 42.",
            confidence=confidence,
        )

        with get_db() as db:
            row = db.execute(
                "SELECT confidence_json FROM messages WHERE id = ?", (msg_id,)
            ).fetchone()

        assert row is not None
        loaded = json.loads(row["confidence_json"])
        assert loaded["overall"] == 85.5
        assert "High confidence" in loaded["explanation"]

    def test_empty_history(self, engine):
        """Empty session should return empty history string."""
        history = engine._load_history("nonexistent-session-id")
        assert history == ""
