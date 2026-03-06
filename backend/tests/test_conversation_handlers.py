"""Tests for Phase 2/3 conversation handlers.

Tests the 4 new intent handlers and the complexity-based query router:
- _handle_trend_analysis: trend detection on numeric time series
- _handle_anomaly_detection: IQR-based anomaly detection
- _handle_segmentation: K-Means clustering
- _handle_cross_table: JOIN queries across multi-table datasets
- _route_query: complexity-based routing to direct vs agent path
"""

import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set test environment before imports
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="datagenie_handler_test_")
os.environ["DEBUG"] = "true"
os.environ["REDIS_URL"] = "redis://localhost:6379/1"

from src.conversation.engine import ConversationEngine
from src.models.schemas import (
    ChartSpec,
    ColumnUsage,
    ComplexityAssessment,
    ConfidenceScore,
    DatasetProfile,
    QueryPlan,
    ReasoningTrace,
)
from src.storage.metadata_db import init_db


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    """Initialize database for handler tests."""
    init_db()


@pytest.fixture
def engine():
    return ConversationEngine()


@pytest.fixture
def mock_context():
    return {
        "profile": DatasetProfile(
            dataset_id="test",
            row_count=100,
            column_count=5,
            table_count=1,
            completeness=95,
            quality_score=85,
        ),
        "schema_summary": "col1 (int), col2 (float), col3 (string)",
        "schema_detail": "- col1 | int64 | identifier\n- col2 | float64 | metric",
        "history_summary": "",
        "available_tables": ["ds_test_main"],
    }


def _make_query_plan(**overrides):
    defaults = {
        "interpretation": "Test interpretation",
        "columns_used": [ColumnUsage(name="col2", reason="metric")],
        "sql": "SELECT col1, col2 FROM ds_test_main",
        "method": "descriptive",
        "method_rationale": "Direct query",
        "assumptions": ["Data is clean"],
        "limitations": ["Limited sample"],
    }
    defaults.update(overrides)
    return QueryPlan(**defaults)


def _make_sql_result(rows=None, columns=None):
    if rows is None:
        rows = [{"col1": i, "col2": float(i * 10)} for i in range(1, 11)]
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    return {"rows": rows, "columns": columns, "row_count": len(rows)}


# =============================================================================
# A. _handle_trend_analysis
# =============================================================================


class TestHandleTrendAnalysis:
    """Tests for _handle_trend_analysis handler."""

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_happy_path(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Numeric data → calls stats_engine.trend_analysis → returns trend summary with line chart."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.trend_analysis.return_value = {
            "direction": "increasing",
            "r_squared": 0.85,
            "slope": 2.5,
        }
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Revenue shows an upward trend."))
        mock_confidence.return_value = ConfidenceScore(overall=75, explanation="Good fit")

        result = await engine._handle_trend_analysis("Show revenue trend", mock_context, "test")

        assert "content" in result
        assert result["content"] == "Revenue shows an upward trend."
        mock_stats.trend_analysis.assert_called_once()

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_no_data_returns_message(self, mock_sql, mock_llm, engine, mock_context):
        """No data returned from SQL → returns 'No data available' message."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = {"rows": [], "columns": [], "row_count": 0}

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert "No data available" in result["content"]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_no_numeric_column_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """No numeric column found → falls back to _handle_query."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = {
            "rows": [{"name": "Alice"}, {"name": "Bob"}],
            "columns": ["name"],
            "row_count": 2,
        }
        # _handle_query will be called which also needs mocks
        mock_sql.validate_sql.return_value = (True, None)
        mock_sql.get_row_count.return_value = 100
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Fallback result"))

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback result"}
            result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert result["content"] == "Fallback result"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    async def test_trend_error_falls_back(self, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """stats_engine.trend_analysis returns error → falls back to _handle_query."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_stats.trend_analysis.return_value = {"error": "Insufficient data"}

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_sql_fails_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """SQL execution fails → falls back to _handle_query."""
        from src.core.exceptions import SQLExecutionError

        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.side_effect = SQLExecutionError("Table not found")

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_chart_is_line(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify chart is ChartSpec(chart_type='line')."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.trend_analysis.return_value = {"direction": "stable", "r_squared": 0.5, "slope": 0.1}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Stable trend."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert result["chart"].chart_type == "line"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_confidence_method_trend_linear(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify confidence uses method 'trend_linear'."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.trend_analysis.return_value = {"direction": "up", "r_squared": 0.9, "slope": 3.0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Up."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        mock_confidence.assert_called_once()
        assert mock_confidence.call_args.kwargs["method"] == "trend_linear"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_reasoning_includes_trend_info(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify reasoning trace includes trend direction and R²."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.trend_analysis.return_value = {"direction": "increasing", "r_squared": 0.88, "slope": 2.0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Trend up."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert "increasing" in result["reasoning"].computation_description
        assert "0.880" in result["reasoning"].computation_description

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_multiple_numeric_picks_first(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Multiple numeric columns → picks first one for trend analysis."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"name": f"item{i}", "price": float(i * 10), "quantity": i} for i in range(1, 11)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["name", "price", "quantity"], "row_count": 10}
        mock_sql.get_row_count.return_value = 100
        mock_stats.trend_analysis.return_value = {"direction": "up", "r_squared": 0.7, "slope": 1.0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Price trending up."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        # Should have used "price" values (first numeric column)
        call_args = mock_stats.trend_analysis.call_args[0][0]
        assert call_args == [float(i * 10) for i in range(1, 11)]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_large_dataset(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Large dataset (>1000 rows) → still works."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"id": i, "value": float(i)} for i in range(1, 1001)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "value"], "row_count": 1000}
        mock_sql.get_row_count.return_value = 5000
        mock_stats.trend_analysis.return_value = {"direction": "increasing", "r_squared": 0.99, "slope": 1.0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Strong trend."))
        mock_confidence.return_value = ConfidenceScore(overall=90, explanation="Great")

        result = await engine._handle_trend_analysis("Show trend", mock_context, "test")

        assert "content" in result
        assert result["chart"] is not None


# =============================================================================
# B. _handle_anomaly_detection
# =============================================================================


class TestHandleAnomalyDetection:
    """Tests for _handle_anomaly_detection handler."""

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_happy_path(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Happy path: calls stats_engine.detect_anomalies on each numeric col."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [5], "count": 1}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Found 1 anomaly in col2."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert "content" in result
        assert "anomaly" in result["content"].lower() or "Found" in result["content"]
        mock_stats.detect_anomalies.assert_called()

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_no_numeric_columns_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """No numeric columns → falls back to query."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = {
            "rows": [{"name": "Alice"}, {"name": "Bob"}],
            "columns": ["name"],
            "row_count": 2,
        }

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_sql_fails_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """SQL fails → falls back to query."""
        from src.core.exceptions import SQLExecutionError

        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.side_effect = SQLExecutionError("Error")

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_no_rows_returns_message(self, mock_sql, mock_llm, engine, mock_context):
        """No rows → returns 'No data available'."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = {"rows": [], "columns": [], "row_count": 0}

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert "No data available" in result["content"]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_multiple_numeric_columns_analyzes_up_to_5(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Multiple numeric columns → analyzes up to 5."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0, "g": 7.0}]
        mock_sql.execute.return_value = {
            "rows": rows,
            "columns": ["a", "b", "c", "d", "e", "f", "g"],
            "row_count": 1,
        }
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="No anomalies found."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        # Should have been called 5 times (capped at 5)
        assert mock_stats.detect_anomalies.call_count == 5

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_confidence_method_anomaly_iqr(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify confidence uses method 'anomaly_iqr'."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Clean."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        mock_confidence.assert_called_once()
        assert mock_confidence.call_args.kwargs["method"] == "anomaly_iqr"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_llm_receives_anomaly_prompt(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify LLM receives ANOMALY_DETECTION_PROMPT."""
        from src.llm.prompts import ANOMALY_DETECTION_PROMPT

        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Clean."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        # The first complete call should use ANOMALY_DETECTION_PROMPT
        call_args = mock_llm.complete.call_args_list[0]
        messages = call_args.kwargs.get("messages", call_args.args[0] if call_args.args else None)
        assert messages[0]["content"] == ANOMALY_DETECTION_PROMPT

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_result_includes_result_table(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Result includes result_table."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Clean."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert "result_table" in result
        assert len(result["result_table"]) > 0

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_reasoning_method_chosen(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify reasoning has method_chosen='anomaly_iqr'."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Clean."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert result["reasoning"].method_chosen == "anomaly_iqr"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_empty_anomaly_results_still_returns_summary(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Empty anomaly results → still returns summary."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.return_value = 100
        mock_stats.detect_anomalies.return_value = {"anomalies": [], "count": 0}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="No anomalies detected."))
        mock_confidence.return_value = ConfidenceScore(overall=85, explanation="Clean data")

        result = await engine._handle_anomaly_detection("Find anomalies", mock_context, "test")

        assert "content" in result
        assert result["content"] == "No anomalies detected."


# =============================================================================
# C. _handle_segmentation
# =============================================================================


class TestHandleSegmentation:
    """Tests for _handle_segmentation handler."""

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_happy_path(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Happy path: calls stats_engine.kmeans_clustering → returns summary."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"id": i, "score": float(i * 10), "age": float(20 + i)} for i in range(1, 21)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "score", "age"], "row_count": 20}
        mock_sql.get_row_count.return_value = 100
        mock_stats.kmeans_clustering.return_value = {
            "n_clusters": 2,
            "silhouette_score": 0.65,
            "cluster_sizes": [10, 10],
        }
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Found 2 segments."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_segmentation("Segment customers", mock_context, "test")

        assert "content" in result
        assert "2 segments" in result["content"]
        mock_stats.kmeans_clustering.assert_called_once()

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_insufficient_data(self, mock_sql, mock_llm, engine, mock_context):
        """Not enough data (<5 rows) → returns insufficient data message."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = {
            "rows": [{"id": 1, "val": 10.0}, {"id": 2, "val": 20.0}],
            "columns": ["id", "val"],
            "row_count": 2,
        }

        result = await engine._handle_segmentation("Segment data", mock_context, "test")

        assert "Not enough data" in result["content"]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_no_numeric_columns_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """No numeric columns → falls back to query."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"name": f"item{i}"} for i in range(10)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["name"], "row_count": 10}

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_segmentation("Segment data", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    async def test_clustering_error_falls_back(self, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Clustering returns error → falls back to query."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"id": i, "val": float(i)} for i in range(10)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "val"], "row_count": 10}
        mock_stats.kmeans_clustering.return_value = {"error": "Convergence failed"}

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_segmentation("Segment data", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    async def test_sql_fails_falls_back(self, mock_sql, mock_llm, engine, mock_context):
        """SQL fails → falls back to query."""
        from src.core.exceptions import SQLExecutionError

        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.side_effect = SQLExecutionError("Error")

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Fallback"}
            result = await engine._handle_segmentation("Segment data", mock_context, "test")

        assert result["content"] == "Fallback"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_n_clusters_formula(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify n_clusters = min(max(2, len/10), 5)."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        # 30 rows → n_clusters = min(max(2, 30/10), 5) = min(3, 5) = 3
        rows = [{"id": i, "val": float(i)} for i in range(30)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "val"], "row_count": 30}
        mock_sql.get_row_count.return_value = 100
        mock_stats.kmeans_clustering.return_value = {
            "n_clusters": 3,
            "silhouette_score": 0.5,
            "cluster_sizes": [10, 10, 10],
        }
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="3 clusters."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        await engine._handle_segmentation("Segment data", mock_context, "test")

        call_kwargs = mock_stats.kmeans_clustering.call_args
        assert call_kwargs.kwargs.get("n_clusters") == 3 or call_kwargs[1].get("n_clusters") == 3

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_confidence_method_segmentation_kmeans(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify confidence uses method 'segmentation_kmeans'."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"id": i, "val": float(i)} for i in range(10)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "val"], "row_count": 10}
        mock_sql.get_row_count.return_value = 100
        mock_stats.kmeans_clustering.return_value = {"n_clusters": 2, "silhouette_score": 0.5, "cluster_sizes": [5, 5]}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Segments."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        await engine._handle_segmentation("Segment data", mock_context, "test")

        mock_confidence.assert_called_once()
        assert mock_confidence.call_args.kwargs["method"] == "segmentation_kmeans"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.stats_engine")
    @patch("src.conversation.engine.compute_confidence")
    async def test_reasoning_includes_silhouette(self, mock_confidence, mock_stats, mock_sql, mock_llm, engine, mock_context):
        """Verify reasoning includes silhouette score."""
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        rows = [{"id": i, "val": float(i)} for i in range(10)]
        mock_sql.execute.return_value = {"rows": rows, "columns": ["id", "val"], "row_count": 10}
        mock_sql.get_row_count.return_value = 100
        mock_stats.kmeans_clustering.return_value = {"n_clusters": 2, "silhouette_score": 0.72, "cluster_sizes": [5, 5]}
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="2 segments."))
        mock_confidence.return_value = ConfidenceScore(overall=75, explanation="OK")

        result = await engine._handle_segmentation("Segment data", mock_context, "test")

        assert "0.72" in result["reasoning"].computation_description


# =============================================================================
# D. _handle_cross_table
# =============================================================================


class TestHandleCrossTable:
    """Tests for _handle_cross_table handler."""

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_happy_path_multi_view(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Multi-view dataset → LLM generates JOIN query → executes."""
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_orders", "ds_test_customers"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "order_id", "type": "int"}, {"name": "customer_id", "type": "int"}, {"name": "amount", "type": "float"}],
            [{"name": "customer_id", "type": "int"}, {"name": "name", "type": "string"}],
        ]
        plan = _make_query_plan(sql="SELECT c.name, SUM(o.amount) FROM ds_test_orders o JOIN ds_test_customers c ON o.customer_id = c.customer_id GROUP BY c.name")
        mock_llm.complete_structured = AsyncMock(return_value=plan)
        mock_sql.execute.return_value = _make_sql_result(
            rows=[{"name": "Alice", "total": 500.0}, {"name": "Bob", "total": 300.0}]
        )
        mock_sql.get_row_count.side_effect = [50, 20]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Alice has the highest total."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="Good join")

        result = await engine._handle_cross_table("Compare customer spending", mock_context, "test")

        assert "content" in result
        assert result["confidence"] is not None

    @pytest.mark.asyncio
    @patch("src.conversation.engine.duckdb_manager")
    async def test_single_view_falls_back(self, mock_duckdb, engine, mock_context):
        """Only one view → falls back to regular _handle_query."""
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_main"]

        with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
            mock_handle.return_value = {"content": "Single table result"}
            result = await engine._handle_cross_table("Query data", mock_context, "test")

        assert result["content"] == "Single table result"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    async def test_cross_table_sql_fails(self, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Cross-table SQL fails → returns error with available table names."""
        from src.core.exceptions import SQLExecutionError

        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_orders", "ds_test_customers"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan(sql="SELECT * FROM bad_join"))
        mock_sql.execute.side_effect = SQLExecutionError("Join failed")

        result = await engine._handle_cross_table("Join tables", mock_context, "test")

        assert "failed" in result["content"].lower()
        assert "ds_test_orders" in result["content"]
        assert "ds_test_customers" in result["content"]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_uses_cross_table_prompt(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Verify uses CROSS_TABLE_PROMPT."""
        from src.llm.prompts import CROSS_TABLE_PROMPT

        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_a", "ds_test_b"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.side_effect = [50, 50]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Joined."))
        mock_confidence.return_value = ConfidenceScore(overall=75, explanation="OK")

        await engine._handle_cross_table("Join tables", mock_context, "test")

        call_args = mock_llm.complete_structured.call_args
        messages = call_args.kwargs.get("messages", call_args.args[0] if call_args.args else None)
        assert CROSS_TABLE_PROMPT in messages[0]["content"]

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_confidence_method_cross_table_join(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Verify confidence uses method 'cross_table_join'."""
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_a", "ds_test_b"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.side_effect = [50, 50]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Joined."))
        mock_confidence.return_value = ConfidenceScore(overall=75, explanation="OK")

        await engine._handle_cross_table("Join tables", mock_context, "test")

        mock_confidence.assert_called_once()
        assert mock_confidence.call_args.kwargs["method"] == "cross_table_join"

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_chart_from_plan_visualization(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Chart from plan.visualization populated with result data."""
        chart = ChartSpec(chart_type="bar", x_column="name", y_column="total", title="Spending")
        plan = _make_query_plan(visualization=chart)
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_a", "ds_test_b"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=plan)
        result_rows = [{"name": "Alice", "total": 500.0}]
        mock_sql.execute.return_value = {"rows": result_rows, "columns": ["name", "total"], "row_count": 1}
        mock_sql.get_row_count.side_effect = [50, 50]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Chart ready."))
        mock_confidence.return_value = ConfidenceScore(overall=80, explanation="OK")

        result = await engine._handle_cross_table("Chart spending", mock_context, "test")

        assert result["chart"] is not None
        assert result["chart"].data == result_rows

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_views_with_schemas_passed_to_llm(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Views with schemas correctly passed to LLM."""
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_orders", "ds_test_products"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "order_id", "type": "int"}, {"name": "product_id", "type": "int"}],
            [{"name": "product_id", "type": "int"}, {"name": "name", "type": "string"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.side_effect = [100, 50]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Done."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        await engine._handle_cross_table("Join tables", mock_context, "test")

        call_args = mock_llm.complete_structured.call_args
        messages = call_args.kwargs.get("messages", call_args.args[0] if call_args.args else None)
        user_msg = messages[1]["content"]
        assert "ds_test_orders" in user_msg
        assert "ds_test_products" in user_msg

    @pytest.mark.asyncio
    @patch("src.conversation.engine.llm_orchestrator")
    @patch("src.conversation.engine.sql_executor")
    @patch("src.conversation.engine.duckdb_manager")
    @patch("src.conversation.engine.compute_confidence")
    async def test_reasoning_includes_tables_joined(self, mock_confidence, mock_duckdb, mock_sql, mock_llm, engine, mock_context):
        """Verify reasoning includes number of tables joined."""
        mock_duckdb.list_views_for_dataset.return_value = ["ds_test_a", "ds_test_b", "ds_test_c"]
        mock_duckdb.get_table_schema.side_effect = [
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
            [{"name": "id", "type": "int"}],
        ]
        mock_llm.complete_structured = AsyncMock(return_value=_make_query_plan())
        mock_sql.execute.return_value = _make_sql_result()
        mock_sql.get_row_count.side_effect = [50, 50, 50]
        mock_llm.complete = AsyncMock(return_value=MagicMock(content="Joined 3 tables."))
        mock_confidence.return_value = ConfidenceScore(overall=70, explanation="OK")

        result = await engine._handle_cross_table("Join all", mock_context, "test")

        assert "3" in result["reasoning"].method_justification


# =============================================================================
# E. _route_query
# =============================================================================


class TestRouteQuery:
    """Tests for _route_query complexity router."""

    @pytest.mark.asyncio
    async def test_simple_query_calls_handle_query(self, engine, mock_context):
        """Simple query → is_complex=False → calls _handle_query."""
        assessment = ComplexityAssessment(is_complex=False, reasoning="Simple aggregation")

        with patch("src.conversation.engine.complexity_router", create=True) as mock_router:
            # Need to patch the import inside _route_query
            with patch.dict("sys.modules", {"src.agent.complexity_router": MagicMock(complexity_router=mock_router)}):
                mock_router.assess = AsyncMock(return_value=assessment)

                with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
                    mock_handle.return_value = {"content": "Simple result"}
                    result = await engine._route_query("What is the average?", mock_context, "test")

        assert result["content"] == "Simple result"

    @pytest.mark.asyncio
    async def test_complex_query_calls_handle_complex(self, engine, mock_context):
        """Complex query → is_complex=True → calls _handle_complex_query."""
        assessment = ComplexityAssessment(is_complex=True, reasoning="Multi-step analysis needed")

        with patch.object(engine, "_handle_complex_query", new_callable=AsyncMock) as mock_complex:
            mock_complex.return_value = {"content": "Complex result"}

            with patch.dict("sys.modules", {"src.agent.complexity_router": MagicMock(complexity_router=MagicMock(assess=AsyncMock(return_value=assessment)))}):
                result = await engine._route_query("Why is revenue declining and what should we do?", mock_context, "test")

        assert result["content"] == "Complex result"

    @pytest.mark.asyncio
    async def test_import_error_falls_back(self, engine, mock_context):
        """ImportError on agent system → falls back to _handle_query."""
        # Remove the module to trigger ImportError
        import sys
        saved = sys.modules.pop("src.agent.complexity_router", None)
        try:
            with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
                mock_handle.return_value = {"content": "Fallback result"}
                # Patch the import to raise ImportError
                with patch.dict("sys.modules", {"src.agent.complexity_router": None}):
                    result = await engine._route_query("Complex question", mock_context, "test")

            assert result["content"] == "Fallback result"
        finally:
            if saved is not None:
                sys.modules["src.agent.complexity_router"] = saved

    @pytest.mark.asyncio
    async def test_assessment_exception_falls_back(self, engine, mock_context):
        """Assessment fails with exception → falls back to _handle_query."""
        mock_router = MagicMock()
        mock_router.assess = AsyncMock(side_effect=RuntimeError("LLM timeout"))

        with patch.dict("sys.modules", {"src.agent.complexity_router": MagicMock(complexity_router=mock_router)}):
            with patch.object(engine, "_handle_query", new_callable=AsyncMock) as mock_handle:
                mock_handle.return_value = {"content": "Fallback result"}
                result = await engine._route_query("Some question", mock_context, "test")

        assert result["content"] == "Fallback result"
