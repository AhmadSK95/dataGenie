"""Tests for the agent system (tool registry, complexity router, ReAct agent).

Product essentials tested:
- Tool registry registers all 10 default tools
- Tool registry lists tools in correct format
- Tool registry returns subsets correctly
- Tool execution delegates to handlers and returns ToolCall
- Unknown tool execution returns error in ToolCall
- Tool execute_sql delegates to sql_executor (mocked)
- Tool compute_stats returns correct statistics with real data
- Tool correlation returns valid results with real data
- Tool detect_anomalies finds outliers with real data
- Tool trend_analysis returns direction/slope with real data
- Complexity router heuristic detects complex queries
- Complexity router heuristic detects simple queries
- Complexity router heuristic returns None for ambiguous queries
- Complexity router suggests appropriate specialists
- ReactAgent builds initial messages with correct structure
- ReactAgent formats observations from dict results
- ReactAgent formats observations from errors
- ReactAgent truncates large observations
- ReactAgent estimates high confidence for successful executions
- ReactAgent estimates low confidence for failed executions
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.tools import ToolRegistry, tool_registry
from src.agent.complexity_router import ComplexityRouter, complexity_router
from src.agent.react_agent import ReactAgent
from src.models.schemas import ToolCall, ComplexityAssessment, AgentStep, ConfidenceScore


# === Tool Registry Tests ===


class TestToolRegistry:
    """Tool registry should manage tools and delegate execution."""

    def test_has_17_default_tools(self):
        """The default registry should have exactly 17 tools registered (10 base + 7 advanced)."""
        registry = ToolRegistry()
        tools = registry.list_tools()
        assert len(tools) == 17

    def test_list_tools_returns_correct_format(self):
        """list_tools should return dicts with name, description, and parameters."""
        registry = ToolRegistry()
        tools = registry.list_tools()

        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "parameters" in tool
            assert isinstance(tool["name"], str)
            assert isinstance(tool["description"], str)
            assert isinstance(tool["parameters"], dict)

        # Verify expected tool names (10 base + 7 advanced)
        tool_names = {t["name"] for t in tools}
        expected = {
            "execute_sql", "compute_stats", "correlation",
            "compare_groups", "detect_anomalies", "trend_analysis",
            "hypothesis_test", "generate_chart", "get_column_info",
            "get_dataset_summary",
            # Phase 3: Advanced analytics tools
            "linear_regression", "forecast", "what_if",
            "change_point_detection", "dbscan_clustering",
            "benford_test", "cross_column_analysis",
        }
        assert tool_names == expected

    def test_get_subset_returns_subset(self):
        """get_subset should return a registry with only the requested tools."""
        registry = ToolRegistry()
        subset = registry.get_subset(["execute_sql", "compute_stats"])

        subset_tools = subset.list_tools()
        assert len(subset_tools) == 2

        subset_names = {t["name"] for t in subset_tools}
        assert subset_names == {"execute_sql", "compute_stats"}

    def test_get_subset_ignores_unknown(self):
        """get_subset should silently ignore names not in the registry."""
        registry = ToolRegistry()
        subset = registry.get_subset(["execute_sql", "nonexistent_tool"])

        subset_tools = subset.list_tools()
        assert len(subset_tools) == 1
        assert subset_tools[0]["name"] == "execute_sql"

    @pytest.mark.asyncio
    async def test_execute_with_valid_tool(self):
        """execute should call the handler and return a ToolCall with result."""
        registry = ToolRegistry()

        # compute_stats uses real stats_engine, so we can test with real data
        result = await registry.execute("compute_stats", {"values": [10, 20, 30, 40, 50]})

        assert isinstance(result, ToolCall)
        assert result.tool_name == "compute_stats"
        assert result.error is None
        assert result.result is not None
        assert result.result["mean"] == 30.0
        assert result.result["count"] == 5
        assert result.duration_ms is not None

    @pytest.mark.asyncio
    async def test_execute_with_unknown_tool(self):
        """execute with a nonexistent tool name should return ToolCall with error."""
        registry = ToolRegistry()
        result = await registry.execute("nonexistent_tool", {"arg": "value"})

        assert isinstance(result, ToolCall)
        assert result.tool_name == "nonexistent_tool"
        assert result.error is not None
        assert "Unknown tool" in result.error
        assert result.result is None

    @pytest.mark.asyncio
    async def test_tool_execute_sql_delegates(self):
        """execute_sql should delegate to sql_executor.execute."""
        registry = ToolRegistry()

        with patch("src.agent.tools.ToolRegistry._tool_execute_sql") as mock_sql:
            mock_sql.return_value = {
                "columns": ["id", "name"],
                "rows": [{"id": 1, "name": "Alice"}],
                "row_count": 1,
                "column_count": 2,
            }
            # Re-register the tool with the mocked handler
            tool_def = registry.get("execute_sql")
            tool_def.handler = mock_sql

            result = await registry.execute("execute_sql", {"sql": "SELECT * FROM test"})

            assert result.error is None
            assert result.result["row_count"] == 1
            mock_sql.assert_called_once_with(sql="SELECT * FROM test")

    @pytest.mark.asyncio
    async def test_tool_compute_stats_with_real_data(self):
        """compute_stats should return correct statistics for real numeric data."""
        registry = ToolRegistry()
        result = await registry.execute("compute_stats", {
            "values": [100, 200, 300, 400, 500]
        })

        assert result.error is None
        stats = result.result
        assert stats["mean"] == 300.0
        assert stats["median"] == 300.0
        assert stats["min"] == 100.0
        assert stats["max"] == 500.0
        assert stats["count"] == 5
        assert "std" in stats
        assert "q25" in stats
        assert "q75" in stats

    @pytest.mark.asyncio
    async def test_tool_correlation_with_real_data(self):
        """correlation tool should compute valid correlation coefficient."""
        registry = ToolRegistry()
        result = await registry.execute("correlation", {
            "values_a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "values_b": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
        })

        assert result.error is None
        corr = result.result
        assert abs(corr["coefficient"] - 1.0) < 0.001
        assert corr["strength"] == "strong"
        assert corr["significant"] is True

    @pytest.mark.asyncio
    async def test_tool_detect_anomalies_with_real_data(self):
        """detect_anomalies should find obvious outliers."""
        registry = ToolRegistry()
        values = [10, 12, 11, 13, 12, 11, 10, 13, 12, 11, 100]
        result = await registry.execute("detect_anomalies", {"values": values})

        assert result.error is None
        anomalies = result.result
        assert anomalies["anomaly_count"] >= 1
        assert 100 in anomalies["anomaly_values"]

    @pytest.mark.asyncio
    async def test_tool_trend_analysis_with_real_data(self):
        """trend_analysis should detect an increasing trend in ascending data."""
        registry = ToolRegistry()
        result = await registry.execute("trend_analysis", {
            "values": [10, 20, 30, 40, 50, 60, 70]
        })

        assert result.error is None
        trend = result.result
        assert trend["direction"] == "increasing"
        assert trend["slope"] > 0
        assert trend["r_squared"] > 0.9
        assert "rolling_mean" in trend


# === Complexity Router Tests ===


class TestComplexityRouter:
    """Complexity router should classify queries as simple or complex."""

    def test_heuristic_complex_keywords(self):
        """Queries with multiple complex keywords should be classified as complex."""
        router = ComplexityRouter()
        result = router._heuristic_assess(
            "Investigate why there are anomalies and find the root cause of the revenue drop"
        )

        assert result is not None
        assert result.is_complex is True
        assert result.estimated_steps >= 3

    def test_heuristic_complex_with_patterns(self):
        """Queries about finding patterns and comparing across groups should be complex."""
        router = ComplexityRouter()
        result = router._heuristic_assess(
            "Find patterns in the data and segment customers by similarity"
        )

        assert result is not None
        assert result.is_complex is True

    def test_heuristic_simple_keywords(self):
        """Queries with simple keywords should be classified as not complex."""
        router = ComplexityRouter()
        result = router._heuristic_assess(
            "What is the average revenue and how many orders total?"
        )

        assert result is not None
        assert result.is_complex is False
        assert result.estimated_steps == 1

    def test_heuristic_simple_top_query(self):
        """A straightforward 'top N' query should be simple."""
        router = ComplexityRouter()
        result = router._heuristic_assess(
            "Show me the top 10 products by total revenue"
        )

        assert result is not None
        assert result.is_complex is False

    def test_heuristic_ambiguous_returns_none(self):
        """Ambiguous queries (mixed signals) should return None for LLM fallback."""
        router = ComplexityRouter()
        # This has neither strong complex nor strong simple signals
        result = router._heuristic_assess("Tell me about the data")

        assert result is None

    def test_heuristic_ambiguous_mixed_signals(self):
        """A query with both complex and simple indicators should be ambiguous."""
        router = ComplexityRouter()
        # Has one simple keyword ("average") and one complex keyword ("why")
        result = router._heuristic_assess("Why is the average so high?")

        # With 1 complex and 1 simple, neither reaches threshold of 2
        assert result is None

    def test_suggest_specialists_anomaly(self):
        """Queries mentioning anomalies should suggest data_quality specialist."""
        router = ComplexityRouter()
        specialists = router._suggest_specialists("detect anomalies in the revenue data")

        assert "data_quality" in specialists

    def test_suggest_specialists_statistical(self):
        """Queries mentioning correlation should suggest statistical specialist."""
        router = ComplexityRouter()
        specialists = router._suggest_specialists("correlate revenue with quantity")

        assert "statistical" in specialists

    def test_suggest_specialists_visualization(self):
        """Queries mentioning charts should suggest visualization specialist."""
        router = ComplexityRouter()
        specialists = router._suggest_specialists("show me a chart of revenue")

        assert "visualization" in specialists

    def test_suggest_specialists_default(self):
        """Queries with no specific keywords should get default specialists."""
        router = ComplexityRouter()
        specialists = router._suggest_specialists("analyze the data thoroughly")

        assert specialists == ["statistical", "explanation"]


# === ReactAgent Tests ===


class TestReactAgent:
    """ReactAgent should build messages, format observations, and estimate confidence."""

    def test_build_initial_messages(self):
        """_build_initial_messages should return system + user messages."""
        agent = ReactAgent(
            dataset_id="test-ds-123",
            context={"schema_summary": "columns: id, name, revenue"},
        )
        messages = agent._build_initial_messages("What is the total revenue?")

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "What is the total revenue?" in messages[1]["content"]
        assert "test-ds-123" in messages[0]["content"]
        assert "schema_summary" not in messages[0]["content"] or "id, name, revenue" in messages[0]["content"]

    def test_build_initial_messages_includes_tools(self):
        """Initial messages should include tool descriptions in the system message."""
        agent = ReactAgent(dataset_id="ds-1")
        messages = agent._build_initial_messages("test question")

        system_content = messages[0]["content"]
        assert "execute_sql" in system_content
        assert "compute_stats" in system_content
        assert "Available Tools" in system_content

    def test_build_initial_messages_no_schema(self):
        """When no schema_summary is provided, a default placeholder should appear."""
        agent = ReactAgent(dataset_id="ds-1", context={})
        messages = agent._build_initial_messages("question")

        system_content = messages[0]["content"]
        assert "No schema available" in system_content

    def test_format_observation_with_dict(self):
        """_format_observation should JSON-serialize dict results."""
        agent = ReactAgent(dataset_id="ds-1")
        tool_call = ToolCall(
            tool_name="compute_stats",
            tool_arguments={"values": [1, 2, 3]},
            result={"mean": 2.0, "median": 2.0, "count": 3},
        )

        observation = agent._format_observation(tool_call)
        parsed = json.loads(observation)
        assert parsed["mean"] == 2.0
        assert parsed["count"] == 3

    def test_format_observation_with_error(self):
        """_format_observation should return error message when tool has error."""
        agent = ReactAgent(dataset_id="ds-1")
        tool_call = ToolCall(
            tool_name="execute_sql",
            tool_arguments={"sql": "BAD SQL"},
            error="Table not found",
        )

        observation = agent._format_observation(tool_call)
        assert observation == "Error: Table not found"

    def test_format_observation_truncates_large_results(self):
        """_format_observation should truncate results exceeding 2000 characters."""
        agent = ReactAgent(dataset_id="ds-1")

        # Create a result with many rows that exceeds 2000 chars
        large_rows = [{"id": i, "value": f"data_{i}" * 20} for i in range(200)]
        tool_call = ToolCall(
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT * FROM big_table"},
            result={
                "columns": ["id", "value"],
                "rows": large_rows,
                "row_count": len(large_rows),
                "column_count": 2,
            },
        )

        observation = agent._format_observation(tool_call)

        # Should be summarized since it has "rows" and "row_count" keys
        parsed = json.loads(observation)
        assert "columns" in parsed
        assert "row_count" in parsed
        assert "sample_rows" in parsed
        assert len(parsed["sample_rows"]) <= 5

    def test_format_observation_truncates_non_sql_large_results(self):
        """_format_observation should truncate non-SQL large results with ellipsis."""
        agent = ReactAgent(dataset_id="ds-1")

        # Large result without "rows"/"row_count" keys
        large_result = {f"key_{i}": f"value_{'x' * 50}_{i}" for i in range(100)}
        tool_call = ToolCall(
            tool_name="compute_stats",
            tool_arguments={},
            result=large_result,
        )

        observation = agent._format_observation(tool_call)
        assert len(observation) <= 2020  # 2000 + "... [truncated]"
        assert observation.endswith("... [truncated]")

    def test_estimate_confidence_high(self):
        """Confidence should be high with many successful steps and diverse tools."""
        agent = ReactAgent(dataset_id="ds-1")

        steps = [
            AgentStep(
                step_number=1,
                thought="Querying data",
                action=ToolCall(tool_name="execute_sql", result={"rows": []}),
                observation="Data retrieved",
            ),
            AgentStep(
                step_number=2,
                thought="Computing stats",
                action=ToolCall(tool_name="compute_stats", result={"mean": 50}),
                observation="Stats computed",
            ),
            AgentStep(
                step_number=3,
                thought="Checking correlation",
                action=ToolCall(tool_name="correlation", result={"coefficient": 0.8}),
                observation="Correlation found",
            ),
            AgentStep(
                step_number=4,
                thought="Final answer",
                observation="Final answer reached",
            ),
        ]
        tools_used = ["execute_sql", "compute_stats", "correlation"]

        confidence = agent._estimate_confidence(steps, tools_used)

        assert isinstance(confidence, ConfidenceScore)
        # 3 successful / 4 total * 70 = 52.5, + 15 (3 tools) = 67.5
        assert confidence.overall >= 60
        assert "3" in confidence.explanation or "successful" in confidence.explanation

    def test_estimate_confidence_low(self):
        """Confidence should be low with failed steps and few tools."""
        agent = ReactAgent(dataset_id="ds-1")

        steps = [
            AgentStep(
                step_number=1,
                thought="Trying SQL",
                action=ToolCall(tool_name="execute_sql", error="Table not found"),
                observation="Error",
            ),
            AgentStep(
                step_number=2,
                thought="Trying again",
                action=ToolCall(tool_name="execute_sql", error="Syntax error"),
                observation="Error again",
            ),
        ]
        tools_used = ["execute_sql"]

        confidence = agent._estimate_confidence(steps, tools_used)

        assert isinstance(confidence, ConfidenceScore)
        # 0 successful / 2 total * 70 = 0, + 0 (only 1 tool) - 10 (2 failures) = max(20, -10) = 20
        assert confidence.overall <= 30

    def test_estimate_confidence_no_steps(self):
        """Confidence with zero steps should return a low default score."""
        agent = ReactAgent(dataset_id="ds-1")

        confidence = agent._estimate_confidence([], [])

        assert confidence.overall == 30
        assert "No analysis" in confidence.explanation
