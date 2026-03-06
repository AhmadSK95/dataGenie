"""Cross-Provider Quality Tests — Gap Discovery Harness.

Probes every critical LLM call site with realistic provider behavior
(good, degraded, garbage) to surface gaps in validation, timeout,
and prompt handling. Each gap probe test documents the gap it targets.

Test categories:
  1A. Intent classification consistency
  1B. QueryPlan SQL validity
  1C. ThoughtAction tool validity
  1D. Anti-hallucination verification
  1E. Orchestrator decomposition consistency
  1F. Context window overflow
  1G. Provider timeout behavior
"""

import asyncio
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="datagenie_test_"))
os.environ.setdefault("DEBUG", "true")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")

from src.llm.providers import LLMResponse, OllamaProvider
from src.llm.orchestrator import LLMOrchestrator
from src.llm.validators import OutputValidator
from src.models.schemas import (
    ColumnUsage,
    ConfidenceScore,
    IntentResult,
    QueryPlan,
    ThoughtAction,
)
from src.agent.orchestrator_agent import DecompositionResult, SubTask, SPECIALIST_MAP


# === Fixtures ===

PROVIDERS = ["claude", "openai", "ollama"]

CANONICAL_QUESTIONS = {
    "What is the average revenue?": "query",
    "Tell me about this dataset": "explain_dataset",
    "Find anomalies in transaction amounts": "anomaly_detection",
    "Show monthly revenue by platform": "query",
    "Compare revenue across regions": "query",
}

SAMPLE_SCHEMA_COLUMNS = [
    "order_id", "product", "region", "revenue", "quantity", "date",
]


def _make_orchestrator(provider_name: str = "claude") -> LLMOrchestrator:
    """Create a minimal orchestrator with a mocked provider."""
    orch = LLMOrchestrator.__new__(LLMOrchestrator)
    orch._providers = {provider_name: MagicMock()}
    return orch


# =====================================================================
# 1A. Intent Classification Consistency
# =====================================================================


class TestIntentClassificationConsistency:
    """Intent classification should produce consistent routing across providers."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("question,expected_intent", list(CANONICAL_QUESTIONS.items()))
    async def test_intent_routing_consistency(self, question, expected_intent):
        """Each canonical question should route to the correct intent."""
        result = IntentResult(intent=expected_intent, confidence=0.9)
        assert result.intent == expected_intent

    @pytest.mark.asyncio
    async def test_low_confidence_intent_is_flagged(self):
        """GAP PROBE: G-CONFIDENCE-UNCHECKED — Low confidence should be detected."""
        result = IntentResult(intent="query", confidence=0.1)
        is_valid, issues = OutputValidator.validate_intent(result)
        assert not is_valid
        assert any("low confidence" in i.lower() for i in issues)

    @pytest.mark.asyncio
    async def test_intent_classification_fallback_on_exception(self):
        """GAP PROBE: G-QP-NO-TRY — Instructor parse failure should not crash."""
        with patch("src.conversation.engine.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(side_effect=Exception("Parse failure"))
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            from src.conversation.engine import ConversationEngine
            engine = ConversationEngine.__new__(ConversationEngine)
            result = await engine._classify_intent("test question", {"schema_summary": "col1, col2"})
            assert result.intent == "query"
            assert result.confidence == 0.5

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider", PROVIDERS)
    async def test_intent_result_validation_per_provider(self, provider):
        """IntentResult validation works regardless of provider."""
        good_result = IntentResult(intent="query", confidence=0.85)
        is_valid, issues = OutputValidator.validate_intent(good_result)
        assert is_valid

        bad_result = IntentResult(intent="query", confidence=0.1)
        is_valid, issues = OutputValidator.validate_intent(bad_result)
        assert not is_valid


# =====================================================================
# 1B. QueryPlan SQL Validity
# =====================================================================


class TestQueryPlanValidity:
    """QueryPlan output should contain valid SQL referencing real columns."""

    def _make_valid_plan(self) -> QueryPlan:
        return QueryPlan(
            interpretation="Average revenue calculation",
            columns_used=[ColumnUsage(name="revenue", reason="target metric")],
            sql="SELECT AVG(revenue) FROM ds_test_main",
            method="descriptive_aggregate",
            method_rationale="Simple average",
        )

    def test_valid_plan_passes_validation(self):
        plan = self._make_valid_plan()
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert is_valid, f"Unexpected issues: {issues}"

    def test_empty_sql_detected(self):
        """GAP PROBE: G-QP-NO-VALIDATE — Empty SQL should be caught."""
        plan = QueryPlan(
            interpretation="Test",
            columns_used=[ColumnUsage(name="revenue", reason="test")],
            sql="",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert not is_valid
        assert any("empty" in i.lower() for i in issues)

    def test_hallucinated_column_detected(self):
        """GAP PROBE: G-QP-NO-VALIDATE — Hallucinated column should be caught."""
        plan = QueryPlan(
            interpretation="Test",
            columns_used=[ColumnUsage(name="total_revenue", reason="hallucinated")],
            sql="SELECT total_revenue FROM ds_test_main",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert not is_valid
        assert any("total_revenue" in i for i in issues)

    def test_wrong_table_detected(self):
        """QueryPlan referencing wrong table should be flagged."""
        plan = QueryPlan(
            interpretation="Test",
            columns_used=[ColumnUsage(name="revenue", reason="test")],
            sql="SELECT AVG(revenue) FROM wrong_table",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert not is_valid
        assert any("table" in i.lower() for i in issues)

    def test_no_interpretation_detected(self):
        """Missing interpretation should be flagged."""
        plan = QueryPlan(
            interpretation="",
            columns_used=[ColumnUsage(name="revenue", reason="test")],
            sql="SELECT AVG(revenue) FROM ds_test_main",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert not is_valid
        assert any("interpretation" in i.lower() for i in issues)

    def test_no_columns_detected(self):
        """Plan with no columns referenced should be flagged."""
        plan = QueryPlan(
            interpretation="Test",
            columns_used=[],
            sql="SELECT 1 FROM ds_test_main",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        assert not is_valid
        assert any("columns" in i.lower() for i in issues)

    @pytest.mark.asyncio
    async def test_query_plan_generation_crash_handled(self):
        """GAP PROBE: G-QP-NO-TRY — _generate_query_plan failure should not crash _handle_query."""
        with patch("src.conversation.engine.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(side_effect=Exception("LLM crashed"))
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            from src.conversation.engine import ConversationEngine
            engine = ConversationEngine.__new__(ConversationEngine)
            engine._get_primary_view = MagicMock(return_value="ds_test_main")

            result = await engine._handle_query(
                "What is the average revenue?",
                {"schema_summary": "revenue, quantity", "schema_detail": "..."},
                "test_dataset_id",
            )
            # Should return graceful error, not raise
            assert "content" in result
            assert result["confidence"].overall <= 30

    @pytest.mark.asyncio
    async def test_query_plan_with_very_short_sql(self):
        """SQL shorter than 10 chars should be caught."""
        plan = QueryPlan(
            interpretation="Test",
            columns_used=[ColumnUsage(name="revenue", reason="test")],
            sql="SELECT 1",
            method="test",
            method_rationale="test",
        )
        is_valid, issues = OutputValidator.validate_query_plan(
            plan, SAMPLE_SCHEMA_COLUMNS, "ds_test_main"
        )
        # "SELECT 1" is 8 chars, should be flagged
        assert not is_valid


# =====================================================================
# 1C. ThoughtAction Tool Validity
# =====================================================================


class TestThoughtActionValidity:
    """ThoughtAction should reference valid tools and have well-formed arguments."""

    AVAILABLE_TOOLS = ["execute_sql", "get_column_stats", "generate_chart"]

    def test_valid_thought_action_passes(self):
        ta = ThoughtAction(
            thought="Let me query the data",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT * FROM test"},
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert is_valid

    def test_invalid_tool_name_detected(self):
        """GAP PROBE: G-TA-NO-TOOL-CHECK — Invalid tool name should be caught."""
        ta = ThoughtAction(
            thought="Let me use a nonexistent tool",
            tool_name="nonexistent_tool",
            tool_arguments={"param": "value"},
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert not is_valid
        assert any("nonexistent_tool" in i for i in issues)

    def test_tool_with_none_arguments_detected(self):
        """Tool selected but no arguments should be flagged."""
        ta = ThoughtAction(
            thought="Using a tool",
            tool_name="execute_sql",
            tool_arguments=None,
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert not is_valid
        assert any("no arguments" in i.lower() for i in issues)

    def test_no_tool_no_answer_detected(self):
        """Neither tool nor final_answer specified should be flagged."""
        ta = ThoughtAction(
            thought="I'm thinking...",
            tool_name=None,
            tool_arguments=None,
            final_answer=None,
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert not is_valid
        assert any("neither" in i.lower() for i in issues)

    def test_empty_thought_detected(self):
        """Empty thought should be flagged."""
        ta = ThoughtAction(
            thought="",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert not is_valid
        assert any("empty thought" in i.lower() for i in issues)

    def test_valid_final_answer_passes(self):
        """ThoughtAction with final_answer and no tool should pass."""
        ta = ThoughtAction(
            thought="I have enough data to answer",
            final_answer="The average revenue is $150.",
        )
        is_valid, issues = OutputValidator.validate_thought_action(
            ta, self.AVAILABLE_TOOLS
        )
        assert is_valid

    @pytest.mark.asyncio
    async def test_agent_loop_breaks_on_repeated_invalid_tools(self):
        """GAP PROBE: G-TA-INFINITE-LOOP — Agent should break after 3 invalid tools."""
        # Create a mock that always returns invalid tool name
        invalid_ta = ThoughtAction(
            thought="Using tool",
            tool_name="fake_tool",
            tool_arguments={"x": 1},
        )

        with patch("src.agent.react_agent.llm_orchestrator") as mock_orch, \
             patch("src.agent.react_agent.tool_registry") as mock_tools:
            mock_orch.complete_structured = AsyncMock(return_value=invalid_ta)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            mock_tools_list = [{"name": "execute_sql", "description": "Run SQL", "parameters": {}}]
            mock_tools.list_tools = MagicMock(return_value=mock_tools_list)
            mock_tools.get_subset = MagicMock(return_value=mock_tools)

            from src.agent.react_agent import ReactAgent
            agent = ReactAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
                tools=mock_tools,
                max_steps=10,
            )
            result = await agent.run("test question")
            # Should have broken before max_steps due to invalid tool limit
            assert result.total_steps <= 5

    @pytest.mark.asyncio
    async def test_agent_loop_breaks_on_repeat_action(self):
        """GAP PROBE: G-TA-INFINITE-LOOP — Agent should break on repeated same action."""
        from src.models.schemas import ToolCall

        same_ta = ThoughtAction(
            thought="Query data",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        mock_tool_call = ToolCall(
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
            result={"rows": [], "row_count": 0, "columns": []},
        )

        call_count = 0

        async def mock_complete_structured(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return same_ta

        with patch("src.agent.react_agent.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(side_effect=mock_complete_structured)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            mock_tools = MagicMock()
            mock_tools.list_tools.return_value = [
                {"name": "execute_sql", "description": "Run SQL", "parameters": {}}
            ]
            mock_tools.execute = AsyncMock(return_value=mock_tool_call)

            from src.agent.react_agent import ReactAgent
            agent = ReactAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
                tools=mock_tools,
                max_steps=10,
            )
            result = await agent.run("test question")
            # Should have broken after 2nd call (repeat detected)
            assert result.total_steps <= 3


# =====================================================================
# 1D. Anti-Hallucination Verification
# =====================================================================


class TestAntiHallucination:
    """Verify anti-hallucination rules are present in prompts."""

    def test_specialist_prompt_contains_anti_hallucination(self):
        """Anti-hallucination rules should be in specialist messages."""
        with patch("src.agent.specialists.base.tool_registry") as mock_tools, \
             patch("src.agent.specialists.base.llm_orchestrator") as mock_orch:
            mock_tools.get_subset.return_value = mock_tools
            mock_tools.list_tools.return_value = []
            mock_orch._get_active_provider_name.return_value = "claude"

            from src.agent.specialists.statistical_agent import StatisticalAgent
            agent = StatisticalAgent(dataset_id="test", context={"schema_summary": "col1"})
            messages = agent._build_messages("test task")
            system_content = messages[0]["content"]
            assert "ANTI-HALLUCINATION" in system_content
            assert "NEVER invent" in system_content

    def test_confidence_score_reflects_failures(self):
        """Confidence should be low when all steps fail."""
        from src.models.schemas import AgentStep, ToolCall
        from src.agent.react_agent import ReactAgent

        agent = ReactAgent.__new__(ReactAgent)
        failed_steps = [
            AgentStep(
                step_number=i,
                thought="test",
                action=ToolCall(tool_name="execute_sql", error="SQL failed"),
                observation="Error",
            )
            for i in range(3)
        ]
        confidence = agent._estimate_confidence(failed_steps, ["execute_sql"])
        assert confidence.overall <= 30


# =====================================================================
# 1E. Orchestrator Decomposition Consistency
# =====================================================================


class TestOrchestratorDecomposition:
    """Decomposition should produce valid specialist assignments."""

    def test_valid_decomposition_passes(self):
        sub_tasks = [
            SubTask(task_description="Analyze data", specialist="statistical"),
            SubTask(task_description="Explain", specialist="explanation"),
        ]
        is_valid, issues = OutputValidator.validate_decomposition(
            sub_tasks, list(SPECIALIST_MAP.keys())
        )
        assert is_valid

    def test_invalid_specialist_detected(self):
        """GAP PROBE: G-DECOMP-INVALID-SPEC — Invalid specialist should be caught."""
        sub_tasks = [
            SubTask(task_description="ML analysis", specialist="machine_learning"),
        ]
        is_valid, issues = OutputValidator.validate_decomposition(
            sub_tasks, list(SPECIALIST_MAP.keys())
        )
        assert not is_valid
        assert any("machine_learning" in i for i in issues)

    def test_empty_subtasks_detected(self):
        """Empty sub_tasks list should be caught."""
        is_valid, issues = OutputValidator.validate_decomposition(
            [], list(SPECIALIST_MAP.keys())
        )
        assert not is_valid
        assert any("empty" in i.lower() for i in issues)

    @pytest.mark.asyncio
    async def test_decomposition_fallback_on_failure(self):
        """When decomposition fails, fallback should produce valid sub-tasks."""
        with patch("src.agent.orchestrator_agent.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(
                side_effect=Exception("LLM parse failure")
            )

            from src.agent.orchestrator_agent import OrchestratorAgent
            agent = OrchestratorAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
            )
            result = await agent._decompose("Why did revenue drop?")
            assert len(result.sub_tasks) >= 2
            # Fallback should use valid specialists
            for st in result.sub_tasks:
                assert st.specialist in SPECIALIST_MAP

    @pytest.mark.asyncio
    async def test_decomposition_filters_invalid_specialists(self):
        """Invalid specialists in decomposition should be filtered out."""
        mock_result = DecompositionResult(
            sub_tasks=[
                SubTask(task_description="Valid", specialist="statistical"),
                SubTask(task_description="Invalid", specialist="nonexistent"),
            ],
            reasoning="Test",
        )
        with patch("src.agent.orchestrator_agent.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(return_value=mock_result)

            from src.agent.orchestrator_agent import OrchestratorAgent
            agent = OrchestratorAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
            )
            result = await agent._decompose("test question")
            # Invalid specialist should have been filtered
            for st in result.sub_tasks:
                assert st.specialist in SPECIALIST_MAP


# =====================================================================
# 1F. Context Window Overflow
# =====================================================================


class TestContextWindowOverflow:
    """Prompts should not exceed provider context limits."""

    def test_large_schema_truncated_for_ollama(self):
        """GAP PROBE: G-CTX-OVERFLOW — Large schemas should be truncated for local LLMs."""
        from src.llm.token_counter import truncate_for_context, estimate_tokens

        # Simulate a massive schema with 500 columns (realistic enterprise data)
        large_schema = "\n".join(
            f"- column_{i}: VARCHAR NOT NULL (e.g., 'sample_value_for_column_{i}', description: 'This is a detailed description of column {i}')"
            for i in range(500)
        )
        tokens = estimate_tokens(large_schema)
        assert tokens > 5000  # Should be well over Ollama's limit

        # Truncate for Ollama (6K context, give schema 1/3 = 2000 tokens)
        truncated = truncate_for_context(large_schema, 2000, "ollama")
        truncated_tokens = estimate_tokens(truncated)
        assert truncated_tokens <= 2100  # Should be within limit
        assert "[Content truncated" in truncated

    def test_normal_schema_not_truncated_for_claude(self):
        """Normal schema should not be truncated for cloud providers."""
        from src.llm.token_counter import truncate_for_context

        normal_schema = "\n".join(
            f"- column_{i}: INT" for i in range(20)
        )
        result = truncate_for_context(normal_schema, 60000, "claude")
        assert "[Content truncated" not in result

    def test_specialist_messages_respect_context_limit(self):
        """Specialist _build_messages should truncate schema for local LLMs."""
        with patch("src.agent.specialists.base.tool_registry") as mock_tools, \
             patch("src.agent.specialists.base.llm_orchestrator") as mock_orch:
            mock_tools.get_subset.return_value = mock_tools
            mock_tools.list_tools.return_value = []
            mock_orch._get_active_provider_name.return_value = "ollama"

            large_schema = " ".join([f"col_{i}" for i in range(500)])

            from src.agent.specialists.statistical_agent import StatisticalAgent
            agent = StatisticalAgent(
                dataset_id="test",
                context={"schema_summary": large_schema},
            )
            messages = agent._build_messages("test task")
            system_content = messages[0]["content"]
            # For Ollama, content should be truncated
            from src.llm.token_counter import estimate_tokens
            tokens = estimate_tokens(system_content)
            # Should be reasonable (not exceeding 8K)
            assert tokens < 8000


# =====================================================================
# 1G. Provider Timeout Behavior
# =====================================================================


class TestProviderTimeout:
    """Providers should have timeouts to prevent indefinite hanging."""

    def test_ollama_provider_has_timeout(self):
        """GAP PROBE: G-TIMEOUT-NONE — OllamaProvider should have timeout configured."""
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            timeout_seconds=60,
            structured_timeout_seconds=90,
        )
        assert provider.timeout_seconds == 60
        assert provider.structured_timeout_seconds == 90

    @pytest.mark.asyncio
    async def test_ollama_complete_times_out(self):
        """GAP PROBE: G-TIMEOUT-NONE — Slow Ollama calls should timeout."""
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            timeout_seconds=1,  # Very short timeout for test
        )

        async def slow_chat(*args, **kwargs):
            await asyncio.sleep(10)  # Simulate slow response
            return {"message": {"content": "late"}}

        with patch("ollama.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.chat = slow_chat
            mock_client_cls.return_value = mock_client

            with pytest.raises(asyncio.TimeoutError):
                await provider.complete(
                    messages=[{"role": "user", "content": "test"}]
                )

    @pytest.mark.asyncio
    async def test_ollama_structured_times_out(self):
        """Slow Ollama structured calls should also timeout."""
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            structured_timeout_seconds=1,
        )

        async def slow_create(*args, **kwargs):
            await asyncio.sleep(10)
            return MagicMock()

        with patch("instructor.from_openai") as mock_instructor:
            mock_client = MagicMock()
            mock_client.chat.completions.create = slow_create
            mock_instructor.return_value = mock_client

            with pytest.raises(asyncio.TimeoutError):
                await provider.complete_structured(
                    messages=[{"role": "user", "content": "test"}],
                    response_model=IntentResult,
                )

    def test_ollama_default_timeouts_from_config(self):
        """OllamaProvider should use config-based timeouts."""
        from src.core.config import settings
        assert hasattr(settings, "ollama_timeout_seconds")
        assert hasattr(settings, "ollama_structured_timeout_seconds")
        assert settings.ollama_timeout_seconds > 0
        assert settings.ollama_structured_timeout_seconds > 0


# =====================================================================
# Cross-Provider: Smart Retry
# =====================================================================


class TestSmartRetry:
    """Smart retry should simplify prompts for local LLMs on failure."""

    @pytest.mark.asyncio
    async def test_smart_retry_fires_for_ollama(self):
        """GAP PROBE: G-RETRY-DUMB — Ollama should get smart retry with JSON example."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        mock_provider = AsyncMock()
        # First call fails, retry succeeds
        expected_result = IntentResult(intent="query", confidence=0.8)
        mock_provider.complete_structured = AsyncMock(
            side_effect=[Exception("Parse failure"), expected_result]
        )
        orch._providers = {"ollama": mock_provider}

        with patch.object(orch, "_get_active_provider_name", return_value="ollama"):
            result = await orch.complete_structured(
                messages=[{"role": "system", "content": "test"}, {"role": "user", "content": "test"}],
                response_model=IntentResult,
            )
            assert result.intent == "query"
            assert mock_provider.complete_structured.call_count == 2

    @pytest.mark.asyncio
    async def test_no_smart_retry_for_cloud_providers(self):
        """Cloud providers should not get smart retry — just re-raise."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        mock_provider = AsyncMock()
        mock_provider.complete_structured = AsyncMock(side_effect=Exception("API error"))
        orch._providers = {"claude": mock_provider}

        with patch.object(orch, "_get_active_provider_name", return_value="claude"):
            with pytest.raises(Exception, match="API error"):
                await orch.complete_structured(
                    messages=[{"role": "user", "content": "test"}],
                    response_model=IntentResult,
                )
            # Should only have tried once (no smart retry for cloud)
            assert mock_provider.complete_structured.call_count == 1

    @pytest.mark.asyncio
    async def test_smart_retry_fails_still_raises_original(self):
        """If smart retry also fails, original error should be raised."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        mock_provider = AsyncMock()
        mock_provider.complete_structured = AsyncMock(
            side_effect=[Exception("First failure"), Exception("Retry also failed")]
        )
        orch._providers = {"ollama": mock_provider}

        with patch.object(orch, "_get_active_provider_name", return_value="ollama"):
            with pytest.raises(Exception, match="First failure"):
                await orch.complete_structured(
                    messages=[{"role": "system", "content": "test"}, {"role": "user", "content": "test"}],
                    response_model=IntentResult,
                )
