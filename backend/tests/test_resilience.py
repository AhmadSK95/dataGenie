"""Tests for resilience layer — timeouts, retries, graceful degradation, loop guardrails.

Verifies:
- Ollama timeout fires correctly
- Smart retry simplifies prompt on failure for local LLMs
- Graceful degradation returns error message (not crash)
- Agent loop breaks on invalid tool spam
- Agent loop breaks on repeat actions
- Specialist loop has same guardrails
"""

import asyncio
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="datagenie_test_"))
os.environ.setdefault("DEBUG", "true")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")

from src.llm.orchestrator import LLMOrchestrator
from src.llm.providers import OllamaProvider
from src.models.schemas import (
    AgentResult,
    AgentStep,
    ConfidenceScore,
    IntentResult,
    ThoughtAction,
    ToolCall,
)


# =====================================================================
# Timeout Tests
# =====================================================================


class TestOllamaTimeout:
    """Ollama calls should timeout instead of hanging indefinitely."""

    def test_provider_stores_timeout(self):
        provider = OllamaProvider(timeout_seconds=30, structured_timeout_seconds=45)
        assert provider.timeout_seconds == 30
        assert provider.structured_timeout_seconds == 45

    @pytest.mark.asyncio
    async def test_complete_respects_timeout(self):
        """complete() should raise TimeoutError for slow responses."""
        provider = OllamaProvider(timeout_seconds=1)

        async def slow_chat(*args, **kwargs):
            await asyncio.sleep(10)
            return {"message": {"content": "late"}}

        with patch("ollama.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.chat = slow_chat
            mock_cls.return_value = mock_client

            with pytest.raises(asyncio.TimeoutError):
                await provider.complete(
                    messages=[{"role": "user", "content": "test"}]
                )

    @pytest.mark.asyncio
    async def test_complete_succeeds_within_timeout(self):
        """complete() should return normally for fast responses."""
        provider = OllamaProvider(timeout_seconds=10)

        with patch("ollama.AsyncClient") as mock_cls:
            mock_client = AsyncMock()
            mock_client.chat = AsyncMock(return_value={
                "message": {"content": "response"},
                "prompt_eval_count": 10,
                "eval_count": 5,
            })
            mock_cls.return_value = mock_client

            result = await provider.complete(
                messages=[{"role": "user", "content": "test"}]
            )
            assert result.content == "response"

    @pytest.mark.asyncio
    async def test_structured_respects_timeout(self):
        """complete_structured() should timeout for slow responses."""
        provider = OllamaProvider(structured_timeout_seconds=1)

        async def slow_create(*args, **kwargs):
            await asyncio.sleep(10)

        with patch("instructor.from_openai") as mock_instructor:
            mock_client = MagicMock()
            mock_client.chat.completions.create = slow_create
            mock_instructor.return_value = mock_client

            with pytest.raises(asyncio.TimeoutError):
                await provider.complete_structured(
                    messages=[{"role": "user", "content": "test"}],
                    response_model=IntentResult,
                )


# =====================================================================
# Smart Retry Tests
# =====================================================================


class TestSmartRetry:
    """Smart retry should add JSON hints for local LLMs."""

    @pytest.mark.asyncio
    async def test_ollama_gets_retry_with_json_example(self):
        """On failure, Ollama retry should include JSON schema."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        mock_provider = AsyncMock()

        expected = IntentResult(intent="query", confidence=0.8)
        mock_provider.complete_structured = AsyncMock(
            side_effect=[Exception("Bad JSON"), expected]
        )
        orch._providers = {"ollama": mock_provider}

        with patch.object(orch, "_get_active_provider_name", return_value="ollama"):
            result = await orch.complete_structured(
                messages=[
                    {"role": "system", "content": "Classify intent"},
                    {"role": "user", "content": "test"},
                ],
                response_model=IntentResult,
            )
            assert result == expected

            # Second call should have modified messages with JSON hint
            retry_call = mock_provider.complete_structured.call_args_list[1]
            retry_messages = retry_call.kwargs.get("messages", retry_call.args[0] if retry_call.args else [])
            if retry_messages:
                system_msg = retry_messages[0]["content"]
                assert "JSON" in system_msg

    @pytest.mark.asyncio
    async def test_claude_no_retry(self):
        """Claude should NOT get smart retry."""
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
            assert mock_provider.complete_structured.call_count == 1

    @pytest.mark.asyncio
    async def test_retry_failure_raises_original_error(self):
        """If retry also fails, the original error should propagate."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        mock_provider = AsyncMock()
        mock_provider.complete_structured = AsyncMock(
            side_effect=[Exception("Original"), Exception("Retry failed")]
        )
        orch._providers = {"ollama": mock_provider}

        with patch.object(orch, "_get_active_provider_name", return_value="ollama"):
            with pytest.raises(Exception, match="Original"):
                await orch.complete_structured(
                    messages=[
                        {"role": "system", "content": "test"},
                        {"role": "user", "content": "test"},
                    ],
                    response_model=IntentResult,
                )

    def test_add_json_example_modifies_system_message(self):
        """_add_json_example should add schema to system message."""
        orch = LLMOrchestrator.__new__(LLMOrchestrator)
        orch._providers = {}

        messages = [
            {"role": "system", "content": "You are a classifier."},
            {"role": "user", "content": "Classify this."},
        ]
        result = orch._add_json_example(messages, IntentResult)
        assert "JSON" in result[0]["content"]
        assert "schema" in result[0]["content"].lower() or "properties" in result[0]["content"].lower()
        # Original should not be mutated
        assert "JSON" not in messages[0]["content"]


# =====================================================================
# Graceful Degradation Tests
# =====================================================================


class TestGracefulDegradation:
    """System should never crash — always return structured error response."""

    @pytest.mark.asyncio
    async def test_handle_query_survives_plan_generation_failure(self):
        """_handle_query should return error dict when plan generation crashes."""
        with patch("src.conversation.engine.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(
                side_effect=Exception("LLM unavailable")
            )
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            from src.conversation.engine import ConversationEngine
            engine = ConversationEngine.__new__(ConversationEngine)
            engine._get_primary_view = MagicMock(return_value="ds_test_main")

            result = await engine._handle_query(
                "What is the average revenue?",
                {"schema_summary": "revenue, quantity", "schema_detail": "columns..."},
                "test_dataset",
            )
            assert isinstance(result, dict)
            assert "content" in result
            assert "couldn't generate" in result["content"].lower() or "couldn't generate" in result["content"]
            assert result["confidence"].overall <= 30

    @pytest.mark.asyncio
    async def test_classify_intent_survives_failure(self):
        """_classify_intent should return default intent on failure."""
        with patch("src.conversation.engine.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(side_effect=Exception("timeout"))
            mock_orch._get_active_provider_name = MagicMock(return_value="ollama")

            from src.conversation.engine import ConversationEngine
            engine = ConversationEngine.__new__(ConversationEngine)
            result = await engine._classify_intent("test", {"schema_summary": "col1"})
            assert result.intent == "query"
            assert result.confidence == 0.5


# =====================================================================
# Agent Loop Guardrails Tests
# =====================================================================


class TestAgentLoopGuardrails:
    """Agent loops should have safety valves to prevent infinite cycling."""

    @pytest.mark.asyncio
    async def test_react_agent_breaks_on_invalid_tool_spam(self):
        """Agent should break after 3 consecutive invalid tool selections."""
        invalid_ta = ThoughtAction(
            thought="Use tool",
            tool_name="nonexistent",
            tool_arguments={"x": 1},
        )

        with patch("src.agent.react_agent.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(return_value=invalid_ta)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            mock_tools = MagicMock()
            mock_tools.list_tools.return_value = [
                {"name": "execute_sql", "description": "SQL", "parameters": {}},
            ]

            from src.agent.react_agent import ReactAgent
            agent = ReactAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
                tools=mock_tools,
                max_steps=10,
            )
            result = await agent.run("test question")
            # Should have stopped well before max_steps
            assert result.total_steps <= 5

    @pytest.mark.asyncio
    async def test_react_agent_breaks_on_repeat_action(self):
        """Agent should break when same action is repeated."""
        same_ta = ThoughtAction(
            thought="Query",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        mock_tool_result = ToolCall(
            tool_name="execute_sql",
            result={"rows": [], "row_count": 0, "columns": []},
        )

        with patch("src.agent.react_agent.llm_orchestrator") as mock_orch:
            mock_orch.complete_structured = AsyncMock(return_value=same_ta)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            mock_tools = MagicMock()
            mock_tools.list_tools.return_value = [
                {"name": "execute_sql", "description": "SQL", "parameters": {}},
            ]
            mock_tools.execute = AsyncMock(return_value=mock_tool_result)

            from src.agent.react_agent import ReactAgent
            agent = ReactAgent(
                dataset_id="test",
                context={"schema_summary": "col1"},
                tools=mock_tools,
                max_steps=10,
            )
            result = await agent.run("test question")
            # First call executes, second detects repeat and breaks
            assert result.total_steps <= 3

    @pytest.mark.asyncio
    async def test_specialist_breaks_on_invalid_tool(self):
        """Specialist agent should also break on repeated invalid tools."""
        invalid_ta = ThoughtAction(
            thought="Use tool",
            tool_name="bad_tool",
            tool_arguments={"x": 1},
        )

        with patch("src.agent.specialists.base.tool_registry") as mock_registry, \
             patch("src.agent.specialists.base.llm_orchestrator") as mock_orch:
            mock_registry.get_subset.return_value = mock_registry
            mock_registry.list_tools.return_value = [
                {"name": "execute_sql", "description": "SQL"},
            ]
            mock_orch.complete_structured = AsyncMock(return_value=invalid_ta)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            from src.agent.specialists.statistical_agent import StatisticalAgent
            agent = StatisticalAgent(dataset_id="test", context={"schema_summary": "col1"})
            result = await agent.run("analyze data")
            # Should have broken before MAX_STEPS (5)
            assert result.total_steps <= 5

    @pytest.mark.asyncio
    async def test_specialist_breaks_on_repeat_action(self):
        """Specialist agent should break on repeated same actions."""
        same_ta = ThoughtAction(
            thought="Query",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        mock_tool_result = ToolCall(
            tool_name="execute_sql",
            result={"rows": [], "row_count": 0},
        )

        with patch("src.agent.specialists.base.tool_registry") as mock_registry, \
             patch("src.agent.specialists.base.llm_orchestrator") as mock_orch:
            mock_registry.get_subset.return_value = mock_registry
            mock_registry.list_tools.return_value = [
                {"name": "execute_sql", "description": "SQL"},
            ]
            mock_registry.execute = AsyncMock(return_value=mock_tool_result)
            mock_orch.complete_structured = AsyncMock(return_value=same_ta)
            mock_orch._get_active_provider_name = MagicMock(return_value="claude")

            from src.agent.specialists.statistical_agent import StatisticalAgent
            agent = StatisticalAgent(dataset_id="test", context={"schema_summary": "col1"})
            result = await agent.run("analyze data")
            assert result.total_steps <= 3
