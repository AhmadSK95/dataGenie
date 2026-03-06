"""Tests for LLM provider layer — orchestrator routing, fallback, and cross-provider behavior.

Product essentials tested:
- LLMOrchestrator initializes providers from config
- LLMOrchestrator routes to the active provider
- LLMOrchestrator falls back through chain on failure
- ClaudeProvider separates system messages correctly
- OpenAIProvider passes messages directly
- OllamaProvider uses correct client options
- complete_structured parses into Pydantic models
- Anti-hallucination prompt content is present in specialist messages
- Provider test_connection works for each provider type
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from src.llm.orchestrator import LLMOrchestrator
from src.llm.providers import (
    BaseLLMProvider,
    ClaudeProvider,
    LLMResponse,
    OllamaProvider,
    OpenAIProvider,
)


# === Mock Fixtures ===


class MockStructuredResponse(BaseModel):
    """A simple model for testing structured output."""
    answer: str = ""
    confidence: float = 0.0


@pytest.fixture
def mock_claude_response():
    """A mock Anthropic API response."""
    mock = MagicMock()
    mock.content = [MagicMock(text="Test response from Claude")]
    mock.model = "claude-sonnet-4-6"
    mock.usage = MagicMock(input_tokens=100, output_tokens=50)
    return mock


@pytest.fixture
def mock_openai_response():
    """A mock OpenAI API response."""
    mock = MagicMock()
    mock.choices = [MagicMock(message=MagicMock(content="Test response from OpenAI"))]
    mock.model = "gpt-4o"
    mock.usage = MagicMock(prompt_tokens=100, completion_tokens=50)
    return mock


@pytest.fixture
def mock_ollama_response():
    """A mock Ollama API response."""
    return {
        "message": {"content": "Test response from Ollama"},
        "model": "llama3.1",
        "prompt_eval_count": 100,
        "eval_count": 50,
    }


# === LLMOrchestrator Tests ===


class TestLLMOrchestratorInit:
    """Orchestrator should initialize available providers from config."""

    @patch("src.llm.orchestrator.settings")
    def test_initializes_claude_when_key_present(self, mock_settings):
        """Should create ClaudeProvider when ANTHROPIC_API_KEY is set."""
        mock_settings.anthropic_api_key = "sk-ant-test"
        mock_settings.claude_model = "claude-sonnet-4-6"
        mock_settings.openai_api_key = ""
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.1"

        orchestrator = LLMOrchestrator()

        assert "claude" in orchestrator._providers
        assert isinstance(orchestrator._providers["claude"], ClaudeProvider)

    @patch("src.llm.orchestrator.settings")
    def test_initializes_openai_when_key_present(self, mock_settings):
        """Should create OpenAIProvider when OPENAI_API_KEY is set."""
        mock_settings.anthropic_api_key = ""
        mock_settings.openai_api_key = "sk-openai-test"
        mock_settings.openai_model = "gpt-4o"
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.1"

        orchestrator = LLMOrchestrator()

        assert "openai" in orchestrator._providers
        assert isinstance(orchestrator._providers["openai"], OpenAIProvider)

    @patch("src.llm.orchestrator.settings")
    def test_always_initializes_ollama(self, mock_settings):
        """Should always create OllamaProvider (no key needed)."""
        mock_settings.anthropic_api_key = ""
        mock_settings.openai_api_key = ""
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.1"

        orchestrator = LLMOrchestrator()

        assert "ollama" in orchestrator._providers
        assert isinstance(orchestrator._providers["ollama"], OllamaProvider)

    @patch("src.llm.orchestrator.settings")
    def test_initializes_all_three_providers(self, mock_settings):
        """Should create all three providers when all keys are set."""
        mock_settings.anthropic_api_key = "sk-ant-test"
        mock_settings.claude_model = "claude-sonnet-4-6"
        mock_settings.openai_api_key = "sk-openai-test"
        mock_settings.openai_model = "gpt-4o"
        mock_settings.ollama_base_url = "http://localhost:11434"
        mock_settings.ollama_model = "llama3.1"

        orchestrator = LLMOrchestrator()

        assert len(orchestrator._providers) == 3


class TestLLMOrchestratorRouting:
    """Orchestrator should route to the active provider."""

    @pytest.mark.asyncio
    async def test_routes_to_active_provider(self):
        """Should call the active provider's complete method."""
        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        mock_provider = AsyncMock(spec=BaseLLMProvider)
        mock_provider.complete.return_value = LLMResponse(
            content="Response", model="test", provider="test"
        )
        orchestrator._providers["test"] = mock_provider

        with patch.object(orchestrator, "_get_active_provider_name", return_value="test"):
            result = await orchestrator.complete(
                messages=[{"role": "user", "content": "Hello"}]
            )

        assert result.content == "Response"
        mock_provider.complete.assert_called_once()

    @pytest.mark.asyncio
    async def test_explicit_provider_override(self):
        """Should use the explicitly requested provider over active."""
        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        active_provider = AsyncMock(spec=BaseLLMProvider)
        explicit_provider = AsyncMock(spec=BaseLLMProvider)
        explicit_provider.complete.return_value = LLMResponse(
            content="Explicit", model="explicit", provider="explicit"
        )

        orchestrator._providers["active"] = active_provider
        orchestrator._providers["explicit"] = explicit_provider

        with patch.object(orchestrator, "_get_active_provider_name", return_value="active"):
            result = await orchestrator.complete(
                messages=[{"role": "user", "content": "Hello"}],
                provider="explicit",
            )

        assert result.content == "Explicit"
        active_provider.complete.assert_not_called()


class TestLLMOrchestratorFallback:
    """Orchestrator should fall back through provider chain on failure."""

    @pytest.mark.asyncio
    async def test_falls_back_on_primary_failure(self):
        """Should try fallback providers when primary fails."""
        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        primary = AsyncMock(spec=BaseLLMProvider)
        primary.complete.side_effect = Exception("Primary failed")

        fallback = AsyncMock(spec=BaseLLMProvider)
        fallback.complete.return_value = LLMResponse(
            content="Fallback response", model="fallback", provider="openai"
        )

        orchestrator._providers["claude"] = primary
        orchestrator._providers["openai"] = fallback

        with patch.object(orchestrator, "_get_active_provider_name", return_value="claude"):
            result = await orchestrator.complete(
                messages=[{"role": "user", "content": "Hello"}]
            )

        assert result.content == "Fallback response"

    @pytest.mark.asyncio
    async def test_raises_when_all_providers_fail(self):
        """Should raise when all providers fail."""
        from src.core.exceptions import LLMProviderUnavailableError

        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        provider1 = AsyncMock(spec=BaseLLMProvider)
        provider1.complete.side_effect = Exception("Failed 1")
        provider2 = AsyncMock(spec=BaseLLMProvider)
        provider2.complete.side_effect = Exception("Failed 2")

        orchestrator._providers["claude"] = provider1
        orchestrator._providers["ollama"] = provider2

        with patch.object(orchestrator, "_get_active_provider_name", return_value="claude"):
            with pytest.raises(LLMProviderUnavailableError, match="All LLM providers failed"):
                await orchestrator.complete(
                    messages=[{"role": "user", "content": "Hello"}]
                )

    @pytest.mark.asyncio
    async def test_fallback_chain_order(self):
        """Fallback should follow order: claude → openai → ollama."""
        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        claude = AsyncMock(spec=BaseLLMProvider)
        claude.complete.side_effect = Exception("Claude failed")
        openai = AsyncMock(spec=BaseLLMProvider)
        openai.complete.side_effect = Exception("OpenAI failed")
        ollama = AsyncMock(spec=BaseLLMProvider)
        ollama.complete.return_value = LLMResponse(
            content="Ollama response", model="llama3.1", provider="ollama"
        )

        orchestrator._providers["claude"] = claude
        orchestrator._providers["openai"] = openai
        orchestrator._providers["ollama"] = ollama

        with patch.object(orchestrator, "_get_active_provider_name", return_value="claude"):
            result = await orchestrator.complete(
                messages=[{"role": "user", "content": "Hello"}]
            )

        assert result.content == "Ollama response"
        assert result.provider == "ollama"


# === Provider-Specific Tests ===


class TestClaudeProvider:
    """ClaudeProvider should separate system messages and format correctly."""

    @pytest.mark.asyncio
    async def test_separates_system_message(self, mock_claude_response):
        """Should extract system message and pass user messages separately."""
        provider = ClaudeProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_client.messages.create.return_value = mock_claude_response
        provider._client = mock_client

        messages = [
            {"role": "system", "content": "You are a data analyst."},
            {"role": "user", "content": "What is the average?"},
        ]

        result = await provider.complete(messages=messages)

        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["system"] == "You are a data analyst."
        assert len(call_kwargs["messages"]) == 1
        assert call_kwargs["messages"][0]["role"] == "user"
        assert result.provider == "claude"

    @pytest.mark.asyncio
    async def test_returns_correct_response_format(self, mock_claude_response):
        """Should return LLMResponse with correct fields."""
        provider = ClaudeProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_client.messages.create.return_value = mock_claude_response
        provider._client = mock_client

        result = await provider.complete(
            messages=[{"role": "user", "content": "Test"}]
        )

        assert isinstance(result, LLMResponse)
        assert result.content == "Test response from Claude"
        assert result.provider == "claude"
        assert result.prompt_tokens == 100
        assert result.completion_tokens == 50
        assert result.latency_ms > 0


class TestOpenAIProvider:
    """OpenAIProvider should pass messages directly in OpenAI format."""

    @pytest.mark.asyncio
    async def test_passes_messages_directly(self, mock_openai_response):
        """Should pass all messages (including system) to OpenAI."""
        provider = OpenAIProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        provider._client = mock_client

        messages = [
            {"role": "system", "content": "You are a data analyst."},
            {"role": "user", "content": "What is the average?"},
        ]

        result = await provider.complete(messages=messages)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert len(call_kwargs["messages"]) == 2
        assert call_kwargs["messages"][0]["role"] == "system"
        assert result.provider == "openai"

    @pytest.mark.asyncio
    async def test_returns_correct_response_format(self, mock_openai_response):
        """Should return LLMResponse with correct fields."""
        provider = OpenAIProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        provider._client = mock_client

        result = await provider.complete(
            messages=[{"role": "user", "content": "Test"}]
        )

        assert isinstance(result, LLMResponse)
        assert result.content == "Test response from OpenAI"
        assert result.provider == "openai"
        assert result.prompt_tokens == 100


class TestOllamaProvider:
    """OllamaProvider should use correct client options."""

    @pytest.mark.asyncio
    async def test_passes_temperature_in_options(self, mock_ollama_response):
        """Should pass temperature and num_predict in options dict."""
        provider = OllamaProvider(base_url="http://localhost:11434")

        with patch("ollama.AsyncClient") as MockClient:
            mock_instance = AsyncMock()
            mock_instance.chat.return_value = mock_ollama_response
            MockClient.return_value = mock_instance

            result = await provider.complete(
                messages=[{"role": "user", "content": "Test"}],
                temperature=0.5,
                max_tokens=2048,
            )

            call_kwargs = mock_instance.chat.call_args[1]
            assert call_kwargs["options"]["temperature"] == 0.5
            assert call_kwargs["options"]["num_predict"] == 2048
            assert result.provider == "ollama"
            assert result.content == "Test response from Ollama"


# === Structured Output Tests ===


class TestStructuredOutput:
    """complete_structured should parse LLM responses into Pydantic models."""

    @pytest.mark.asyncio
    async def test_claude_structured_output(self):
        """ClaudeProvider.complete_structured should return a Pydantic model."""
        provider = ClaudeProvider(api_key="test-key")

        mock_instructor_client = AsyncMock()
        mock_instructor_client.messages.create.return_value = MockStructuredResponse(
            answer="The average is 42", confidence=0.95
        )

        with patch("instructor.from_anthropic", return_value=mock_instructor_client):
            provider._client = MagicMock()  # raw client (instructor wraps it)

            result = await provider.complete_structured(
                messages=[{"role": "user", "content": "What is the average?"}],
                response_model=MockStructuredResponse,
            )

        assert isinstance(result, MockStructuredResponse)
        assert result.answer == "The average is 42"
        assert result.confidence == 0.95

    @pytest.mark.asyncio
    async def test_openai_structured_output(self):
        """OpenAIProvider.complete_structured should return a Pydantic model."""
        provider = OpenAIProvider(api_key="test-key")

        mock_instructor_client = AsyncMock()
        mock_instructor_client.chat.completions.create.return_value = MockStructuredResponse(
            answer="Revenue is $1M", confidence=0.88
        )

        with patch("instructor.from_openai", return_value=mock_instructor_client):
            provider._client = MagicMock()

            result = await provider.complete_structured(
                messages=[{"role": "user", "content": "Total revenue?"}],
                response_model=MockStructuredResponse,
            )

        assert isinstance(result, MockStructuredResponse)
        assert result.answer == "Revenue is $1M"


# === Anti-Hallucination Tests ===


class TestAntiHallucination:
    """Specialist prompts and synthesis must include anti-hallucination rules."""

    def test_specialist_base_includes_anti_hallucination(self):
        """SpecialistAgent._build_messages should include anti-hallucination rules."""
        from src.agent.specialists.data_quality_agent import DataQualityAgent

        with patch("src.agent.specialists.base.tool_registry") as mock_reg:
            mock_subset = MagicMock()
            mock_subset.list_tools.return_value = [
                {"name": "execute_sql", "description": "Run SQL"},
            ]
            mock_reg.get_subset.return_value = mock_subset

            agent = DataQualityAgent(dataset_id="test-ds", context={})
            messages = agent._build_messages("Check quality")

        system_content = messages[0]["content"]
        assert "ANTI-HALLUCINATION" in system_content
        assert "NEVER invent" in system_content
        assert "ONLY cite specific numbers" in system_content

    def test_react_system_prompt_includes_anti_hallucination(self):
        """REACT_SYSTEM_PROMPT should guide against fabrication."""
        from src.llm.prompts import REACT_SYSTEM_PROMPT

        prompt = REACT_SYSTEM_PROMPT.lower()
        assert "never say \"significant\" without" in prompt

    def test_result_summary_prompt_includes_anti_hallucination(self):
        """RESULT_SUMMARY_PROMPT should include anti-hallucination clause."""
        from src.llm.prompts import RESULT_SUMMARY_PROMPT

        assert "ANTI-HALLUCINATION" in RESULT_SUMMARY_PROMPT
        assert "ONLY reference numbers" in RESULT_SUMMARY_PROMPT
        assert "Do NOT invent" in RESULT_SUMMARY_PROMPT

    def test_orchestrator_synthesis_includes_anti_hallucination(self):
        """OrchestratorAgent synthesis prompt should include anti-hallucination rules."""
        from src.agent.orchestrator_agent import OrchestratorAgent

        agent = OrchestratorAgent(dataset_id="test-ds")

        # The synthesis prompt is embedded in _synthesize method — check the source
        import inspect
        source = inspect.getsource(agent._synthesize)
        assert "ANTI-HALLUCINATION" in source
        assert "NEVER invent" in source


# === Cross-Provider Consistency Tests ===


class TestCrossProviderConsistency:
    """All providers should produce consistent response formats."""

    @pytest.mark.asyncio
    async def test_all_providers_return_llm_response(self):
        """Every provider.complete() should return an LLMResponse with all fields."""
        providers_and_mocks = []

        # Claude
        claude = ClaudeProvider(api_key="test")
        mock_claude_client = AsyncMock()
        mock_claude_resp = MagicMock()
        mock_claude_resp.content = [MagicMock(text="Claude answer")]
        mock_claude_resp.model = "claude-sonnet-4-6"
        mock_claude_resp.usage = MagicMock(input_tokens=50, output_tokens=25)
        mock_claude_client.messages.create.return_value = mock_claude_resp
        claude._client = mock_claude_client
        providers_and_mocks.append(("claude", claude))

        # OpenAI
        openai_prov = OpenAIProvider(api_key="test")
        mock_openai_client = AsyncMock()
        mock_openai_resp = MagicMock()
        mock_openai_resp.choices = [MagicMock(message=MagicMock(content="OpenAI answer"))]
        mock_openai_resp.model = "gpt-4o"
        mock_openai_resp.usage = MagicMock(prompt_tokens=50, completion_tokens=25)
        mock_openai_client.chat.completions.create.return_value = mock_openai_resp
        openai_prov._client = mock_openai_client
        providers_and_mocks.append(("openai", openai_prov))

        # Ollama
        ollama_prov = OllamaProvider()
        with patch("ollama.AsyncClient") as MockOllamaClient:
            mock_ollama_instance = AsyncMock()
            mock_ollama_instance.chat.return_value = {
                "message": {"content": "Ollama answer"},
                "prompt_eval_count": 50,
                "eval_count": 25,
            }
            MockOllamaClient.return_value = mock_ollama_instance

            messages = [{"role": "user", "content": "Test"}]

            for name, provider in providers_and_mocks:
                result = await provider.complete(messages=messages)
                assert isinstance(result, LLMResponse), f"{name} didn't return LLMResponse"
                assert result.content, f"{name} returned empty content"
                assert result.provider, f"{name} missing provider field"
                assert result.model, f"{name} missing model field"
                assert result.prompt_tokens >= 0, f"{name} missing prompt_tokens"
                assert result.completion_tokens >= 0, f"{name} missing completion_tokens"
                assert result.latency_ms >= 0, f"{name} missing latency_ms"

            # Also test Ollama
            result = await ollama_prov.complete(messages=messages)
            assert isinstance(result, LLMResponse)
            assert result.content == "Ollama answer"
            assert result.provider == "ollama"

    @pytest.mark.asyncio
    async def test_all_providers_handle_multi_turn(self):
        """All providers should handle multi-turn conversation messages."""
        messages = [
            {"role": "system", "content": "You are a data analyst."},
            {"role": "user", "content": "What is the average revenue?"},
            {"role": "assistant", "content": "The average revenue is $250."},
            {"role": "user", "content": "Break that down by region."},
        ]

        # Claude: separates system, passes rest
        claude = ClaudeProvider(api_key="test")
        mock_claude_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.content = [MagicMock(text="Breakdown by region")]
        mock_resp.model = "claude-sonnet-4-6"
        mock_resp.usage = MagicMock(input_tokens=100, output_tokens=50)
        mock_claude_client.messages.create.return_value = mock_resp
        claude._client = mock_claude_client

        result = await claude.complete(messages=messages)
        call_kwargs = mock_claude_client.messages.create.call_args[1]
        assert call_kwargs["system"] == "You are a data analyst."
        assert len(call_kwargs["messages"]) == 3  # user, assistant, user (no system)

        # OpenAI: passes all messages including system
        openai_prov = OpenAIProvider(api_key="test")
        mock_openai_client = AsyncMock()
        mock_oai_resp = MagicMock()
        mock_oai_resp.choices = [MagicMock(message=MagicMock(content="Regional breakdown"))]
        mock_oai_resp.model = "gpt-4o"
        mock_oai_resp.usage = MagicMock(prompt_tokens=100, completion_tokens=50)
        mock_openai_client.chat.completions.create.return_value = mock_oai_resp
        openai_prov._client = mock_openai_client

        result = await openai_prov.complete(messages=messages)
        call_kwargs = mock_openai_client.chat.completions.create.call_args[1]
        assert len(call_kwargs["messages"]) == 4  # all including system


# === Provider Test Connection ===


class TestProviderConnection:
    """test_connection should verify provider reachability."""

    @pytest.mark.asyncio
    async def test_claude_connection_success(self):
        """Should return True when Claude API responds."""
        provider = ClaudeProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.content = [MagicMock(text="ok")]
        mock_resp.model = "claude-sonnet-4-6"
        mock_resp.usage = MagicMock(input_tokens=5, output_tokens=1)
        mock_client.messages.create.return_value = mock_resp
        provider._client = mock_client

        success = await provider.test_connection()
        assert success is True

    @pytest.mark.asyncio
    async def test_claude_connection_failure(self):
        """Should return False when Claude API fails."""
        provider = ClaudeProvider(api_key="invalid-key")

        mock_client = AsyncMock()
        mock_client.messages.create.side_effect = Exception("Auth failed")
        provider._client = mock_client

        success = await provider.test_connection()
        assert success is False

    @pytest.mark.asyncio
    async def test_openai_connection_success(self):
        """Should return True when OpenAI API responds."""
        provider = OpenAIProvider(api_key="test-key")

        mock_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock(message=MagicMock(content="ok"))]
        mock_resp.model = "gpt-4o"
        mock_resp.usage = MagicMock(prompt_tokens=5, completion_tokens=1)
        mock_client.chat.completions.create.return_value = mock_resp
        provider._client = mock_client

        success = await provider.test_connection()
        assert success is True

    @pytest.mark.asyncio
    async def test_ollama_connection_failure(self):
        """Should return False when Ollama is not running."""
        provider = OllamaProvider(base_url="http://localhost:99999")

        with patch("ollama.AsyncClient") as MockClient:
            mock_instance = AsyncMock()
            mock_instance.list.side_effect = Exception("Connection refused")
            MockClient.return_value = mock_instance

            success = await provider.test_connection()
            assert success is False

    @pytest.mark.asyncio
    async def test_orchestrator_test_provider_unknown(self):
        """Orchestrator.test_provider should return False for unknown provider."""
        orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
        orchestrator._providers = {}

        success, msg = await orchestrator.test_provider("nonexistent")
        assert success is False
        assert "not configured" in msg
