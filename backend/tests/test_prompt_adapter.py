"""Tests for the provider-adaptive prompt engine.

Verifies that prompts are adapted correctly per provider:
- Cloud providers get full prompts
- Local providers get simplified prompts with JSON examples
- Context truncation works correctly
- Token estimation is reasonable
"""

import os
import tempfile

import pytest

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="datagenie_test_"))
os.environ.setdefault("DEBUG", "true")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")

from src.llm.prompt_adapter import PromptAdapter, LOCAL_QUERY_PLAN_SUFFIX, LOCAL_THOUGHT_ACTION_SUFFIX
from src.llm.token_counter import estimate_tokens, truncate_for_context, PROVIDER_CONTEXT_LIMITS


class TestPromptAdapter:
    """PromptAdapter adapts prompts per provider tier."""

    def setup_method(self):
        self.adapter = PromptAdapter()
        self.base_prompt = (
            "You are a data analysis assistant.\n\n"
            "- Always provide detailed explanations with specific numbers.\n"
            "- Consider edge cases and data quality issues.\n"
            "- Provide confidence scores with your analysis.\n"
            "- When presenting results, include both the raw numbers and percentages.\n"
            "- Consider the business context of the data you're analyzing.\n"
        )

    def test_cloud_provider_gets_full_prompt(self):
        """Claude should get the full, unmodified prompt."""
        result = self.adapter.adapt(self.base_prompt, "claude")
        assert result == self.base_prompt

    def test_openai_gets_full_prompt(self):
        """OpenAI should get the full, unmodified prompt."""
        result = self.adapter.adapt(self.base_prompt, "openai")
        assert result == self.base_prompt

    def test_ollama_gets_simplified_prompt(self):
        """Ollama should get a simplified prompt."""
        result = self.adapter.adapt(self.base_prompt, "ollama")
        # Simplified prompt should be shorter
        assert len(result) <= len(self.base_prompt)

    def test_unknown_provider_treated_as_local(self):
        """Unknown provider should get local treatment (safe default)."""
        result = self.adapter.adapt(self.base_prompt, "unknown_provider")
        # Should be simplified (treated as local)
        assert len(result) <= len(self.base_prompt)

    def test_structured_adds_query_plan_suffix_for_local(self):
        """Local LLMs should get explicit JSON format hint for QueryPlan."""
        result = self.adapter.adapt_for_structured(
            self.base_prompt, "ollama", output_type="query_plan"
        )
        assert "RESPOND ONLY WITH VALID JSON" in result
        assert "sql" in result

    def test_structured_adds_thought_action_suffix_for_local(self):
        """Local LLMs should get explicit JSON format hint for ThoughtAction."""
        result = self.adapter.adapt_for_structured(
            self.base_prompt, "ollama", output_type="thought_action"
        )
        assert "RESPOND ONLY WITH VALID JSON" in result
        assert "tool_name" in result

    def test_structured_no_suffix_for_cloud(self):
        """Cloud providers should NOT get JSON format suffixes."""
        result = self.adapter.adapt_for_structured(
            self.base_prompt, "claude", output_type="query_plan"
        )
        assert LOCAL_QUERY_PLAN_SUFFIX not in result

    def test_get_max_context_tokens_per_provider(self):
        """Each provider should have appropriate context limits."""
        assert self.adapter.get_max_context_tokens("claude") == 180_000
        assert self.adapter.get_max_context_tokens("openai") == 120_000
        assert self.adapter.get_max_context_tokens("ollama") == 6_000

    def test_get_max_context_tokens_unknown(self):
        """Unknown provider should get conservative limit."""
        assert self.adapter.get_max_context_tokens("unknown") == 6_000


class TestTokenCounter:
    """Token estimation and truncation utilities."""

    def test_estimate_tokens_basic(self):
        """4 chars per token heuristic."""
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("abcdefgh") == 2
        assert estimate_tokens("") == 0

    def test_estimate_tokens_realistic(self):
        """Realistic text should give reasonable estimates."""
        text = "The average revenue for the North region is $450.00"
        tokens = estimate_tokens(text)
        assert 10 < tokens < 20  # ~13 real tokens

    def test_truncate_within_limit(self):
        """Text within limit should not be modified."""
        text = "Short text"
        result = truncate_for_context(text, 1000, "claude")
        assert result == text
        assert "[Content truncated" not in result

    def test_truncate_exceeds_limit(self):
        """Text exceeding limit should be truncated with notice."""
        text = "x" * 10000
        result = truncate_for_context(text, 100, "ollama")
        assert len(result) < len(text)
        assert "[Content truncated" in result

    def test_truncate_respects_provider_limit(self):
        """Truncation should respect per-provider context limits."""
        text = "x" * 100000
        result = truncate_for_context(text, 999999, "ollama")
        # Ollama limit is 6000 tokens * 4 = 24000 chars
        assert len(result) <= 24000 + 100  # +100 for truncation notice

    def test_provider_context_limits_defined(self):
        """All expected providers should have limits."""
        assert "claude" in PROVIDER_CONTEXT_LIMITS
        assert "openai" in PROVIDER_CONTEXT_LIMITS
        assert "ollama" in PROVIDER_CONTEXT_LIMITS
