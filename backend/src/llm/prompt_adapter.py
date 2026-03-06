"""Provider-adaptive prompt engine.

Adapts prompts based on the active LLM provider's capabilities.
Claude/OpenAI get full nuanced prompts. Local LLMs get compact,
direct, example-driven prompts to fit smaller context windows
and lower instruction-following ability.
"""

from src.llm.token_counter import PROVIDER_CONTEXT_LIMITS

# Prompt suffixes for local LLMs on critical structured outputs
LOCAL_QUERY_PLAN_SUFFIX = """

RESPOND ONLY WITH VALID JSON matching this exact schema:
{"interpretation": "...", "columns_used": [{"name": "...", "reason": "..."}], "sql": "SELECT ... FROM ...", "method": "descriptive_groupby", "method_rationale": "...", "assumptions": [], "limitations": []}

CRITICAL: The sql field must contain valid DuckDB SQL. Only use columns from the schema above."""

LOCAL_THOUGHT_ACTION_SUFFIX = """

RESPOND ONLY WITH VALID JSON. Pick ONE option:
Option A (use a tool): {"thought": "...", "tool_name": "<name from list above>", "tool_arguments": {...}}
Option B (final answer): {"thought": "...", "final_answer": "..."}"""


class PromptAdapter:
    """Adapts prompts based on active LLM provider capabilities."""

    PROVIDER_PROFILES = {
        "claude": {
            "tier": "cloud",
            "context_window": 200_000,
            "structured_reliability": "high",
        },
        "openai": {
            "tier": "cloud",
            "context_window": 128_000,
            "structured_reliability": "high",
        },
        "ollama": {
            "tier": "local",
            "context_window": 8_000,
            "structured_reliability": "medium",
        },
    }

    def adapt(self, base_prompt: str, provider: str) -> str:
        """Adapt prompt for the given provider."""
        profile = self.PROVIDER_PROFILES.get(
            provider, self.PROVIDER_PROFILES["ollama"]
        )

        if profile["tier"] == "local":
            return self._simplify_for_local(base_prompt)
        return base_prompt

    def adapt_for_structured(
        self, base_prompt: str, provider: str, output_type: str = ""
    ) -> str:
        """Adapt prompt and add structured output hints for local LLMs."""
        adapted = self.adapt(base_prompt, provider)
        profile = self.PROVIDER_PROFILES.get(
            provider, self.PROVIDER_PROFILES["ollama"]
        )

        if profile["tier"] == "local":
            if output_type == "query_plan":
                adapted += LOCAL_QUERY_PLAN_SUFFIX
            elif output_type == "thought_action":
                adapted += LOCAL_THOUGHT_ACTION_SUFFIX

        return adapted

    def _simplify_for_local(self, prompt: str) -> str:
        """Make prompt more direct for local LLMs.

        Strips verbose explanations while keeping core instructions.
        Aims for ~40% token reduction.
        """
        lines = prompt.split("\n")
        essential = []
        for line in lines:
            stripped = line.strip()
            # Keep non-empty lines that are short or aren't just explanatory bullets
            if stripped and (
                not stripped.startswith("- ") or len(stripped) < 100
            ):
                essential.append(line)
        # Cap total lines for local context
        return "\n".join(essential[:40])

    def get_max_context_tokens(self, provider: str) -> int:
        """Get the max context window for a provider."""
        return PROVIDER_CONTEXT_LIMITS.get(provider, 6_000)


prompt_adapter = PromptAdapter()
