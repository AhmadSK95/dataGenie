"""Token counting and context truncation utilities.

Uses a simple heuristic (4 chars per token) to estimate token counts
and prevent context window overflow, especially for local LLMs with
small context windows.
"""

# Conservative context window limits per provider (in tokens)
PROVIDER_CONTEXT_LIMITS = {
    "claude": 180_000,
    "openai": 120_000,
    "ollama": 6_000,
}


def estimate_tokens(text: str) -> int:
    """Rough token count (4 chars per token heuristic)."""
    return len(text) // 4


def truncate_for_context(text: str, max_tokens: int, provider: str) -> str:
    """Truncate text to fit within provider's context window.

    Args:
        text: The text to potentially truncate.
        max_tokens: Caller-specified max tokens for this content.
        provider: Provider name ("claude", "openai", "ollama").

    Returns:
        Original text if it fits, or truncated text with a notice.
    """
    limit = min(max_tokens, PROVIDER_CONTEXT_LIMITS.get(provider, 6_000))
    max_chars = limit * 4

    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[Content truncated to fit context window]"
    return text
