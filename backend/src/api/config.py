"""LLM configuration API routes."""

from fastapi import APIRouter, HTTPException

from src.models.schemas import LLMConfig, LLMTestResult
from src.storage.metadata_db import get_db

router = APIRouter()


@router.get("/llm", response_model=LLMConfig)
async def get_llm_config() -> LLMConfig:
    """Get current LLM configuration."""
    with get_db() as db:
        row = db.execute("SELECT * FROM llm_config WHERE id = 'default'").fetchone()

    if not row:
        return LLMConfig()

    return LLMConfig(
        active_provider=row["active_provider"],
        claude_model=row["claude_model"],
        openai_model=row["openai_model"],
        ollama_model=row["ollama_model"],
        ollama_base_url=row["ollama_base_url"],
    )


@router.put("/llm", response_model=LLMConfig)
async def update_llm_config(config: LLMConfig) -> LLMConfig:
    """Update LLM configuration."""
    with get_db() as db:
        db.execute(
            "UPDATE llm_config SET active_provider = ?, claude_model = ?, "
            "openai_model = ?, ollama_model = ?, ollama_base_url = ? "
            "WHERE id = 'default'",
            (
                config.active_provider,
                config.claude_model,
                config.openai_model,
                config.ollama_model,
                config.ollama_base_url,
            ),
        )

    return config


@router.post("/llm/test", response_model=LLMTestResult)
async def test_llm_connection(provider: str | None = None) -> LLMTestResult:
    """Test connection to the active (or specified) LLM provider."""
    import time

    from src.llm.orchestrator import llm_orchestrator

    target = provider or "claude"
    start = time.monotonic()

    success, message = await llm_orchestrator.test_provider(target)
    latency = (time.monotonic() - start) * 1000

    return LLMTestResult(
        provider=target,
        model=target,
        success=success,
        latency_ms=latency if success else None,
        error=None if success else message,
    )


@router.get("/llm/models")
async def list_available_models() -> dict:
    """List available models for each provider."""
    # TODO: Query Ollama for local models, return static lists for cloud
    return {
        "claude": [
            {"id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6"},
            {"id": "claude-haiku-4-5-20251001", "name": "Claude Haiku 4.5"},
        ],
        "openai": [
            {"id": "gpt-4o", "name": "GPT-4o"},
            {"id": "gpt-4o-mini", "name": "GPT-4o Mini"},
        ],
        "ollama": [],  # Populated dynamically when Ollama is available
    }
