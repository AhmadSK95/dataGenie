"""LLM Orchestrator — central routing and management for all LLM interactions."""

import structlog
from pydantic import BaseModel

from src.core.config import settings
from src.core.exceptions import LLMProviderUnavailableError
from src.llm.providers import (
    BaseLLMProvider,
    ClaudeProvider,
    OpenAIProvider,
    OllamaProvider,
    LLMResponse,
)
from src.storage.metadata_db import get_db

logger = structlog.get_logger()


class LLMOrchestrator:
    """Routes LLM calls to the active provider with fallback support."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseLLMProvider] = {}
        self._initialize_providers()

    def _initialize_providers(self) -> None:
        """Initialize available providers based on configuration."""
        if settings.anthropic_api_key:
            self._providers["claude"] = ClaudeProvider(
                api_key=settings.anthropic_api_key,
                default_model=settings.claude_model,
            )

        if settings.openai_api_key:
            self._providers["openai"] = OpenAIProvider(
                api_key=settings.openai_api_key,
                default_model=settings.openai_model,
            )

        # Ollama is always potentially available (no API key needed)
        self._providers["ollama"] = OllamaProvider(
            base_url=settings.ollama_base_url,
            default_model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            structured_timeout_seconds=settings.ollama_structured_timeout_seconds,
        )

    def _get_active_provider_name(self) -> str:
        """Get the currently active provider from database config."""
        with get_db() as db:
            row = db.execute(
                "SELECT active_provider FROM llm_config WHERE id = 'default'"
            ).fetchone()
        return row["active_provider"] if row else settings.default_llm_provider

    def _get_provider(self, name: str | None = None) -> BaseLLMProvider:
        """Get a provider by name, falling back through the chain if needed."""
        target = name or self._get_active_provider_name()

        if target in self._providers:
            return self._providers[target]

        # Fallback chain: claude → openai → ollama
        fallback_order = ["claude", "openai", "ollama"]
        for fallback in fallback_order:
            if fallback in self._providers:
                logger.warning(
                    "provider_fallback",
                    requested=target,
                    using=fallback,
                )
                return self._providers[fallback]

        raise LLMProviderUnavailableError(
            "No LLM provider is configured. Add an API key or start Ollama."
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        provider: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Send a completion request to the active provider."""
        llm = self._get_provider(provider)

        try:
            response = await llm.complete(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            logger.info(
                "llm_complete",
                provider=response.provider,
                model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_ms=response.latency_ms,
            )
            return response

        except Exception as e:
            logger.error("llm_complete_error", provider=llm.__class__.__name__, error=str(e))
            # Try fallback
            active = self._get_active_provider_name()
            fallback_order = [p for p in ["claude", "openai", "ollama"] if p != active]
            for fallback_name in fallback_order:
                if fallback_name in self._providers:
                    try:
                        fallback = self._providers[fallback_name]
                        return await fallback.complete(
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    except Exception:
                        continue

            raise LLMProviderUnavailableError(
                f"All LLM providers failed. Last error: {e}"
            ) from e

    def _is_local_provider(self, provider: str | None = None) -> bool:
        """Check if the active or named provider is a local LLM."""
        name = provider or self._get_active_provider_name()
        return name == "ollama"

    def _add_json_example(
        self, messages: list[dict[str, str]], response_model: type[BaseModel]
    ) -> list[dict[str, str]]:
        """Add an explicit JSON schema example to messages for local LLMs."""
        schema_str = response_model.model_json_schema()
        hint = (
            f"\n\nYou MUST respond with valid JSON matching this schema:\n"
            f"{schema_str}\n"
            f"Do NOT include any text outside the JSON object."
        )
        simplified = list(messages)
        if simplified and simplified[0]["role"] == "system":
            simplified[0] = {
                "role": "system",
                "content": simplified[0]["content"] + hint,
            }
        return simplified

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        provider: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> BaseModel:
        """Send a completion request and parse into a Pydantic model."""
        llm = self._get_provider(provider)

        try:
            result = await llm.complete_structured(
                messages=messages,
                response_model=response_model,
                temperature=temperature,
                max_retries=max_retries,
            )
            logger.info(
                "llm_structured",
                provider=llm.__class__.__name__,
                model_type=response_model.__name__,
            )
            return result

        except Exception as first_error:
            logger.error(
                "llm_structured_error",
                provider=llm.__class__.__name__,
                error=str(first_error),
            )
            # Smart retry for local providers: add explicit JSON example
            if self._is_local_provider(provider):
                try:
                    simplified = self._add_json_example(messages, response_model)
                    result = await llm.complete_structured(
                        messages=simplified,
                        response_model=response_model,
                        temperature=temperature,
                        max_retries=1,
                    )
                    logger.info(
                        "llm_structured_retry_succeeded",
                        provider=llm.__class__.__name__,
                    )
                    return result
                except Exception:
                    pass
            raise first_error

    async def test_provider(self, provider_name: str) -> tuple[bool, str]:
        """Test if a specific provider is reachable."""
        if provider_name not in self._providers:
            return False, f"Provider '{provider_name}' not configured"

        provider = self._providers[provider_name]
        try:
            success = await provider.test_connection()
            return success, "Connection successful" if success else "Connection failed"
        except Exception as e:
            return False, str(e)


# Singleton instance
llm_orchestrator = LLMOrchestrator()
