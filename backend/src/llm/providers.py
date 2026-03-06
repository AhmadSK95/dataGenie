"""LLM provider clients for Claude, OpenAI, and Ollama."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class LLMResponse(BaseModel):
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Send a completion request to the LLM."""

    @abstractmethod
    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> Any:
        """Send a completion request and parse response into a Pydantic model."""

    @abstractmethod
    async def test_connection(self) -> bool:
        """Test if the provider is reachable and configured."""


class ClaudeProvider(BaseLLMProvider):
    """Anthropic Claude API provider."""

    def __init__(self, api_key: str, default_model: str = "claude-sonnet-4-6") -> None:
        self.api_key = api_key
        self.default_model = default_model
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=self.api_key)
        return self._client

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        import time
        client = self._get_client()
        start = time.monotonic()

        # Separate system message from user/assistant messages
        system_msg = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                chat_messages.append(msg)

        response = await client.messages.create(
            model=model or self.default_model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_msg if system_msg else "",
            messages=chat_messages,
        )

        latency = (time.monotonic() - start) * 1000

        return LLMResponse(
            content=response.content[0].text,
            model=response.model,
            provider="claude",
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            latency_ms=latency,
        )

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> Any:
        import instructor
        client = instructor.from_anthropic(self._get_client())

        # Separate system message
        system_msg = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                chat_messages.append(msg)

        return await client.messages.create(
            model=model or self.default_model,
            max_tokens=16384,
            temperature=temperature,
            system=system_msg if system_msg else "",
            messages=chat_messages,
            response_model=response_model,
            max_retries=max_retries,
        )

    async def test_connection(self) -> bool:
        try:
            response = await self.complete(
                [{"role": "user", "content": "Say 'ok'"}],
                max_tokens=10,
            )
            return len(response.content) > 0
        except Exception:
            return False


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: str, default_model: str = "gpt-4o") -> None:
        self.api_key = api_key
        self.default_model = default_model
        self._client = None

    def _get_client(self):
        if self._client is None:
            import openai
            self._client = openai.AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        import time
        client = self._get_client()
        start = time.monotonic()

        response = await client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        latency = (time.monotonic() - start) * 1000

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model,
            provider="openai",
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            latency_ms=latency,
        )

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> Any:
        import instructor
        client = instructor.from_openai(self._get_client())

        return await client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
            response_model=response_model,
            max_retries=max_retries,
        )

    async def test_connection(self) -> bool:
        try:
            response = await self.complete(
                [{"role": "user", "content": "Say 'ok'"}],
                max_tokens=10,
            )
            return len(response.content) > 0
        except Exception:
            return False


class OllamaProvider(BaseLLMProvider):
    """Ollama local LLM provider."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3.1",
        timeout_seconds: int = 60,
        structured_timeout_seconds: int = 90,
    ) -> None:
        self.base_url = base_url
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.structured_timeout_seconds = structured_timeout_seconds

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        import asyncio
        import time
        import ollama
        start = time.monotonic()

        client = ollama.AsyncClient(host=self.base_url)
        response = await asyncio.wait_for(
            client.chat(
                model=model or self.default_model,
                messages=messages,
                options={"temperature": temperature, "num_predict": max_tokens},
            ),
            timeout=self.timeout_seconds,
        )

        latency = (time.monotonic() - start) * 1000

        return LLMResponse(
            content=response["message"]["content"],
            model=model or self.default_model,
            provider="ollama",
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
            latency_ms=latency,
        )

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        model: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> Any:
        import asyncio
        import instructor
        from openai import AsyncOpenAI

        # Use Ollama's OpenAI-compatible endpoint — instructor.from_openai
        # requires a real AsyncOpenAI client (not ollama.AsyncClient).
        oai_client = AsyncOpenAI(
            base_url=f"{self.base_url}/v1",
            api_key="ollama",  # Ollama doesn't need auth
        )
        client = instructor.from_openai(oai_client, mode=instructor.Mode.JSON)

        return await asyncio.wait_for(
            client.chat.completions.create(
                model=model or self.default_model,
                messages=messages,
                temperature=temperature,
                response_model=response_model,
                max_retries=max_retries,
            ),
            timeout=self.structured_timeout_seconds,
        )

    async def test_connection(self) -> bool:
        try:
            import ollama
            client = ollama.AsyncClient(host=self.base_url)
            await client.list()
            return True
        except Exception:
            return False
