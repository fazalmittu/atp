"""LLM Client - Pluggable adapter for language model calls."""

import json
import time
from abc import ABC, abstractmethod
from typing import Any, Type, TypeVar

from pydantic import BaseModel

from core.types import LLMMessage, LLMResponse


T = TypeVar("T", bound=BaseModel)


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    provider: str = "unknown"

    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a completion request to the LLM."""
        pass

    async def structured(
        self,
        messages: list[LLMMessage],
        schema: Type[T],
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> T:
        """Request a structured response matching a Pydantic schema."""
        # Add schema instruction to messages
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system_addition = f"""

You must respond with valid JSON matching this schema:
```json
{schema_json}
```

Respond ONLY with the JSON object, no other text."""

        augmented_messages = list(messages)
        if augmented_messages and augmented_messages[0].role == "system":
            augmented_messages[0] = LLMMessage(
                role="system",
                content=augmented_messages[0].content + system_addition,
            )
        else:
            augmented_messages.insert(
                0,
                LLMMessage(role="system", content=system_addition.strip()),
            )

        response = await self.complete(
            augmented_messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

        # Parse the response
        content = response.content.strip()

        # Handle markdown code blocks
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first line (```json or ```) and last line (```)
            content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            data = json.loads(content)
            return schema.model_validate(data)
        except (json.JSONDecodeError, Exception) as e:
            raise ValueError(f"Failed to parse LLM response as {schema.__name__}: {e}\nContent: {content[:500]}")


class OpenAIClient(LLMClient):
    """OpenAI API client."""

    provider = "openai"

    def __init__(self, api_key: str, default_model: str = "gpt-4o"):
        self.api_key = api_key
        self.default_model = default_model
        self._client = None

    def _get_client(self):
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def complete(
        self,
        messages: list[LLMMessage],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a completion request to OpenAI."""
        client = self._get_client()
        model = model or self.default_model

        start_time = time.monotonic()

        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_completion_tokens=max_tokens,  # Updated for newer OpenAI API
            **kwargs,
        )

        latency_ms = int((time.monotonic() - start_time) * 1000)

        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            model=model,
            provider=self.provider,
            latency_ms=latency_ms,
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
        )


class MockLLMClient(LLMClient):
    """Mock LLM client for testing."""

    provider = "mock"

    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.call_index = 0
        self.call_history: list[list[LLMMessage]] = []

    async def complete(
        self,
        messages: list[LLMMessage],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Return a mock response."""
        self.call_history.append(messages)

        if self.responses and self.call_index < len(self.responses):
            content = self.responses[self.call_index]
            self.call_index += 1
        else:
            content = '{"status": "mock_response", "message": "This is a mock LLM response"}'

        return LLMResponse(
            content=content,
            tokens_in=sum(len(m.content) // 4 for m in messages),  # Rough estimate
            tokens_out=len(content) // 4,
            model=model or "mock-model",
            provider=self.provider,
            latency_ms=10,
        )

    def add_response(self, response: str) -> None:
        """Add a response to the queue."""
        self.responses.append(response)

    def reset(self) -> None:
        """Reset the mock state."""
        self.call_index = 0
        self.call_history = []


def create_llm_client(
    provider: str = "openai",
    api_key: str = "",
    model: str = "gpt-4o",
    **kwargs: Any,
) -> LLMClient:
    """Factory function to create an LLM client."""
    if provider == "openai":
        return OpenAIClient(api_key=api_key, default_model=model)
    elif provider == "mock":
        return MockLLMClient(**kwargs)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")

