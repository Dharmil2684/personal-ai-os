"""
providers/groq.py — Groq LLM Provider Adapter.

WHAT IS GROQ:
    Groq runs open-source models (Llama, Mistral, Gemma) on custom LPU (Language
    Processing Unit) hardware. It is the FASTEST inference available, often 10x
    faster than cloud providers. Currently free with API key.

    Best free models on Groq:
        llama-3.1-8b-instant   → Ultra-fast, good for simple tasks (our default)
        llama-3.1-70b-versatile → More capable, still very fast
        gemma2-9b-it            → Google's Gemma, good quality
        mixtral-8x7b-32768      → Large context (32k), good for long documents

WHY GROQ IS VALUABLE IN OUR ARCHITECTURE:
    - Failover: If Gemini is down or rate-limited, we fall back to Groq instantly
    - Speed: If a user needs a quick response, we can route to Groq's 8B model
    - Cost: Free tier is generous — good for high-frequency agents like News (Morgans)

OPENAI-COMPATIBLE API:
    Groq uses the same API format as OpenAI's chat completions endpoint.
    This is increasingly the industry standard:

        POST https://api.groq.com/openai/v1/chat/completions
        {
          "model": "llama-3.1-8b-instant",
          "messages": [{"role": "user", "content": "Hello"}],
          "temperature": 0.7,
          "max_tokens": 2048
        }

    We call this directly with httpx instead of using the openai library.
    Why? Because using httpx teaches you how the API actually works under the hood.
    The openai library is just a thin wrapper around these same HTTP calls.
"""

from typing import Any

import httpx

from core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from core.logging import get_logger
from core.types import Message, MessageRole, ModelConfig

log = get_logger("groq_provider")

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Context windows for Groq-hosted models
_CONTEXT_WINDOWS: dict[str, int] = {
    "llama-3.1-8b-instant": 128_000,
    "llama-3.1-70b-versatile": 128_000,
    "llama-3.3-70b-versatile": 128_000,
    "gemma2-9b-it": 8_192,
    "mixtral-8x7b-32768": 32_768,
}


class GroqProvider:
    """
    Adapter for Groq's LPU-accelerated inference API.

    Implements: LLMProvider Protocol (providers/base.py)

    Uses httpx.AsyncClient for direct HTTP calls (no openai SDK dependency).
    This keeps our dependency tree lean and teaches the underlying API protocol.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
    ) -> None:
        self._api_key = api_key
        self._model_name = model
        # httpx.AsyncClient is the async equivalent of requests.Session
        # Keep a single client instance for connection pooling (reuses TCP connections)
        self._client = httpx.AsyncClient(
            base_url=_GROQ_BASE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )
        log.info("groq_provider_initialized", model=model)

    @property
    def provider_name(self) -> str:
        return "groq"

    @property
    def model_name(self) -> str:
        return self._model_name

    def supports_vision(self) -> bool:
        # Groq does not currently support vision inputs
        return False

    def context_window(self) -> int:
        return _CONTEXT_WINDOWS.get(self._model_name, 32_768)

    def _build_openai_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        """
        Convert our Message objects to OpenAI-compatible format.

        This is the standard format used by Groq, OpenRouter, and most providers:
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is RAG?"},
                {"role": "assistant", "content": "RAG stands for..."},
            ]

        Note: Unlike Gemini, the OpenAI format keeps system messages IN the list.
        """
        return [
            {"role": msg.role.value, "content": msg.content}
            for msg in messages
        ]

    def _map_status_error(self, status_code: int, body: dict[str, Any]) -> ProviderError:
        """Map HTTP status codes to our typed exception hierarchy."""
        error_msg = body.get("error", {}).get("message", "Unknown error")

        if status_code == 429:
            return ProviderRateLimitError(
                f"Groq rate limit exceeded: {error_msg}",
                details={"provider": "groq", "model": self._model_name},
            )
        elif status_code in (401, 403):
            return ProviderAuthError(
                f"Groq authentication failed: {error_msg}",
                details={"provider": "groq"},
            )
        elif status_code >= 500:
            return ProviderUnavailableError(
                f"Groq service error ({status_code}): {error_msg}",
                details={"provider": "groq", "status_code": status_code},
            )
        else:
            return ProviderError(
                f"Groq API error ({status_code}): {error_msg}",
                details={"provider": "groq", "status_code": status_code},
            )

    async def complete(self, messages: list[Message], config: ModelConfig) -> str:
        """Generate a text completion via Groq's OpenAI-compatible API."""
        try:
            payload: dict[str, Any] = {
                "model": config.model,
                "messages": self._build_openai_messages(messages),
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
            }

            response = await self._client.post("/chat/completions", json=payload)

            if response.status_code != 200:
                raise self._map_status_error(response.status_code, response.json())

            data = response.json()

            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError) as exc:
                raise ProviderResponseError(
                    f"Groq returned unexpected response structure: {exc}",
                    details={"provider": "groq", "response": str(data)[:200]},
                ) from exc

            if not content:
                raise ProviderResponseError(
                    "Groq returned empty content",
                    details={"provider": "groq", "model": config.model},
                )

            log.info(
                "groq_complete",
                model=config.model,
                messages=len(messages),
                tokens_used=data.get("usage", {}),
            )
            return content

        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "Groq request timed out",
                details={"provider": "groq"},
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Groq network error: {exc}",
                details={"provider": "groq"},
            ) from exc

    async def embed(self, text: str) -> list[float]:
        """
        Groq does not provide an embedding API.

        We raise NotImplementedError here because the Provider Registry
        always routes embed() calls to Gemini. This method will never be
        called in normal operation — but if it somehow is, it fails loudly
        rather than silently returning wrong data.
        """
        raise NotImplementedError(
            "Groq does not support embeddings. "
            "Embeddings are always handled by GeminiProvider."
        )

    async def close(self) -> None:
        """Close the httpx client. Call this on application shutdown."""
        await self._client.aclose()
