"""
providers/gemini.py — Google Gemini LLM Provider Adapter.

SDK MIGRATION NOTE (important for your learning):
    The old `google-generativeai` package is DEPRECATED as of 2025.
    It was replaced by the official `google-genai` package.
    We use the new SDK here. Key API differences:

    Old SDK:    import google.generativeai as genai
                genai.configure(api_key=...)
                model = genai.GenerativeModel(...)

    New SDK:    from google import genai
                client = genai.Client(api_key=...)
                response = client.models.generate_content(...)

    The new SDK uses a Client object (not global configure()) which is
    cleaner and more testable — no global state.

KEY THINGS TO LEARN:
    1. Exception Mapping (Anti-Corruption Layer):
       External SDK exceptions are caught at the adapter boundary and
       re-raised as our typed exceptions. Agents never see SDK errors.

    2. Embedding Task Types:
       RETRIEVAL_DOCUMENT → for indexing (when storing in pgvector)
       RETRIEVAL_QUERY    → for querying (when searching for matches)
       Using the wrong type degrades recall quality.

    3. asyncio.to_thread for sync functions:
       The new SDK's embed_content is synchronous. We run it in a thread
       pool to avoid blocking the asyncio event loop.

    4. Gemini message format:
       System prompt → client.models.generate_content(..., config=GenerateContentConfig(system_instruction=...))
       History       → list of Content objects with "user" / "model" roles
"""

import asyncio
from typing import Any

from google import genai
from google.genai import types as genai_types
from google.api_core import exceptions as google_exceptions

from core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from core.logging import get_logger
from core.types import Message, MessageRole, ModelConfig

log = get_logger("gemini_provider")

# Known context windows per model.
_CONTEXT_WINDOWS: dict[str, int] = {
    "gemini-1.5-flash": 1_000_000,
    "gemini-1.5-flash-8b": 1_000_000,
    "gemini-1.5-pro": 2_000_000,
    "gemini-2.0-flash": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
}


class GeminiProvider:
    """
    Adapter for Google's Gemini API (new google-genai SDK).

    Implements: LLMProvider Protocol (providers/base.py)

    Handles:
        - Text generation (complete)
        - Embedding generation for storage (embed) and search (embed_query)
        - Exception translation from google.api_core → our typed hierarchy
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        embedding_model: str = "models/text-embedding-004",
    ) -> None:
        # The new SDK uses a Client object instead of global genai.configure()
        # Benefit: no global state, easier to test, supports multiple clients
        self._client = genai.Client(api_key=api_key)
        self._model_name = model
        self._embedding_model = embedding_model

        log.info(
            "gemini_provider_initialized",
            model=model,
            embedding_model=embedding_model,
            sdk="google-genai",
        )

    # ── Protocol properties ──────────────────────────────────────────────────

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    def supports_vision(self) -> bool:
        return True

    def context_window(self) -> int:
        return _CONTEXT_WINDOWS.get(self._model_name, 128_000)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _build_contents(
        self, messages: list[Message]
    ) -> tuple[str | None, list[genai_types.Content]]:
        """
        Convert our Message objects to the new SDK's Content format.

        New SDK format:
            contents = [
                Content(role="user",  parts=[Part.from_text("Hello")]),
                Content(role="model", parts=[Part.from_text("Hi!")]),
            ]

        System prompt → passed separately via GenerateContentConfig.
        Note: Gemini still uses "model" for the assistant role.
        """
        system_instruction: str | None = None
        contents: list[genai_types.Content] = []

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_instruction = (
                    f"{system_instruction}\n\n{msg.content}"
                    if system_instruction
                    else msg.content
                )
            elif msg.role == MessageRole.USER:
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=msg.content)],
                    )
                )
            elif msg.role == MessageRole.ASSISTANT:
                # Gemini uses "model" not "assistant"
                contents.append(
                    genai_types.Content(
                        role="model",
                        parts=[genai_types.Part.from_text(text=msg.content)],
                    )
                )

        return system_instruction, contents

    def _map_exception(self, exc: Exception) -> ProviderError:
        """Map Google API exceptions to our typed exception hierarchy."""
        if isinstance(exc, google_exceptions.ResourceExhausted):
            return ProviderRateLimitError(
                f"Gemini rate limit exceeded: {exc}",
                details={"provider": "gemini", "model": self._model_name},
            )
        elif isinstance(
            exc,
            (google_exceptions.PermissionDenied, google_exceptions.Unauthenticated),
        ):
            return ProviderAuthError(
                f"Gemini authentication failed — check your API key: {exc}",
                details={"provider": "gemini"},
            )
        elif isinstance(
            exc,
            (google_exceptions.ServiceUnavailable, google_exceptions.DeadlineExceeded),
        ):
            return ProviderUnavailableError(
                f"Gemini service unavailable: {exc}",
                details={"provider": "gemini", "model": self._model_name},
            )
        else:
            return ProviderError(
                f"Unexpected Gemini error ({type(exc).__name__}): {exc}",
                details={
                    "provider": "gemini",
                    "model": self._model_name,
                    "error_type": type(exc).__name__,
                },
            )

    # ── LLMProvider Protocol implementation ─────────────────────────────────

    async def complete(self, messages: list[Message], config: ModelConfig) -> str:
        """
        Generate a text completion from conversation history using the new SDK.

        The new SDK uses client.aio.models.generate_content() for async calls.
        (.aio is the async namespace — no asyncio.to_thread needed here!)
        """
        try:
            system_instruction, contents = self._build_contents(messages)

            if not contents:
                raise ProviderError(
                    "Cannot complete: no non-system messages provided",
                    details={"provider": "gemini"},
                )

            generation_config = genai_types.GenerateContentConfig(
                temperature=config.temperature,
                max_output_tokens=config.max_tokens,
                system_instruction=system_instruction,
            )

            # New SDK async call: client.aio.models.generate_content()
            response = await self._client.aio.models.generate_content(
                model=config.model,
                contents=contents,
                config=generation_config,
            )

            if not response.text:
                raise ProviderResponseError(
                    "Gemini returned an empty response",
                    details={"model": config.model},
                )

            log.info(
                "gemini_complete",
                model=config.model,
                messages=len(messages),
                response_preview=response.text[:60],
            )
            return response.text

        except ProviderError:
            raise
        except Exception as exc:
            raise self._map_exception(exc) from exc

    async def embed(self, text: str) -> list[float]:
        """
        Generate an embedding for a document being STORED (RETRIEVAL_DOCUMENT).

        New SDK: client.models.embed_content() — still synchronous,
        so we use asyncio.to_thread() to avoid blocking the event loop.
        """
        try:
            result = await asyncio.to_thread(
                self._client.models.embed_content,
                model=self._embedding_model,
                contents=text,
                config=genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                ),
            )

            # New SDK returns EmbedContentResponse with .embeddings list
            embedding = result.embeddings[0].values

            log.debug(
                "gemini_embed",
                dimensions=len(embedding),
                task_type="RETRIEVAL_DOCUMENT",
                preview=text[:40],
            )
            return list(embedding)

        except Exception as exc:
            raise self._map_exception(exc) from exc

    async def embed_query(self, text: str) -> list[float]:
        """
        Generate an embedding for a SEARCH QUERY (RETRIEVAL_QUERY).

        RETRIEVAL_QUERY optimizes the vector for finding matches
        against stored RETRIEVAL_DOCUMENT vectors.
        """
        try:
            result = await asyncio.to_thread(
                self._client.models.embed_content,
                model=self._embedding_model,
                contents=text,
                config=genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                ),
            )
            return list(result.embeddings[0].values)

        except Exception as exc:
            raise self._map_exception(exc) from exc
