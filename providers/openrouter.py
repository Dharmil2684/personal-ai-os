"""
providers/openrouter.py — OpenRouter LLM Provider Adapter.

WHAT IS OPENROUTER:
    OpenRouter is an API aggregator — a single endpoint that routes requests
    to hundreds of different models (GPT-4, Claude, Llama, Gemma, Mistral, etc.)
    using the same OpenAI-compatible format.

    It's useful for:
    - Accessing models not available in other free tiers
    - Comparing outputs from different models in the same system
    - Falling back to multiple providers through one API key

FREE MODELS ON OPENROUTER:
    OpenRouter marks free models with a ":free" suffix.
    Examples:
        meta-llama/llama-3.1-8b-instruct:free
        google/gemma-2-9b-it:free
        mistralai/mistral-7b-instruct:free
        qwen/qwen-2-7b-instruct:free

    IMPORTANT: Without the ":free" suffix, models cost real money.
    We enforce this in the code to prevent accidental charges.

RERANKING (Future — Day 4):
    We'll add a separate OpenRouterRerankProvider using:
        nvidia/llama-nemotron-rerank-vl-1b-v2:free
    That uses a different /rerank endpoint, not /chat/completions.
    Keeping it separate follows the Interface Segregation Principle.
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
from core.types import Message, ModelConfig

log = get_logger("openrouter_provider")

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Default free model — change via config if desired
_DEFAULT_FREE_MODEL = "meta-llama/llama-3.1-8b-instruct:free"

# Approved free models. Only these can be used to prevent charges.
# Add new free models to this set as OpenRouter adds them.
APPROVED_FREE_MODELS: frozenset[str] = frozenset(
    [
        "meta-llama/llama-3.1-8b-instruct:free",
        "meta-llama/llama-3.2-3b-instruct:free",
        "google/gemma-2-9b-it:free",
        "google/gemma-3-4b-it:free",
        "mistralai/mistral-7b-instruct:free",
        "qwen/qwen-2-7b-instruct:free",
        "qwen/qwen3-8b:free",
        "microsoft/phi-3-mini-128k-instruct:free",
        "deepseek/deepseek-r1-0528-qwen3-8b:free",
        "nvidia/llama-3.3-nemotron-super-49b-v1:free",
        # Reranker (used by OpenRouterRerankProvider, not this class)
        "nvidia/llama-nemotron-rerank-vl-1b-v2:free",
    ]
)


def _enforce_free_model(model: str) -> str:
    """
    Safety guard: prevent accidental usage of paid models.

    If the model doesn't end in ':free', we either add it or raise an error.
    This is a deliberate design choice — better to fail loudly than
    silently rack up charges on a paid model.
    """
    if model in APPROVED_FREE_MODELS:
        return model

    # Try adding :free suffix and check again
    free_variant = f"{model}:free"
    if free_variant in APPROVED_FREE_MODELS:
        log.warning(
            "openrouter_model_upgraded_to_free",
            original=model,
            using=free_variant,
        )
        return free_variant

    raise ProviderError(
        f"Model '{model}' is not in the approved free models list. "
        f"Add ':free' suffix or update APPROVED_FREE_MODELS in providers/openrouter.py",
        details={"model": model, "approved": list(APPROVED_FREE_MODELS)},
    )


class OpenRouterProvider:
    """
    Adapter for OpenRouter's multi-model routing API.

    Implements: LLMProvider Protocol (providers/base.py)

    Safety: Only approved free models can be used. Attempting to use a paid
    model raises ProviderError before any API call is made.
    """

    def __init__(
        self,
        api_key: str,
        model: str = _DEFAULT_FREE_MODEL,
        site_url: str = "https://github.com/Dharmil2684/personal-ai-os",
        site_name: str = "Personal AI OS",
    ) -> None:
        # Validate the model is free before anything else
        self._model_name = _enforce_free_model(model)
        self._api_key = api_key

        # OpenRouter recommends including your site URL and name in headers
        # for better rate limits and priority during high-load periods
        self._client = httpx.AsyncClient(
            base_url=_OPENROUTER_BASE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": site_url,
                "X-Title": site_name,
            },
            timeout=45.0,  # OpenRouter can be slower than direct providers
        )
        log.info("openrouter_provider_initialized", model=self._model_name)

    @property
    def provider_name(self) -> str:
        return "openrouter"

    @property
    def model_name(self) -> str:
        return self._model_name

    def supports_vision(self) -> bool:
        # Varies by model — free tier models generally don't support vision
        # We conservatively return False
        return False

    def context_window(self) -> int:
        # Free models vary widely — 8k to 128k
        # Return a conservative default; this can be model-specific later
        return 8_192

    def _build_openai_messages(self, messages: list[Message]) -> list[dict[str, str]]:
        """OpenRouter uses the same OpenAI-compatible format as Groq."""
        return [
            {"role": msg.role.value, "content": msg.content}
            for msg in messages
        ]

    def _map_status_error(self, status_code: int, body: dict[str, Any]) -> ProviderError:
        """Map HTTP status codes to our typed exception hierarchy."""
        error_msg = body.get("error", {}).get("message", "Unknown error")

        if status_code == 429:
            return ProviderRateLimitError(
                f"OpenRouter rate limit: {error_msg}",
                details={"provider": "openrouter", "model": self._model_name},
            )
        elif status_code in (401, 403):
            return ProviderAuthError(
                f"OpenRouter auth failed: {error_msg}",
                details={"provider": "openrouter"},
            )
        elif status_code >= 500:
            return ProviderUnavailableError(
                f"OpenRouter service error ({status_code}): {error_msg}",
                details={"provider": "openrouter"},
            )
        else:
            return ProviderError(
                f"OpenRouter error ({status_code}): {error_msg}",
                details={"provider": "openrouter", "status_code": status_code},
            )

    async def complete(self, messages: list[Message], config: ModelConfig) -> str:
        """
        Generate a text completion via OpenRouter.

        The config.model is validated for free-tier compliance before the call.
        """
        try:
            # Validate the requested model is free too (not just the default)
            safe_model = _enforce_free_model(config.model)

            payload: dict[str, Any] = {
                "model": safe_model,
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
                    f"OpenRouter returned unexpected structure: {exc}",
                    details={"provider": "openrouter", "response": str(data)[:200]},
                ) from exc

            if not content:
                raise ProviderResponseError(
                    "OpenRouter returned empty content",
                    details={"provider": "openrouter", "model": safe_model},
                )

            log.info(
                "openrouter_complete",
                model=safe_model,
                messages=len(messages),
            )
            return content

        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "OpenRouter request timed out",
                details={"provider": "openrouter"},
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"OpenRouter network error: {exc}",
                details={"provider": "openrouter"},
            ) from exc

    async def embed(self, text: str) -> list[float]:
        """
        OpenRouter does not provide a standard embedding endpoint.
        Embeddings are always routed to GeminiProvider.
        """
        raise NotImplementedError(
            "OpenRouter does not support embeddings. "
            "Embeddings are always handled by GeminiProvider."
        )

    async def close(self) -> None:
        """Close the httpx client. Call on application shutdown."""
        await self._client.aclose()
