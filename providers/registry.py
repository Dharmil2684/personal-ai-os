"""
providers/registry.py — Provider Registry with Automatic Failover.

WHAT THIS FILE IS:
    The registry is the single access point for all LLM calls in the system.
    No agent, orchestrator, or memory module imports a provider adapter directly.
    They all go through: from providers.registry import registry

    This enforces our provider-agnostic architecture at the import level.

KEY PATTERNS IMPLEMENTED HERE:

    1. FAILOVER CHAIN:
       Try Gemini → if it fails → try Groq → if it fails → try OpenRouter
       Only providers with configured API keys are in the chain.
       On success from a fallback, we log it so we know Gemini had a problem.

    2. EMBEDDING ALWAYS FROM GEMINI:
       Embeddings must come from ONE provider consistently.
       Mixing embedding models breaks similarity search because vectors from
       different models live in different semantic spaces.
       Even if we're failing over for chat, embeddings stay on Gemini.

    3. RERANKER WITH GRACEFUL DEGRADATION:
       If the Llama Nemotron reranker is unavailable:
       → Return descending scores [1.0, 0.95, 0.9...] preserving pgvector order.
       pgvector already returns results sorted by cosine similarity, so the
       original order is a valid (though less precise) ranking.

    4. SINGLETON:
       registry = ProviderRegistry() at the bottom of this file.
       Instantiated once. Imported everywhere.
       The __init__ logs which providers were successfully configured.
"""

from core.config import settings
from core.exceptions import ProviderError, ProviderUnavailableError
from core.logging import get_logger
from core.types import Message, ModelConfig
from providers.base import LLMProvider, RerankProvider
from providers.gemini import GeminiProvider

log = get_logger("provider_registry")


def _build_providers() -> dict[str, LLMProvider]:
    """
    Instantiate adapters for all configured providers.

    Only builds adapters for providers that have API keys set.
    This means Groq and OpenRouter are optional — the system works
    without them, just with a shorter failover chain.
    """
    providers: dict[str, LLMProvider] = {}

    # Gemini is always built — it's required (API key is required in Settings)
    providers["gemini"] = GeminiProvider(
        api_key=settings.gemini_api_key,
        model=settings.default_model,
        embedding_model=settings.embedding_model,
    )

    # Groq — optional (only if GROQ_API_KEY is set)
    if settings.groq_api_key:
        from providers.groq import GroqProvider
        providers["groq"] = GroqProvider(api_key=settings.groq_api_key)
        log.info("groq_provider_registered")

    # OpenRouter — optional (only if OPENROUTER_API_KEY is set)
    if settings.openrouter_api_key:
        from providers.openrouter import OpenRouterProvider
        providers["openrouter"] = OpenRouterProvider(
            api_key=settings.openrouter_api_key
        )
        log.info("openrouter_provider_registered")

    return providers


class ProviderRegistry:
    """
    Central registry for all LLM operations.

    Agents call this. Agents never import individual provider adapters.
    This is the facade that hides all provider complexity.

    Methods:
        complete()    — Text generation with automatic failover
        embed()       — Document embedding (always Gemini)
        embed_query() — Query embedding (always Gemini, different task type)
        rerank()      — Relevance scoring with graceful degradation fallback
        get()         — Get a specific provider by name (for advanced use)
    """

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = _build_providers()

        # Priority order for failover: Gemini first (highest quality),
        # then Groq (fastest), then OpenRouter (most variety)
        self._priority: list[str] = [
            p for p in ["gemini", "groq", "openrouter"]
            if p in self._providers
        ]

        log.info(
            "provider_registry_ready",
            providers=list(self._providers.keys()),
            failover_chain=self._priority,
        )

    def get(self, name: str) -> LLMProvider:
        """
        Get a specific provider by name.

        Use this when you need a specific provider (e.g., for testing,
        or when an agent explicitly needs Gemini's vision capabilities).
        """
        if name not in self._providers:
            from core.exceptions import AgentNotFoundError
            raise AgentNotFoundError(
                f"Provider '{name}' is not configured",
                details={
                    "requested": name,
                    "available": list(self._providers.keys()),
                },
            )
        return self._providers[name]

    @property
    def primary(self) -> LLMProvider:
        """The highest-priority configured provider (always Gemini)."""
        return self._providers[self._priority[0]]

    async def complete(
        self,
        messages: list[Message],
        config: ModelConfig,
        preferred_provider: str | None = None,
    ) -> str:
        """
        Generate a text completion with automatic failover.

        FAILOVER LOGIC:
            1. If preferred_provider is set and configured → try it first
            2. Try each provider in priority order (gemini → groq → openrouter)
            3. If all fail → raise ProviderUnavailableError

        WHY preferred_provider:
            Different agents have different needs.
            The Coding Agent (Edward) might prefer Groq (fastest) for quick snippets.
            The Planner Agent (Shikamaru) might prefer Gemini Pro (most capable) for daily plans.
            The orchestrator can pass the right preferred_provider per agent type.

        Args:
            messages:           Conversation history.
            config:             Model config (temperature, max_tokens, model name).
            preferred_provider: Optional provider name to try first.

        Returns:
            The assistant's text response.

        Raises:
            ProviderUnavailableError: If all providers in the chain failed.
        """
        # Build the ordered chain to try
        chain: list[str] = []
        if preferred_provider and preferred_provider in self._providers:
            chain.append(preferred_provider)
        for name in self._priority:
            if name not in chain:
                chain.append(name)

        last_error: Exception | None = None

        for provider_name in chain:
            provider = self._providers[provider_name]
            try:
                log.debug(
                    "attempting_provider",
                    provider=provider_name,
                    model=config.model,
                )
                result = await provider.complete(messages, config)

                # If we didn't use the first choice, log the failover event
                if provider_name != chain[0]:
                    log.info(
                        "provider_failover_succeeded",
                        failed_primary=chain[0],
                        succeeded_fallback=provider_name,
                    )

                return result

            except ProviderError as exc:
                next_idx = chain.index(provider_name) + 1
                next_provider = chain[next_idx] if next_idx < len(chain) else "none"
                log.warning(
                    "provider_failed_trying_next",
                    failed=provider_name,
                    error=str(exc),
                    next=next_provider,
                )
                last_error = exc
                continue  # Try the next provider in the chain

        raise ProviderUnavailableError(
            "All LLM providers failed. Check API keys and network connectivity.",
            details={
                "chain_tried": chain,
                "last_error": str(last_error),
            },
        )

    async def embed(self, text: str) -> list[float]:
        """
        Generate an embedding for text being STORED in the database.

        Always uses Gemini (text-embedding-004, 768 dimensions).

        WHY NOT FAILOVER FOR EMBEDDINGS:
            Our pgvector column is 768-dimensional, matching Gemini.
            If we fallback to a different embedding model during a search,
            the query vector would be in a completely different semantic space
            than the stored document vectors. Similarity scores would be meaningless.
            Embeddings MUST come from the same model as the stored vectors.
        """
        gemini: GeminiProvider = self._providers["gemini"]  # type: ignore[assignment]
        return await gemini.embed(text)

    async def embed_query(self, text: str) -> list[float]:
        """
        Generate an embedding for a SEARCH QUERY.

        Uses RETRIEVAL_QUERY task type which gives better recall
        than RETRIEVAL_DOCUMENT when used for searching.
        """
        gemini: GeminiProvider = self._providers["gemini"]  # type: ignore[assignment]
        return await gemini.embed_query(text)

    async def rerank(
        self,
        query: str,
        documents: list[str],
        reranker: "RerankProvider | None" = None,
    ) -> list[float]:
        """
        Score document relevance against a query with graceful degradation.

        FALLBACK STRATEGY:
            Primary:  Use the Llama Nemotron reranker (Stage 2, high precision)
            Fallback: Return descending scores preserving pgvector's cosine order
                      [1.0, 0.95, 0.90, ...] — still valid because pgvector
                      already sorted results by semantic similarity.

        This ensures the memory system ALWAYS returns results,
        even when OpenRouter is unavailable.

        Args:
            query:     The user's search query.
            documents: Candidate texts from pgvector Stage 1 search.
            reranker:  Optional RerankProvider. If None, uses fallback directly.

        Returns:
            Relevance scores in the same order as documents (not sorted).
            Caller sorts documents by these scores.
        """
        if reranker is not None:
            try:
                scores = await reranker.rerank(query, documents)
                log.debug(
                    "rerank_succeeded",
                    reranker=reranker.reranker_name,
                    documents=len(documents),
                )
                return scores
            except ProviderError as exc:
                log.warning(
                    "reranker_failed_using_fallback",
                    error=str(exc),
                    fallback="cosine_order_proxy",
                )

        # Fallback: generate descending scores that preserve pgvector order
        # pgvector returns results sorted by cosine similarity (best first)
        # score = 1.0 - (index * step) gives a valid proxy ranking
        n = len(documents)
        step = 0.05 if n > 1 else 0.0
        proxy_scores = [max(0.0, 1.0 - (i * step)) for i in range(n)]

        log.debug("rerank_using_fallback_scores", documents=n, scores=proxy_scores)
        return proxy_scores


# ── Singleton ────────────────────────────────────────────────────────────────
# Built once at application startup when this module is first imported.
# Every agent, orchestrator, and memory module imports this object.
registry = ProviderRegistry()
