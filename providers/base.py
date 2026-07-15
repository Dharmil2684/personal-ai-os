"""
providers/base.py — LLM Provider Protocols (the system's provider contract).

CONCEPT: Python Protocol vs Abstract Base Class (ABC)
══════════════════════════════════════════════════════

    # ABC = Nominal Typing. Adapter MUST inherit from the base.
    class BaseProvider(ABC):
        @abstractmethod
        async def complete(self): ...

    class GeminiProvider(BaseProvider):  # explicit inheritance required
        async def complete(self): ...

    # Protocol = Structural Typing. Adapter just needs the right "shape".
    class LLMProvider(Protocol):
        async def complete(self): ...

    class GeminiProvider:  # NO inheritance needed
        async def complete(self): ...  # automatically satisfies Protocol ✓

WHY WE USE PROTOCOL:
    1. Loose coupling — adapters don't need to know about this file at all
    2. Easy to test — any object with the right methods is accepted
    3. Matches real-world patterns (most API clients aren't designed for inheritance)
    4. `runtime_checkable` lets us use isinstance() in tests: isinstance(provider, LLMProvider)

TWO PROTOCOLS:
    LLMProvider  — text generation + embeddings  (Gemini, Groq, OpenRouter)
    RerankProvider — relevance scoring           (Llama Nemotron Rerank)

    These are SEPARATE because not every LLM does reranking.
    Mixing them into one interface violates the Interface Segregation Principle:
    "A class should not be forced to implement methods it doesn't use."
"""

from typing import Protocol, runtime_checkable

from core.types import Message, ModelConfig


@runtime_checkable
class LLMProvider(Protocol):
    """
    Contract every LLM provider adapter must satisfy.

    Any class that implements all these methods automatically satisfies
    this Protocol — no inheritance needed.

    Usage:
        provider: LLMProvider = GeminiProvider(...)
        response = await provider.complete(messages, config)
        vector = await provider.embed("hello world")
    """

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier. e.g. 'gemini', 'groq', 'openrouter'."""
        ...

    @property
    def model_name(self) -> str:
        """The specific model being used. e.g. 'gemini-1.5-flash', 'llama-3.1-8b-instant'."""
        ...

    async def complete(self, messages: list[Message], config: ModelConfig) -> str:
        """
        Generate a text completion from conversation history.

        Args:
            messages: Ordered conversation history.
                      System message (if any) should be first.
                      Last message should always be from the user.
            config:   Model parameters (temperature, max_tokens, model name, etc.)

        Returns:
            The assistant's response as a plain string.
            Never returns None or empty string — raises instead.

        Raises:
            ProviderRateLimitError:   HTTP 429, too many requests.
            ProviderAuthError:        HTTP 401/403, bad API key.
            ProviderUnavailableError: HTTP 5xx, service down.
            ProviderResponseError:    Got a response but couldn't parse/use it.
            ProviderError:            Catch-all for other provider errors.
        """
        ...

    async def embed(self, text: str) -> list[float]:
        """
        Convert text to an embedding vector.

        IMPORTANT: The returned vector length MUST match the database column.
        We use Gemini text-embedding-004 → 768 dimensions.
        If you switch providers here, you must also migrate the pgvector column.

        Args:
            text: Plain text to embed. Can be a sentence, paragraph, or document.

        Returns:
            List of floats. Length = model's embedding dimension (768 for Gemini).

        Raises:
            ProviderError: If embedding generation fails.
        """
        ...

    def supports_vision(self) -> bool:
        """
        Whether this provider accepts image inputs.

        True for Gemini and GPT-4o. False for Groq (text-only).
        The orchestrator uses this to decide which provider handles image-rich commands.
        """
        ...

    def context_window(self) -> int:
        """
        Maximum context window in tokens for the configured model.

        Used by the working memory layer to decide when to truncate
        conversation history before sending to the provider.

        Examples:
            gemini-1.5-flash → 1,000,000 tokens
            llama-3.1-8b-instant (Groq) → 128,000 tokens
        """
        ...


@runtime_checkable
class RerankProvider(Protocol):
    """
    Contract for reranking providers (cross-encoder models).

    WHAT IS A RERANKER:
        Unlike LLMs that generate text, rerankers are CLASSIFIERS.
        They take a (query, document) pair and output a relevance score (0.0–1.0).

        They are used as the Stage 2 of a two-stage RAG pipeline:
            Stage 1: Fast vector search via pgvector (returns top 20 results)
            Stage 2: Reranker scores all 20 results and reorders them (returns top 5)

        This dramatically improves RAG precision because:
        - Vector embeddings capture semantic meaning but lose fine-grained relevance
        - Rerankers process (query + document) TOGETHER, capturing interaction signals

    CURRENTLY:
        nvidia/llama-nemotron-rerank-vl-1b-v2:free on OpenRouter
        This is a Vision-Language reranker that handles both text and images.

    USAGE:
        This Protocol is separate from LLMProvider (Interface Segregation Principle).
        Not every provider can rerank. Only the Memory Agent (Robin) uses this.
    """

    @property
    def reranker_name(self) -> str:
        """Human-readable reranker identifier."""
        ...

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """
        Score the relevance of each document for the given query.

        Args:
            query:     The search query (e.g. "how does RAG work?")
            documents: List of document texts to score. Preserves order.

        Returns:
            List of relevance scores (0.0–1.0) in the SAME ORDER as documents.
            Higher = more relevant to the query.
            The caller is responsible for sorting by these scores.

        Raises:
            ProviderError: If reranking fails.
        """
        ...
