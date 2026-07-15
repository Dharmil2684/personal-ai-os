"""
tests/unit/test_providers.py — Unit tests for the provider layer.

CRITICAL CONCEPT: Mocking External APIs
════════════════════════════════════════

Unit tests must NEVER make real API calls because:
    1. Tests would fail if network is unavailable or API is down
    2. Tests would consume your free quota / cost money
    3. Tests would be slow (500ms+ per LLM call)
    4. Tests would be non-deterministic (API returns different text each time)

We use unittest.mock to replace the real API functions with fake versions:

    from unittest.mock import AsyncMock, patch

    with patch("providers.gemini.genai.GenerativeModel") as MockModel:
        # Inside this block, genai.GenerativeModel is OUR fake class
        # The real Gemini API is never contacted
        mock_instance = MockModel.return_value
        mock_instance.generate_content_async = AsyncMock(return_value=mock_response)

WHAT WE TEST:
    1. GeminiProvider — builds correctly, maps messages to Gemini format,
                        maps exceptions to our typed hierarchy
    2. OpenRouterProvider — enforces free-model policy, rejects paid models
    3. ProviderRegistry — failover logic, embedding routing, rerank degradation
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from core.types import Message, MessageRole, ModelConfig


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def user_message() -> Message:
    return Message(role=MessageRole.USER, content="What is RAG?")


@pytest.fixture
def system_message() -> Message:
    return Message(role=MessageRole.SYSTEM, content="You are a helpful AI assistant.")


@pytest.fixture
def basic_config() -> ModelConfig:
    return ModelConfig(model="gemini-1.5-flash", temperature=0.7, max_tokens=512)


@pytest.fixture
def gemini_provider():
    """
    Create a GeminiProvider with a fake API key.

    We patch genai.Client so the real SDK doesn't try to contact Gemini.
    """
    with patch("providers.gemini.genai.Client"):
        from providers.gemini import GeminiProvider
        provider = GeminiProvider(
            api_key="fake_key",
            model="gemini-2.0-flash",
            embedding_model="models/text-embedding-004",
        )
        return provider


# ── GeminiProvider Tests ──────────────────────────────────────────────────────

class TestGeminiProvider:
    """Tests for the Gemini adapter."""

    def test_provider_name(self, gemini_provider):
        assert gemini_provider.provider_name == "gemini"

    def test_model_name(self, gemini_provider):
        assert gemini_provider.model_name == "gemini-2.0-flash"

    def test_supports_vision(self, gemini_provider):
        assert gemini_provider.supports_vision() is True

    def test_context_window_known_model(self, gemini_provider):
        assert gemini_provider.context_window() == 1_048_576  # gemini-2.0-flash

    def test_context_window_unknown_model(self):
        """Unknown models should return a safe default, not crash."""
        with patch("providers.gemini.genai.Client"):
            from providers.gemini import GeminiProvider
            provider = GeminiProvider(api_key="fake", model="some-unknown-model")
            assert provider.context_window() == 128_000

    def test_build_gemini_history_separates_system(self, gemini_provider, user_message, system_message):
        """
        System messages must be extracted from contents and returned separately.
        Gemini takes system prompt via GenerateContentConfig, not in the message list.
        """
        messages = [system_message, user_message]
        system_instruction, contents = gemini_provider._build_contents(messages)

        assert system_instruction == "You are a helpful AI assistant."
        assert len(contents) == 1
        assert contents[0].role == "user"

    def test_build_gemini_history_assistant_becomes_model(self, gemini_provider):
        """
        Gemini uses 'model' for the assistant role, not 'assistant'.
        This is a critical format difference.
        """
        messages = [
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
            Message(role=MessageRole.USER, content="How are you?"),
        ]
        _, contents = gemini_provider._build_contents(messages)

        roles = [c.role for c in contents]
        assert "assistant" not in roles  # must NOT use "assistant"
        assert contents[1].role == "model"  # must use "model"

    async def test_complete_success(self, gemini_provider, user_message, basic_config):
        """
        Test that complete() returns the model's text response.
        We mock client.aio.models.generate_content to return a fake response.
        """
        mock_response = MagicMock()
        mock_response.text = "RAG stands for Retrieval-Augmented Generation..."

        gemini_provider._client = MagicMock()
        gemini_provider._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        # Override config to use the model we initialized with
        config = ModelConfig(model="gemini-2.0-flash", temperature=0.7, max_tokens=512)
        result = await gemini_provider.complete([user_message], config)

        assert result == "RAG stands for Retrieval-Augmented Generation..."
        gemini_provider._client.aio.models.generate_content.assert_called_once()

    async def test_complete_maps_rate_limit_error(self, gemini_provider, user_message, basic_config):
        """
        When Gemini returns ResourceExhausted (429), we should get
        ProviderRateLimitError, not a raw google exception.
        """
        from google.api_core.exceptions import ResourceExhausted

        gemini_provider._client = MagicMock()
        gemini_provider._client.aio.models.generate_content = AsyncMock(
            side_effect=ResourceExhausted("Rate limit exceeded")
        )
        config = ModelConfig(model="gemini-2.0-flash", temperature=0.7, max_tokens=512)

        with pytest.raises(ProviderRateLimitError):
            await gemini_provider.complete([user_message], config)

    async def test_complete_maps_auth_error(self, gemini_provider, user_message, basic_config):
        """PermissionDenied from Google should become ProviderAuthError."""
        from google.api_core.exceptions import PermissionDenied

        gemini_provider._client = MagicMock()
        gemini_provider._client.aio.models.generate_content = AsyncMock(
            side_effect=PermissionDenied("Invalid API key")
        )
        config = ModelConfig(model="gemini-2.0-flash", temperature=0.7, max_tokens=512)

        with pytest.raises(ProviderAuthError):
            await gemini_provider.complete([user_message], config)

    async def test_embed_returns_vector(self, gemini_provider):
        """embed() should return a list of floats with 768 dimensions."""
        # Mock the new SDK's EmbedContentResponse format
        mock_embedding = MagicMock()
        mock_embedding.values = [0.1] * 768
        mock_response = MagicMock()
        mock_response.embeddings = [mock_embedding]

        with patch("providers.gemini.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = mock_response
            result = await gemini_provider.embed("test text")

        assert len(result) == 768
        assert all(isinstance(v, float) for v in result)

    async def test_embed_uses_retrieval_document_task(self, gemini_provider):
        """embed() must use RETRIEVAL_DOCUMENT task type (not RETRIEVAL_QUERY)."""
        mock_embedding = MagicMock()
        mock_embedding.values = [0.1] * 768
        mock_response = MagicMock()
        mock_response.embeddings = [mock_embedding]

        with patch("providers.gemini.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = mock_response
            await gemini_provider.embed("some document text")

        # Check the task_type argument passed to to_thread
        call_kwargs = mock_thread.call_args
        assert "RETRIEVAL_DOCUMENT" in str(call_kwargs)

    async def test_embed_query_uses_retrieval_query_task(self, gemini_provider):
        """embed_query() must use RETRIEVAL_QUERY task type."""
        mock_embedding = MagicMock()
        mock_embedding.values = [0.2] * 768
        mock_response = MagicMock()
        mock_response.embeddings = [mock_embedding]

        with patch("providers.gemini.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_thread.return_value = mock_response
            await gemini_provider.embed_query("what is rag?")

        call_kwargs = mock_thread.call_args
        assert "RETRIEVAL_QUERY" in str(call_kwargs)


# ── OpenRouterProvider Tests ──────────────────────────────────────────────────

class TestOpenRouterProvider:
    """Tests for the OpenRouter adapter — especially free-model enforcement."""

    def test_accepts_free_model(self):
        """Approved free models should initialize without error."""
        from providers.openrouter import OpenRouterProvider
        provider = OpenRouterProvider(
            api_key="fake_key",
            model="meta-llama/llama-3.1-8b-instruct:free",
        )
        assert provider.model_name == "meta-llama/llama-3.1-8b-instruct:free"

    def test_rejects_paid_model(self):
        """
        Attempting to use a paid model (no :free suffix, not in approved list)
        must raise ProviderError BEFORE any API call is made.
        """
        from providers.openrouter import OpenRouterProvider
        with pytest.raises(ProviderError) as exc_info:
            OpenRouterProvider(api_key="fake_key", model="openai/gpt-4o")

        assert "not in the approved free models list" in str(exc_info.value)

    async def test_embed_raises_not_implemented(self):
        """OpenRouter embed() must raise NotImplementedError — we don't embed via OpenRouter."""
        from providers.openrouter import OpenRouterProvider
        provider = OpenRouterProvider(
            api_key="fake_key",
            model="meta-llama/llama-3.1-8b-instruct:free",
        )
        with pytest.raises(NotImplementedError):
            await provider.embed("test")


# ── ProviderRegistry Tests ────────────────────────────────────────────────────

class TestProviderRegistry:
    """Tests for the registry's failover, embedding routing, and rerank degradation."""

    @pytest.fixture
    def mock_gemini(self):
        """A mock GeminiProvider that succeeds by default."""
        provider = MagicMock()
        provider.provider_name = "gemini"
        provider.complete = AsyncMock(return_value="Gemini response")
        provider.embed = AsyncMock(return_value=[0.1] * 768)
        provider.embed_query = AsyncMock(return_value=[0.2] * 768)
        return provider

    @pytest.fixture
    def mock_groq(self):
        """A mock GroqProvider that succeeds by default."""
        provider = MagicMock()
        provider.provider_name = "groq"
        provider.complete = AsyncMock(return_value="Groq response")
        return provider

    async def test_complete_uses_primary_provider(self, mock_gemini, basic_config, user_message):
        """When primary provider succeeds, response should come from it."""
        from providers.registry import ProviderRegistry

        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {"gemini": mock_gemini}
        registry._priority = ["gemini"]

        result = await registry.complete([user_message], basic_config)
        assert result == "Gemini response"
        mock_gemini.complete.assert_called_once()

    async def test_complete_fails_over_to_groq(self, mock_gemini, mock_groq, basic_config, user_message):
        """
        When Gemini fails with ProviderRateLimitError, the registry should
        automatically retry with Groq and return Groq's response.
        This is the core failover test.
        """
        # Make Gemini fail
        mock_gemini.complete = AsyncMock(
            side_effect=ProviderRateLimitError("Rate limit hit")
        )

        from providers.registry import ProviderRegistry
        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {"gemini": mock_gemini, "groq": mock_groq}
        registry._priority = ["gemini", "groq"]

        result = await registry.complete([user_message], basic_config)

        assert result == "Groq response"  # Failover worked
        mock_gemini.complete.assert_called_once()  # Gemini was tried
        mock_groq.complete.assert_called_once()    # Groq stepped in

    async def test_complete_raises_when_all_fail(self, mock_gemini, mock_groq, basic_config, user_message):
        """If ALL providers fail, ProviderUnavailableError should be raised."""
        mock_gemini.complete = AsyncMock(side_effect=ProviderUnavailableError("Gemini down"))
        mock_groq.complete = AsyncMock(side_effect=ProviderUnavailableError("Groq down"))

        from providers.registry import ProviderRegistry
        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {"gemini": mock_gemini, "groq": mock_groq}
        registry._priority = ["gemini", "groq"]

        with pytest.raises(ProviderUnavailableError):
            await registry.complete([user_message], basic_config)

    async def test_embed_always_uses_gemini(self, mock_gemini, mock_groq):
        """
        Even if Groq is configured, embeddings must ALWAYS come from Gemini.
        Mixing embedding models would break vector similarity search.
        """
        from providers.registry import ProviderRegistry
        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {"gemini": mock_gemini, "groq": mock_groq}
        registry._priority = ["gemini", "groq"]

        await registry.embed("some document")

        mock_gemini.embed.assert_called_once_with("some document")
        # Groq's embed must NEVER be called
        assert not hasattr(mock_groq, "embed") or not mock_groq.embed.called

    async def test_rerank_fallback_on_reranker_failure(self):
        """
        When reranker raises ProviderError, rerank() should NOT crash.
        It should return descending fallback scores preserving document order.
        """
        mock_reranker = MagicMock()
        mock_reranker.reranker_name = "llama-nemotron"
        mock_reranker.rerank = AsyncMock(side_effect=ProviderError("Reranker down"))

        from providers.registry import ProviderRegistry
        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {}
        registry._priority = []

        documents = ["doc1", "doc2", "doc3"]
        scores = await registry.rerank("query", documents, reranker=mock_reranker)

        # Should return 3 scores (one per document)
        assert len(scores) == 3
        # Scores must be in descending order (best first = document order preserved)
        assert scores[0] > scores[1] > scores[2]
        # All scores must be between 0 and 1
        assert all(0.0 <= s <= 1.0 for s in scores)

    async def test_rerank_fallback_without_reranker(self):
        """When no reranker is provided, fallback scores are returned immediately."""
        from providers.registry import ProviderRegistry
        registry = ProviderRegistry.__new__(ProviderRegistry)
        registry._providers = {}
        registry._priority = []

        documents = ["a", "b", "c", "d", "e"]
        scores = await registry.rerank("query", documents, reranker=None)

        assert len(scores) == 5
        # All valid scores
        assert all(0.0 <= s <= 1.0 for s in scores)
