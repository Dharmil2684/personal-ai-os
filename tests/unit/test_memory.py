"""
tests/unit/test_memory.py — Unit tests for the memory layer.

TESTING STRATEGY:
    The memory layer has three testable components:
    1. memory/models.py — pure Pydantic, no DB → test directly
    2. memory/store.py  — uses asyncpg pool → mock the pool + conn
    3. memory/retriever.py — uses asyncpg + registry.embed_query → mock both

MOCKING ASYNCPG:
    asyncpg uses a connection pool and context managers:
        async with pool.acquire() as conn:
            result = await conn.fetchrow(...)

    To mock this:
    1. Mock pool.acquire() as an async context manager
    2. Mock conn.fetchrow() / conn.fetch() as coroutines

    The pattern:
        mock_conn = AsyncMock()
        mock_conn.fetchrow.return_value = {"id": ..., "content": "...", ...}

        mock_pool = MagicMock()
        mock_pool.acquire.return_value = AsyncContextManagerMock(mock_conn)

ASYNCPG.RECORD vs DICT:
    Real asyncpg returns Record objects (dict-like, not actual dicts).
    In tests, we can return plain dicts — they support dict["key"] syntax
    which is all our code uses.

WHY WE DON'T TEST THE CODEC:
    The vector codec (connect_db + _register_vector_codec) requires a real
    PostgreSQL connection. We test the business logic around it instead.
"""

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.types import MemoryCategory
from memory.models import MemoryEntry, MemorySearchResult
from memory.store import MemoryStore
from memory.retriever import MemoryRetriever


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_db_row(
    content: str = "test memory",
    category: str = "note",
    metadata: dict | None = None,
    memory_id: uuid.UUID | None = None,
) -> dict:
    """Create a fake asyncpg Record (we use plain dict in tests)."""
    return {
        "id": memory_id or uuid.uuid4(),
        "content": content,
        "category": category,
        "metadata": metadata or {},
        "created_at": datetime(2025, 7, 17, tzinfo=timezone.utc),
        "score": 0.15,  # present in search results, ignored in store results
    }


def make_mock_pool(conn: AsyncMock) -> MagicMock:
    """
    Create a mock asyncpg Pool whose acquire() is an async context manager.

    Usage:
        conn = AsyncMock()
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)
    """
    pool = MagicMock()

    # acquire() must be an async context manager:
    # `async with pool.acquire() as conn:` needs __aenter__ and __aexit__
    @asynccontextmanager
    async def mock_acquire():
        yield conn

    pool.acquire = mock_acquire
    return pool


# ── MemoryEntry Model Tests ───────────────────────────────────────────────────

class TestMemoryEntry:
    """Tests for the MemoryEntry Pydantic model."""

    def test_model_creation(self):
        entry = MemoryEntry(
            id=uuid.uuid4(),
            content="Test content",
            category=MemoryCategory.NOTE,
            created_at=datetime(2025, 7, 17, tzinfo=timezone.utc),
        )
        assert entry.content == "Test content"
        assert entry.category == MemoryCategory.NOTE
        assert entry.embedding is None  # default

    def test_to_prompt_fragment_format(self):
        entry = MemoryEntry(
            id=uuid.uuid4(),
            content="asyncpg uses $1 not %s",
            category=MemoryCategory.CODE,
            created_at=datetime(2025, 7, 10, tzinfo=timezone.utc),
        )
        fragment = entry.to_prompt_fragment()
        assert "[MEMORY" in fragment
        assert "code" in fragment
        assert "2025-07-10" in fragment
        assert "asyncpg uses $1 not %s" in fragment

    def test_to_prompt_fragment_includes_category(self):
        for cat in MemoryCategory:
            entry = MemoryEntry(
                id=uuid.uuid4(),
                content="test",
                category=cat,
                created_at=datetime(2025, 7, 1, tzinfo=timezone.utc),
            )
            fragment = entry.to_prompt_fragment()
            assert cat.value in fragment


class TestMemorySearchResult:
    """Tests for the MemorySearchResult model."""

    def test_similarity_is_inverse_of_score(self):
        entry = MemoryEntry(
            id=uuid.uuid4(),
            content="test",
            category=MemoryCategory.NOTE,
            created_at=datetime.now(timezone.utc),
        )
        result = MemorySearchResult(memory=entry, score=0.2)
        # similarity = 1 - score
        assert abs(result.similarity - 0.8) < 0.001

    def test_perfect_match_score_zero(self):
        entry = MemoryEntry(
            id=uuid.uuid4(),
            content="test",
            category=MemoryCategory.NOTE,
            created_at=datetime.now(timezone.utc),
        )
        result = MemorySearchResult(memory=entry, score=0.0)
        assert result.similarity == 1.0


# ── MemoryStore Tests ─────────────────────────────────────────────────────────

class TestMemoryStore:
    """Tests for MemoryStore CRUD operations with mocked asyncpg."""

    @pytest.mark.asyncio
    async def test_save_returns_memory_entry(self):
        """save() should embed content and insert a row, returning a MemoryEntry."""
        row = make_db_row(content="pgvector is cool", category="research")

        conn = AsyncMock()
        conn.fetchrow.return_value = row

        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        fake_embedding = [0.1] * 768

        with patch("memory.store.registry.embed", AsyncMock(return_value=fake_embedding)):
            entry = await store.save(
                content="pgvector is cool",
                category=MemoryCategory.RESEARCH,
            )

        assert isinstance(entry, MemoryEntry)
        assert entry.content == "pgvector is cool"
        assert entry.category == MemoryCategory.RESEARCH

        # Verify the INSERT was called
        conn.fetchrow.assert_called_once()
        call_args = conn.fetchrow.call_args
        # The SQL should contain INSERT INTO memory_entries
        assert "INSERT INTO" in call_args[0][0]

    @pytest.mark.asyncio
    async def test_save_calls_embed_with_content(self):
        """save() must call registry.embed() to get the vector."""
        row = make_db_row()
        conn = AsyncMock()
        conn.fetchrow.return_value = row
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        mock_embed = AsyncMock(return_value=[0.1] * 768)
        with patch("memory.store.registry.embed", mock_embed):
            await store.save("remember this", MemoryCategory.NOTE)

        mock_embed.assert_called_once_with("remember this")

    @pytest.mark.asyncio
    async def test_save_empty_content_raises(self):
        """Empty content should raise before hitting the DB."""
        pool = make_mock_pool(AsyncMock())
        store = MemoryStore(pool=pool)

        with pytest.raises(ValueError, match="empty"):
            await store.save(content="   ", category=MemoryCategory.NOTE)

    @pytest.mark.asyncio
    async def test_delete_found_row_returns_true(self):
        """delete() returns True when the row exists and is deleted."""
        conn = AsyncMock()
        conn.execute.return_value = "DELETE 1"  # asyncpg returns "DELETE N"
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        result = await store.delete(uuid.uuid4())
        assert result is True

    @pytest.mark.asyncio
    async def test_delete_missing_row_returns_false(self):
        """delete() returns False when the row doesn't exist."""
        conn = AsyncMock()
        conn.execute.return_value = "DELETE 0"
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        result = await store.delete(uuid.uuid4())
        assert result is False

    @pytest.mark.asyncio
    async def test_list_recent_returns_entries(self):
        """list_recent() should return a list of MemoryEntry objects."""
        rows = [
            make_db_row("memory 1", "note"),
            make_db_row("memory 2", "code"),
            make_db_row("memory 3", "research"),
        ]
        conn = AsyncMock()
        conn.fetch.return_value = rows
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        entries = await store.list_recent(limit=10)
        assert len(entries) == 3
        assert all(isinstance(e, MemoryEntry) for e in entries)

    @pytest.mark.asyncio
    async def test_list_recent_with_category_filter(self):
        """list_recent(category=...) should add category to the WHERE clause."""
        conn = AsyncMock()
        conn.fetch.return_value = []
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        await store.list_recent(limit=5, category=MemoryCategory.CODE)

        # Verify the category-filtered SQL was used
        call_args = conn.fetch.call_args
        sql = call_args[0][0]
        assert "WHERE category" in sql

    @pytest.mark.asyncio
    async def test_count_returns_integer(self):
        """count() returns the total number of memories."""
        conn = AsyncMock()
        conn.fetchval.return_value = 42
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        result = await store.count()
        assert result == 42

    @pytest.mark.asyncio
    async def test_count_handles_none_from_db(self):
        """count() handles None (empty table) by returning 0."""
        conn = AsyncMock()
        conn.fetchval.return_value = None
        pool = make_mock_pool(conn)
        store = MemoryStore(pool=pool)

        result = await store.count()
        assert result == 0


# ── MemoryRetriever Tests ─────────────────────────────────────────────────────

class TestMemoryRetriever:
    """Tests for MemoryRetriever semantic search with mocked asyncpg + registry."""

    def _make_search_row(self, content: str, score: float) -> dict:
        """Create a fake row as returned by the pgvector search query."""
        row = make_db_row(content=content)
        row["score"] = score
        return row

    @pytest.mark.asyncio
    async def test_search_returns_sorted_results(self):
        """search() should return results in ascending score order (most similar first)."""
        rows = [
            self._make_search_row("very relevant", 0.10),
            self._make_search_row("somewhat relevant", 0.45),
        ]
        conn = AsyncMock()
        conn.fetch.return_value = rows
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        mock_embed = AsyncMock(return_value=[0.1] * 768)
        with patch("memory.retriever.registry.embed_query", mock_embed):
            results = await retriever.search("what is pgvector?", top_k=5)

        assert len(results) == 2
        assert results[0].score < results[1].score  # sorted by score ascending

    @pytest.mark.asyncio
    async def test_search_uses_embed_query_not_embed(self):
        """
        Retrieval must use embed_query() (RETRIEVAL_QUERY task type),
        NOT embed() (RETRIEVAL_DOCUMENT).
        Using the wrong one degrades search quality.
        """
        conn = AsyncMock()
        conn.fetch.return_value = []
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        mock_embed_query = AsyncMock(return_value=[0.1] * 768)
        mock_embed_doc = AsyncMock(return_value=[0.1] * 768)

        with patch("memory.retriever.registry.embed_query", mock_embed_query), \
             patch("memory.retriever.registry.embed", mock_embed_doc):
            await retriever.search("query text")

        # embed_query should be called, embed should NOT
        mock_embed_query.assert_called_once()
        mock_embed_doc.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_filters_high_score_results(self):
        """Results with cosine distance > max_score should be excluded."""
        rows = [
            self._make_search_row("relevant", 0.20),      # within budget
            self._make_search_row("irrelevant", 0.85),    # above MAX_RELEVANCE_SCORE (0.7)
        ]
        conn = AsyncMock()
        conn.fetch.return_value = rows
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        with patch("memory.retriever.registry.embed_query", AsyncMock(return_value=[0.1] * 768)):
            results = await retriever.search("query", max_score=0.7)

        # Only the first result passes the filter
        assert len(results) == 1
        assert results[0].score == 0.20

    @pytest.mark.asyncio
    async def test_search_empty_query_returns_empty(self):
        """Empty query string should return empty list without hitting DB."""
        conn = AsyncMock()
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        results = await retriever.search("")
        assert results == []
        # DB should not have been called
        conn.fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_for_prompt_returns_formatted_string(self):
        """search_for_prompt() should return a formatted string for LLM injection."""
        rows = [self._make_search_row("asyncpg uses $1", 0.15)]
        conn = AsyncMock()
        conn.fetch.return_value = rows
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        with patch("memory.retriever.registry.embed_query", AsyncMock(return_value=[0.1] * 768)):
            result = await retriever.search_for_prompt("parameterized queries")

        assert result is not None
        assert "--- Relevant Memories ---" in result
        assert "asyncpg uses $1" in result
        assert "-------------------------" in result

    @pytest.mark.asyncio
    async def test_search_for_prompt_returns_none_when_no_results(self):
        """search_for_prompt() should return None when no memories are found."""
        conn = AsyncMock()
        conn.fetch.return_value = []
        pool = make_mock_pool(conn)
        retriever = MemoryRetriever(pool=pool)

        with patch("memory.retriever.registry.embed_query", AsyncMock(return_value=[0.1] * 768)):
            result = await retriever.search_for_prompt("something obscure")

        assert result is None
