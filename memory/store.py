"""
memory/store.py — MemoryStore: CRUD operations for the memory_entries table.

WHAT THIS DOES:
    Provides save() and delete() for storing memories in PostgreSQL.
    Every time you want the system to "remember" something, you call save().
    The store handles:
    1. Getting the embedding from Gemini (via registry.embed())
    2. Inserting the row into memory_entries with the vector

REPOSITORY PATTERN:
    The MemoryStore is a Repository — it completely hides the database.
    Code that calls store.save() doesn't know SQL exists.
    Code that calls store.delete() doesn't know asyncpg exists.

    If we switch from PostgreSQL to SQLite tomorrow, only this file changes.
    Everything that calls the store keeps working unchanged.

THE EMBEDDING STEP:
    Before inserting, we call registry.embed(content) to get the 768-dim
    vector. This is what makes the memory "semantic" — the vector encodes
    the MEANING of the content, not the literal words.

    This is exactly what Gemini's text-embedding-004 produces:
    - "transformer architecture" → [0.12, -0.34, 0.89, ...]  (768 numbers)
    - "attention mechanism in neural nets" → [0.11, -0.35, 0.87, ...]

    These two are close in vector space because they mean similar things.
    A keyword search would miss this connection entirely.

ASYNCPG QUERY SYNTAX:
    asyncpg uses PostgreSQL's native parameterized query format:
        $1, $2, $3... (not Python's %s or ?)

    For inserting a vector, we cast to the vector type:
        $3::vector  ← tells PostgreSQL "treat $3 as a vector type"

    Results come back as asyncpg.Record objects (dict-like).
    We convert to our Pydantic MemoryEntry immediately.
"""

import uuid
from typing import Any

from asyncpg import Pool

from core.logging import get_logger
from core.types import MemoryCategory
from memory.db import get_pool
from memory.models import MemoryEntry
from providers.registry import registry

log = get_logger("memory_store")


class MemoryStore:
    """
    CRUD interface for the memory_entries table.

    Usage:
        store = MemoryStore()

        # Save a memory
        entry = await store.save(
            content="Learned that cosine similarity is better than euclidean for text",
            category=MemoryCategory.LEARNING,
        )

        # Delete a memory
        await store.delete(entry.id)

        # List recent memories
        entries = await store.list_recent(limit=10)
    """

    def __init__(self, pool: Pool | None = None) -> None:
        # Accept an injected pool (for testing) or use the global singleton
        self._pool = pool

    @property
    def pool(self) -> Pool:
        return self._pool if self._pool is not None else get_pool()

    async def save(
        self,
        content: str,
        category: MemoryCategory,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        """
        Embed and store a memory in the database.

        Steps:
            1. Call Gemini to embed the content (RETRIEVAL_DOCUMENT task type)
            2. Insert the row with content + vector + metadata
            3. Return the saved MemoryEntry

        Args:
            content:  The text to remember.
            category: What kind of memory (LEARNING, RESEARCH, CODE, etc.)
            metadata: Optional extra data (source URL, agent name, etc.)

        Returns:
            The saved MemoryEntry with its generated UUID and timestamp.
        """
        if not content.strip():
            raise ValueError("Cannot save empty memory content.")

        meta = metadata or {}

        # Step 1: Get the embedding from Gemini.
        # We use RETRIEVAL_DOCUMENT because we're storing, not searching.
        # (Gemini optimizes the vector differently for storage vs query)
        embedding = await registry.embed(content)

        log.debug(
            "memory_embedding_ready",
            content_preview=content[:60],
            embedding_dims=len(embedding),
        )

        # Step 2: Insert into the database.
        # $3::vector tells PostgreSQL to cast our string to the vector type.
        # Python list[float] → asyncpg codec → "[0.1, 0.2, ...]" → PostgreSQL vector
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO memory_entries (content, category, metadata, embedding)
                VALUES ($1, $2, $3::jsonb, $4::vector)
                RETURNING id, content, category, metadata, created_at
                """,
                content,
                category.value,
                meta,          # asyncpg serializes dict to JSONB automatically
                embedding,     # our vector codec serializes list[float]
            )

        entry = _row_to_entry(row)
        log.info(
            "memory_saved",
            id=str(entry.id),
            category=category.value,
            content_preview=content[:60],
        )
        return entry

    async def delete(self, memory_id: uuid.UUID) -> bool:
        """
        Delete a memory by ID.

        Returns:
            True if the row was found and deleted, False if it didn't exist.
        """
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM memory_entries WHERE id = $1",
                memory_id,
            )

        # asyncpg returns "DELETE N" where N is the number of rows deleted
        deleted = result == "DELETE 1"
        log.info("memory_deleted", id=str(memory_id), found=deleted)
        return deleted

    async def list_recent(
        self,
        limit: int = 20,
        category: MemoryCategory | None = None,
    ) -> list[MemoryEntry]:
        """
        Fetch the most recently saved memories, optionally filtered by category.

        Useful for `!memories` command to show what Robin has stored.

        Args:
            limit:    Maximum number of entries to return.
            category: If provided, only return entries of this category.
        """
        async with self.pool.acquire() as conn:
            if category is not None:
                rows = await conn.fetch(
                    """
                    SELECT id, content, category, metadata, created_at
                    FROM memory_entries
                    WHERE category = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    category.value,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id, content, category, metadata, created_at
                    FROM memory_entries
                    ORDER BY created_at DESC
                    LIMIT $1
                    """,
                    limit,
                )

        return [_row_to_entry(row) for row in rows]

    async def count(self) -> int:
        """Return the total number of stored memories."""
        async with self.pool.acquire() as conn:
            result = await conn.fetchval("SELECT COUNT(*) FROM memory_entries")
        return result or 0


def _row_to_entry(row: Any) -> MemoryEntry:
    """
    Convert an asyncpg.Record to a MemoryEntry Pydantic model.

    This is the boundary between the DB layer (asyncpg.Record)
    and the application layer (typed Pydantic model).

    We explicitly exclude the embedding field in most queries to keep
    responses compact — the retriever includes it only when needed.
    """
    return MemoryEntry(
        id=row["id"],
        content=row["content"],
        category=MemoryCategory(row["category"]),
        metadata=dict(row["metadata"]) if row["metadata"] else {},
        embedding=None,  # Not selected in most queries — saves bandwidth
        created_at=row["created_at"],
    )
