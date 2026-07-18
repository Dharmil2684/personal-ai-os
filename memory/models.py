"""
memory/models.py — Pydantic models for the memory layer.

WHY SEPARATE MODELS FROM DB ROWS:
    asyncpg returns rows as asyncpg.Record objects (like dicts).
    We convert them to Pydantic models immediately after DB reads.

    Benefits:
    - Type safety: IDE knows the fields and their types
    - Validation: bad data from DB raises immediately
    - Serialization: easy to pass to LLM prompts or log as JSON
    - Abstraction: the rest of the app doesn't know asyncpg exists

    This is the Repository pattern: the DB layer speaks asyncpg.Record,
    the application layer speaks Pydantic. The store/retriever translate.
"""

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from core.types import MemoryCategory


class MemoryEntry(BaseModel):
    """
    A single memory stored in the memory_entries table.

    This is the application-layer representation of a DB row.
    Created by MemoryStore after reading from PostgreSQL.
    """

    id: uuid.UUID
    content: str
    category: MemoryCategory
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Embedding is optional here — we don't always need to return it
    # (it's 768 floats, which is verbose in logs and prompts)
    embedding: list[float] | None = None
    created_at: datetime

    def to_prompt_fragment(self) -> str:
        """
        Format this memory as a concise line for LLM injection.

        Example output:
            [MEMORY | research | 2025-07-10]: Learned that pgvector uses
            cosine similarity by default for text embeddings.

        This format makes it clear to the LLM that these are recalled
        memories, not current conversation.
        """
        date_str = self.created_at.strftime("%Y-%m-%d")
        return f"[MEMORY | {self.category.value} | {date_str}]: {self.content}"


class MemorySearchResult(BaseModel):
    """
    A memory entry with its similarity score from a vector search.

    The score is cosine distance (0 = identical, 2 = opposite meaning).
    Lower score = more relevant to the query.

    We include the score so callers can:
    - Filter out low-relevance results (score > threshold)
    - Log/debug why certain memories were surfaced
    """

    memory: MemoryEntry
    score: float = Field(description="Cosine distance (lower = more similar)")

    @property
    def similarity(self) -> float:
        """Convert cosine distance to similarity (higher = more similar)."""
        return 1.0 - self.score
