"""
memory/retriever.py — Semantic search over memory_entries using pgvector.

THE CORE CONCEPT — VECTOR SIMILARITY SEARCH:

    Imagine every piece of text as a point in a 768-dimensional space.
    Text with similar meaning clusters close together. Text with different
    meaning is far apart.

    When you search, we embed your query into the same space and find
    the closest stored memories — regardless of exact wording.

    Example:
        Stored: "The attention mechanism is what makes transformers powerful"
        Query:  "how does self-attention work?"
        Keyword search result: 0 matches (no shared words)
        Vector search result:  FOUND (0.12 cosine distance — very similar)

THE COSINE DISTANCE OPERATOR (<=>):
    PostgreSQL + pgvector adds the <=> operator for cosine distance.

    Cosine distance = 1 - cosine_similarity
    - 0.0 = identical meaning (same sentence)
    - 0.5 = somewhat related
    - 1.0 = completely unrelated
    - 2.0 = opposite meaning (theoretical maximum)

    WHY COSINE, NOT EUCLIDEAN (<->):
        Cosine measures the ANGLE between vectors (direction = meaning).
        Euclidean measures the DISTANCE between endpoints (magnitude = length).

        "cat" embedded as short text vs "The cat is a furry animal that meows"
        embedded as long text — both have the same *meaning* but different
        magnitudes. Cosine sees them as close. Euclidean sees them as far.

        For text embeddings, meaning is what matters → use cosine.

THE FULL SEARCH QUERY:
    SELECT id, content, category, metadata, created_at,
           embedding <=> $1::vector AS score
    FROM memory_entries
    ORDER BY score ASC          ← lower score = more similar
    LIMIT $2

    The key optimization: the IVFFlat index on `embedding` means PostgreSQL
    doesn't compare every row — it uses approximate nearest-neighbor search.
    100,000 rows → still fast.

TOP-K SEARCH (not threshold-based):
    We return the top K results regardless of score.
    Alternative: return all results with score < threshold.

    WHY TOP-K:
        Thresholds are hard to tune. What's "close enough"?
        Top-K gives predictable context size (always inject 5 memories).
        For an LLM, having a fixed context budget is simpler to reason about.

    We do soft-filter by a max_score though — if the closest memory is still
    far away (score > 0.8), we return nothing. Injecting irrelevant memories
    is worse than injecting none.

RETRIEVAL_QUERY vs RETRIEVAL_DOCUMENT:
    When we STORE: registry.embed(content) → RETRIEVAL_DOCUMENT task type
    When we SEARCH: registry.embed_query(query) → RETRIEVAL_QUERY task type

    Gemini's text-embedding-004 is optimized differently per task:
    - RETRIEVAL_DOCUMENT: for the text being indexed
    - RETRIEVAL_QUERY: for the search query

    Using the wrong task type measurably degrades retrieval quality.
    This is why we have TWO embed methods in the provider interface.
"""

from asyncpg import Pool

from core.logging import get_logger
from core.types import MemoryCategory
from memory.db import get_pool
from memory.models import MemoryEntry, MemorySearchResult
from providers.registry import registry

log = get_logger("memory_retriever")

# Memories with cosine distance above this are too different to be useful.
# 0.0 = perfect match, 1.0 = completely unrelated.
# 0.7 is a loose threshold — tune this based on your data.
MAX_RELEVANCE_SCORE = 0.7


class MemoryRetriever:
    """
    Semantic search over the memory_entries table.

    Usage:
        retriever = MemoryRetriever()

        results = await retriever.search("how does RAG work?", top_k=5)
        for result in results:
            print(f"{result.score:.3f}: {result.memory.content}")

        # Filter by category
        code_results = await retriever.search(
            "async function pattern",
            top_k=3,
            category=MemoryCategory.CODE,
        )
    """

    def __init__(self, pool: Pool | None = None) -> None:
        self._pool = pool

    @property
    def pool(self) -> Pool:
        return self._pool if self._pool is not None else get_pool()

    async def search(
        self,
        query: str,
        top_k: int = 5,
        category: MemoryCategory | None = None,
        max_score: float = MAX_RELEVANCE_SCORE,
    ) -> list[MemorySearchResult]:
        """
        Find the top-K memories most semantically similar to `query`.

        Steps:
            1. Embed the query using RETRIEVAL_QUERY task type
            2. Run pgvector cosine distance search
            3. Filter out low-relevance results (score > max_score)
            4. Return ranked MemorySearchResults

        Args:
            query:     The search query (plain text, e.g. from a user message).
            top_k:     How many results to return (default: 5).
            category:  Optional filter — only return memories of this category.
            max_score: Discard results with cosine distance above this (0–1).

        Returns:
            List of MemorySearchResult ordered by relevance (best first).
            May be empty if no memories pass the max_score filter.
        """
        if not query.strip():
            return []

        # Step 1: Embed the query.
        # IMPORTANT: use embed_query() (RETRIEVAL_QUERY), NOT embed() (RETRIEVAL_DOCUMENT)
        # Using the wrong task type degrades search quality.
        query_embedding = await registry.embed_query(query)

        log.debug(
            "memory_search_query_embedded",
            query_preview=query[:60],
            dims=len(query_embedding),
        )

        # Step 2: Run the pgvector cosine distance search.
        # The <=> operator computes cosine distance between vectors.
        # ORDER BY score ASC puts the most similar (lowest distance) first.
        async with self.pool.acquire() as conn:
            if category is not None:
                rows = await conn.fetch(
                    """
                    SELECT
                        id, content, category, metadata, created_at,
                        embedding <=> $1::vector AS score
                    FROM memory_entries
                    WHERE category = $2
                    ORDER BY score ASC
                    LIMIT $3
                    """,
                    query_embedding,
                    category.value,
                    top_k,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT
                        id, content, category, metadata, created_at,
                        embedding <=> $1::vector AS score
                    FROM memory_entries
                    ORDER BY score ASC
                    LIMIT $2
                    """,
                    query_embedding,
                    top_k,
                )

        # Step 3: Convert rows and filter by relevance score
        results = []
        for row in rows:
            score = float(row["score"])
            if score > max_score:
                # Too dissimilar — stop here (results are ordered by score,
                # so all remaining will also exceed the threshold)
                break

            entry = MemoryEntry(
                id=row["id"],
                content=row["content"],
                category=MemoryCategory(row["category"]),
                metadata=dict(row["metadata"]) if row["metadata"] else {},
                embedding=None,  # Don't include embedding in results
                created_at=row["created_at"],
            )
            results.append(MemorySearchResult(memory=entry, score=score))

        log.info(
            "memory_search_complete",
            query_preview=query[:60],
            results_found=len(results),
            top_score=results[0].score if results else None,
        )
        return results

    async def search_for_prompt(
        self,
        query: str,
        top_k: int = 5,
    ) -> str | None:
        """
        Search memories and format them as a prompt fragment for LLM injection.

        This is the method called by bot/memory.py when assembling context.
        Returns a formatted string ready to inject into the prompt, or None
        if no relevant memories were found.

        Example output:
            --- Relevant Memories ---
            [MEMORY | learning | 2025-07-10]: pgvector uses cosine similarity...
            [MEMORY | code | 2025-07-11]: asyncpg uses $1 not %s for params...
            -------------------------
        """
        results = await self.search(query=query, top_k=top_k)
        if not results:
            return None

        lines = ["--- Relevant Memories ---"]
        for result in results:
            lines.append(result.memory.to_prompt_fragment())
        lines.append("-------------------------")

        return "\n".join(lines)
