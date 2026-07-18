"""
memory/db.py — asyncpg connection pool (database infrastructure).

WHY CONNECTION POOLS:
    Imagine a library with one librarian (single connection).
    If 10 people ask for books simultaneously, 9 of them wait.

    A connection pool is like a library with N librarians.
    10 simultaneous requests → each gets a librarian immediately.

    In our async bot, multiple coroutines run "simultaneously" in the
    event loop. Each time we query the DB, we need a connection. Without
    a pool, they'd queue up and block each other.

    asyncpg recommends pool sizes of 10–20 for typical workloads.

WHY ASYNCPG OVER PSYCOPG2:
    psycopg2 is synchronous — it blocks the OS thread while waiting for
    PostgreSQL to respond. In an asyncio app, blocking the thread blocks
    the entire event loop (all Discord events stop processing).

    asyncpg is built specifically for asyncio — it uses Python's async/await
    all the way down to the socket level. The event loop stays responsive
    while waiting for DB responses.

CONNECTION LIFECYCLE:
    1. `connect_db()` creates the pool at bot startup (in setup_hook)
    2. `async with pool.acquire() as conn:` borrows a connection
    3. At the end of the `async with` block, the connection is returned
    4. `close_db()` shuts down all connections cleanly at bot shutdown

PARAMETERIZED QUERIES — $1, $2, NOT %s:
    asyncpg (like all PostgreSQL drivers) uses positional parameters.
    NEVER build queries by string formatting — that's SQL injection:
        BAD:  f"WHERE content = '{user_input}'"   ← SQL injection!
        GOOD: "WHERE content = $1", user_input     ← safe

PGVECTOR SETUP:
    asyncpg doesn't know about the `vector` type out of the box.
    We need to register a codec that tells asyncpg how to send/receive
    vector data. This is done with `register_vector()` below.

    The vector is serialized as a comma-separated string with brackets:
    "[0.1, 0.2, 0.3, ...]" — asyncpg converts this from/to Python list.
"""

import asyncpg
from asyncpg import Pool

from core.config import settings
from core.logging import get_logger

log = get_logger("memory_db")

# Module-level pool — initialized once, used everywhere.
# Type is Pool | None so we can check if it's been initialized.
_pool: Pool | None = None


async def connect_db() -> Pool:
    """
    Create the asyncpg connection pool and register the pgvector codec.

    Call this ONCE at bot startup in setup_hook().
    After this, use get_pool() to access the pool anywhere.

    Returns:
        The initialized Pool object.

    Raises:
        asyncpg.PostgresConnectionError: If DATABASE_URL is wrong or
        Supabase is unreachable.
    """
    global _pool

    if not settings.database_url:
        raise RuntimeError(
            "DATABASE_URL is not set in .env. "
            "Memory features require a PostgreSQL connection."
        )

    log.info("db_connecting", url_prefix=settings.database_url[:30] + "...")

    _pool = await asyncpg.create_pool(
        dsn=settings.database_url,
        min_size=2,   # Keep 2 connections always warm
        max_size=10,  # Up to 10 concurrent connections
        command_timeout=30,  # Fail if a query takes > 30s
    )

    # Register the vector type codec.
    # pgvector stores vectors as text in the wire protocol.
    # This codec tells asyncpg to convert:
    #   Python list[float] → "[0.1, 0.2, ...]" (when sending)
    #   "[0.1, 0.2, ...]" → Python list[float] (when receiving)
    async with _pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await _register_vector_codec(conn)

    log.info("db_connected", pool_min=2, pool_max=10)
    return _pool


async def _register_vector_codec(conn: asyncpg.Connection) -> None:
    """
    Register a custom type codec for pgvector's `vector` type.

    Without this, asyncpg doesn't know how to handle vector columns —
    it would raise "unknown type vector" when reading results.

    The codec:
    - encoder: Python list[float] → "[f1, f2, ...]" string
    - decoder: "[f1, f2, ...]" string → Python list[float]
    """
    def encode_vector(value: list[float]) -> str:
        return "[" + ",".join(str(v) for v in value) + "]"

    def decode_vector(text: str) -> list[float]:
        return [float(v) for v in text.strip("[]").split(",")]

    await conn.set_type_codec(
        "vector",
        encoder=encode_vector,
        decoder=decode_vector,
        schema="public",
        format="text",
    )


def get_pool() -> Pool:
    """
    Get the initialized connection pool.

    Call connect_db() before using this.
    Raises RuntimeError if the pool hasn't been initialized yet.
    """
    if _pool is None:
        raise RuntimeError(
            "Database pool not initialized. "
            "Call connect_db() at startup before accessing the pool."
        )
    return _pool


async def close_db() -> None:
    """
    Close all pool connections cleanly.

    Call this at bot shutdown (in the bot's cleanup code).
    Ensures all in-flight queries complete before disconnecting.
    """
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        log.info("db_disconnected")
