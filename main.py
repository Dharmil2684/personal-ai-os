"""
main.py — Nexus bot entry point.

HOW TO RUN:
    uv run python main.py

WHY `async with NexusBot() as bot`:
    This is the async context manager pattern for discord.py 2.x.

    It ensures:
    1. Bot starts up cleanly (setup_hook runs)
    2. If interrupted (Ctrl+C), it shuts down gracefully:
       - Closes the WebSocket connection to Discord
       - Cancels pending tasks
       - Logs out cleanly

    The alternative (bot.run()) is simpler but doesn't give you control
    over startup/shutdown. For a production system, async context managers
    are the right pattern.

ASYNCIO.RUN:
    Everything in our system is async — the Discord WebSocket, HTTP calls,
    database queries. asyncio.run() creates the event loop and runs until
    the coroutine completes (i.e., until the bot shuts down).

    There is ONE event loop. Everything shares it. This is why:
    - We use `asyncio.to_thread` for sync calls (they'd block the loop)
    - We never use time.sleep() — only await asyncio.sleep()
    - All I/O is async (discord.py, httpx, asyncpg)
"""

import asyncio
import sys

from bot.client import NexusBot
from core.config import settings
from core.logging import get_logger, setup_logging

log = get_logger("main")


async def main() -> None:
    """Start the Nexus bot."""
    setup_logging()

    if not settings.discord_token:
        log.error("discord_token_missing")
        print("❌ DISCORD_TOKEN is not set in .env — cannot start the bot.")
        sys.exit(1)

    log.info(
        "nexus_starting",
        model=settings.default_model,
        environment=settings.environment.value,
    )

    async with NexusBot() as bot:
        await bot.start(settings.discord_token)


if __name__ == "__main__":
    asyncio.run(main())
