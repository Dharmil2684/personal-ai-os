"""
bot/memory.py — Working Memory Manager (Short-term Context Assembly).

WHAT IS "WORKING MEMORY":
    This is Layer 1 of our two-layer context system.

    Layer 1 (THIS FILE) — Short-term / Working Memory:
        The last N messages from the Discord channel.
        Keeps the CURRENT conversation coherent.
        Lives only in RAM — gone when the bot restarts.

    Layer 2 (Robin / pgvector — Day 4) — Long-term / Semantic Memory:
        Past memories retrieved by vector similarity search.
        Persists across restarts and weeks.
        Added to the prompt alongside short-term context.

WHY TOKEN BUDGETING MATTERS:
    Even though Gemini 2.0 Flash has a 1M token context window, we don't
    want to blindly dump 100 messages into every request because:

    1. Cost — some providers charge per token (not Gemini free tier, but
       Groq and OpenRouter have limits)
    2. Speed — more tokens = slower response
    3. "Lost in the middle" — research shows LLMs attend less to context
       in the middle of a very long prompt. Shorter = better attention.
    4. Day 4 — we need to reserve budget for Robin's long-term memories.

TOKEN ESTIMATION:
    We don't have a real tokenizer here (that would require loading the
    model's tokenizer library). We use the industry rule-of-thumb:
        1 token ≈ 4 characters for English text

    This is accurate enough for budgeting purposes (±10-15%).
    For precise counts, we'd use tiktoken or the Gemini count_tokens API.

CONTEXT ASSEMBLY ORDER (most important at the end):
    LLMs pay more attention to content near the END of the prompt.
    So we order: oldest messages → newest messages → current message.
    This mirrors how humans think about "recent conversation".
"""

import discord

from core.logging import get_logger
from core.types import Message, MessageRole

log = get_logger("working_memory")

# ── Configuration ─────────────────────────────────────────────────────────────

# Maximum Discord messages to fetch from channel history.
MAX_HISTORY_MESSAGES = 20

# Token budget for the history slice.
# Full context budget breakdown (rough):
#   System prompt (persona):        ~600 tokens
#   Long-term memories (Day 4):   ~2,000 tokens (reserved, empty now)
#   Working memory (THIS):         ~3,000 tokens  ← this constant
#   Response (max_tokens):         ~2,048 tokens
#   Total:                         ~7,648 tokens   (well under Gemini's 1M)
HISTORY_TOKEN_BUDGET = 3_000

# Rough token estimation: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Rough token count estimate. Accurate enough for budgeting (±15%)."""
    return max(1, len(text) // CHARS_PER_TOKEN)


async def get_working_memory(
    channel: discord.TextChannel,
    current_message: discord.Message,
) -> list[Message]:
    """
    Fetch and format the recent message history from a Discord channel.

    This is the short-term context for the current conversation.
    The current message itself is NOT included — the caller adds it.

    Algorithm:
        1. Fetch up to MAX_HISTORY_MESSAGES messages BEFORE the current one.
           (using before=current_message ensures we don't include it)
        2. Reverse so oldest is first (LLMs expect chronological order).
        3. Walk from OLDEST to NEWEST, accumulating tokens.
        4. Stop when we'd exceed HISTORY_TOKEN_BUDGET.
        5. Convert to our Message format.

    Args:
        channel:         The Discord channel to fetch history from.
        current_message: The message that triggered this response.
                         Used as the cutoff point for history fetch.

    Returns:
        List of Messages in chronological order (oldest first).
        Does NOT include the current user message.
    """
    raw_messages: list[discord.Message] = []

    # Fetch history BEFORE the current message (excludes it automatically)
    async for msg in channel.history(
        limit=MAX_HISTORY_MESSAGES,
        before=current_message,
    ):
        # Skip empty messages (images-only, embeds-only, etc.)
        if not msg.content.strip():
            continue
        raw_messages.append(msg)

    # Discord returns newest first — reverse for chronological order
    raw_messages.reverse()

    # Build Message objects within token budget
    context: list[Message] = []
    token_count = 0

    for msg in raw_messages:
        tokens = _estimate_tokens(msg.content)

        if token_count + tokens > HISTORY_TOKEN_BUDGET:
            log.debug(
                "working_memory_budget_reached",
                messages_included=len(context),
                messages_skipped=len(raw_messages) - len(context),
                tokens_used=token_count,
            )
            break

        # Determine role:
        # - Bot messages are the "assistant" (previous agent replies)
        # - Everything else is "user"
        role = MessageRole.ASSISTANT if msg.author.bot else MessageRole.USER

        # Prefix non-bot messages with the author's display name.
        # This helps the LLM distinguish between multiple humans in the channel.
        content = msg.content
        if not msg.author.bot:
            content = f"{msg.author.display_name}: {msg.content}"

        context.append(Message(role=role, content=content))
        token_count += tokens

    log.debug(
        "working_memory_assembled",
        channel=channel.name,
        messages=len(context),
        tokens_estimated=token_count,
    )

    return context
