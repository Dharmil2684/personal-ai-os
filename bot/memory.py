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

# Token budget for the Discord history slice.
# Full context budget breakdown (rough):
#   System prompt (persona):        ~600 tokens
#   Long-term memories (THIS DAY):  ~1,500 tokens
#   Discord history (Layer 1):      ~2,500 tokens  ← reduced to fit Layer 2
#   Response (max_tokens):          ~2,048 tokens
#   Total:                          ~6,648 tokens   (well under Gemini's 1M)
HISTORY_TOKEN_BUDGET = 2_500

# Token budget for long-term memories (Layer 2).
# Memories are short (1-3 sentences each), so 5 memories ≈ 500-800 tokens.
MEMORY_TOKEN_BUDGET = 1_500

# Rough token estimation: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Rough token count estimate. Accurate enough for budgeting (±15%)."""
    return max(1, len(text) // CHARS_PER_TOKEN)


async def get_working_memory(
    channel: discord.TextChannel,
    current_message: discord.Message,
    retriever=None,
) -> list[Message]:
    """
    Assemble the full short + long-term context for an agent response.

    Two-layer context (as of Day 4):

    Layer 1 — Short-term (Discord history):
        Last N messages from the channel. Keeps current conversation coherent.

    Layer 2 — Long-term (pgvector memories, if retriever provided):
        Semantically similar past memories fetched from the DB.
        Injected BEFORE the Discord history so recent messages take precedence.

    Final message order (oldest content first, so LLM attends most to recent):
        [long-term memories]    <- from pgvector (Layer 2)
        [Discord history]       <- recent messages (Layer 1)
        (current message is added by the caller, after this function returns)

    Args:
        channel:         The Discord channel to fetch history from.
        current_message: The message that triggered this response.
        retriever:       Optional MemoryRetriever for Layer 2 injection.
                         If None, only Layer 1 is returned (backward compatible).

    Returns:
        List of Messages in chronological order (oldest first).
        Does NOT include the current user message.
    """
    # -- Layer 1: Short-term Discord history ----------------------------------
    raw_messages: list[discord.Message] = []

    async for msg in channel.history(
        limit=MAX_HISTORY_MESSAGES,
        before=current_message,
    ):
        if not msg.content.strip():
            continue
        raw_messages.append(msg)

    raw_messages.reverse()  # Discord returns newest first -> make oldest first

    history_context: list[Message] = []
    token_count = 0

    for msg in raw_messages:
        tokens = _estimate_tokens(msg.content)
        if token_count + tokens > HISTORY_TOKEN_BUDGET:
            log.debug(
                "working_memory_history_budget_reached",
                messages_included=len(history_context),
                messages_skipped=len(raw_messages) - len(history_context),
                tokens_used=token_count,
            )
            break
        role = MessageRole.ASSISTANT if msg.author.bot else MessageRole.USER
        content = msg.content
        if not msg.author.bot:
            content = f"{msg.author.display_name}: {msg.content}"
        history_context.append(Message(role=role, content=content))
        token_count += tokens

    # -- Layer 2: Long-term semantic memories ---------------------------------
    memory_context: list[Message] = []

    if retriever is not None:
        try:
            # Search using the CURRENT user message as the query.
            # This finds memories relevant to what the user just said.
            memory_fragment = await retriever.search_for_prompt(
                query=current_message.content,
                top_k=5,
            )
            if memory_fragment:
                # Inject memories as a USER message so they appear in the
                # conversation history. Framed clearly so the LLM knows
                # these are recalled memories, not new messages.
                memory_context.append(
                    Message(
                        role=MessageRole.USER,
                        content=memory_fragment,
                    )
                )
                log.debug(
                    "working_memory_memories_injected",
                    fragment_tokens=_estimate_tokens(memory_fragment),
                )
        except Exception as exc:
            # Memory retrieval is best-effort -- if it fails, continue without it.
            # Never let a DB error block the bot from responding.
            log.warning("working_memory_retrieval_failed", error=str(exc))

    # Assemble final context: memories first, then Discord history
    # (LLMs attend more to content near the END of the context)
    full_context = memory_context + history_context

    log.debug(
        "working_memory_assembled",
        channel=channel.name,
        history_messages=len(history_context),
        memory_messages=len(memory_context),
        total_messages=len(full_context),
        history_tokens_estimated=token_count,
    )

    return full_context

