"""
bot/cogs/conversation.py — Natural conversation handler.

CONCEPT: discord.py Cogs
════════════════════════
A Cog is a class that groups related bot behavior (events + commands).
Think of it like a "controller" in MVC architecture.

WHY COGS INSTEAD OF ONE BIG FILE:
    Without Cogs, you'd put everything in client.py:
        @bot.event
        async def on_message(...): ...
        @bot.command()
        async def ask(...): ...
        # 500 lines later...

    With Cogs, behavior is split into focused modules:
        ConversationCog — handles natural chat in agent channels
        CommandsCog     — handles !ask, !status, !help

    Cogs can be hot-reloaded without restarting the bot (useful in development).
    They're also independently testable.

THE INFINITE LOOP PROBLEM:
    When our bot sends a message, Discord fires on_message for THAT message too.
    If we don't guard against this:

        User says "what is RAG?"
        → bot replies "RAG is..."
        → on_message fires for bot's own reply
        → bot tries to reply to itself: "RAG is... RAG is... RAG is..."
        → infinite loop until Discord rate-limits us

    THE FIX (line 1 of every on_message handler):
        if message.author.bot:
            return

    This is non-negotiable. Always first. Always unconditional.

TYPING INDICATOR:
    `async with channel.typing():` shows "Nexus is typing..." in Discord.
    Without it: users see nothing for 2-3 seconds, then suddenly a response.
    With it: they see the typing indicator — feels like a real conversation.
    The `async with` block automatically starts AND stops the indicator.

DISCORD MESSAGE LENGTH LIMIT:
    Discord caps messages at 2,000 characters.
    LLM responses can easily be 3,000-5,000 characters.
    We split long responses into chunks — each sent as a separate message.
    The user sees them arrive in sequence, like multi-part messages.
"""

import discord
from discord.ext import commands

from bot import memory as working_memory_module
from bot import personas, router
from core.config import settings
from core.exceptions import ProviderError, ProviderUnavailableError
from core.logging import get_logger
from core.types import AgentName, Message, MessageRole, ModelConfig
from providers.registry import registry

log = get_logger("conversation_cog")

# Discord's hard message length limit
DISCORD_MAX_CHARS = 2_000


class ConversationCog(commands.Cog):
    """
    Handles natural, channel-based conversations with agents.

    This Cog listens to every message and decides if and how to respond:
    - In a designated channel (e.g. #coding) → always reply as that agent
    - In any channel with @mention → reply as the appropriate agent
    - Messages from bots → always ignore (prevents infinite loops)
    - Messages starting with ! → let CommandsCog handle them
    """

    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        """
        The core event handler for natural conversations.

        Order of checks matters:
        1. Bot guard — MUST be first, prevents infinite loops
        2. Command guard — let CommandsCog handle ! commands
        3. DM guard — we don't handle DMs (yet)
        4. Channel routing — find the right agent
        5. Mention check — if not in agent channel, only respond if mentioned
        6. Build context + call LLM
        """

        # ── 1. THE MOST IMPORTANT CHECK — NEVER REMOVE THIS ──────────────────
        # If we don't check this, the bot will reply to its own messages forever.
        if message.author.bot:
            return

        # ── 2. Let command processor handle !commands ─────────────────────────
        # process_commands() checks if the message is a command.
        # If it is, the corresponding @commands.command handler fires.
        # We still need to call it here so commands work even in agent channels.
        await self.bot.process_commands(message)

        # After process_commands, if it was a command, return.
        ctx = await self.bot.get_context(message)
        if ctx.valid:
            return

        # ── 3. Ignore DMs for now ─────────────────────────────────────────────
        if isinstance(message.channel, discord.DMChannel):
            return

        # ── 4. Determine which agent should respond ───────────────────────────
        channel_name = message.channel.name
        assigned_agent = router.get_agent_for_channel(channel_name)

        bot_mentioned = self.bot.user in message.mentions

        if assigned_agent is None and not bot_mentioned:
            # Not an agent channel, and bot not mentioned → ignore
            return

        if assigned_agent is None and bot_mentioned:
            # @mentioned outside an agent channel → Shikamaru handles it
            agent = router.get_agent_for_mention(channel_name)
        else:
            agent = assigned_agent

        # ── 5. Build context and reply ────────────────────────────────────────
        await self._respond(message, agent)

    async def _respond(
        self,
        message: discord.Message,
        agent: AgentName,
    ) -> None:
        """
        Assemble context and generate a response from the agent.

        Steps:
            1. Show typing indicator (UX)
            2. Fetch working memory (recent channel history)
            3. Add current message
            4. Prepend system prompt (persona)
            5. Call registry.complete()
            6. Send response (chunked if > 2000 chars)
        """
        async with message.channel.typing():
            try:
                # Step 1: Get recent channel history + long-term memories
                # Pass the bot's retriever so Layer 2 memories are injected
                history: list[Message] = await working_memory_module.get_working_memory(
                    channel=message.channel,
                    current_message=message,
                    retriever=getattr(self.bot, "memory_retriever", None),
                )

                # Step 2: Add the current user message to the end
                current = Message(
                    role=MessageRole.USER,
                    content=f"{message.author.display_name}: {message.content}",
                )
                history.append(current)

                # Step 3: Prepend system prompt (agent persona)
                system_prompt = personas.get_system_prompt(agent)
                full_messages = [
                    Message(role=MessageRole.SYSTEM, content=system_prompt),
                    *history,
                ]

                # Step 4: Configure the LLM call
                # temperature=0.8 gives personality without being incoherent.
                # 0.0 = deterministic/robotic, 1.0+ = creative/unpredictable.
                config = ModelConfig(
                    model=settings.default_model,
                    temperature=0.8,
                    max_tokens=1024,
                )

                # Step 5: Call the provider registry (with automatic failover)
                response_text = await registry.complete(full_messages, config)

                log.info(
                    "agent_responded",
                    agent=agent.value,
                    channel=message.channel.name,
                    user=message.author.display_name,
                    response_length=len(response_text),
                )

                # Step 6: Send the response, chunked if needed
                await self._send_chunked(message.channel, response_text)

            except ProviderUnavailableError as exc:
                log.error("all_providers_failed", error=str(exc))
                await message.reply(
                    "⚠️ All AI providers are currently unavailable. Try again in a moment.",
                    mention_author=False,
                )
            except ProviderError as exc:
                log.error("provider_error_in_conversation", error=str(exc))
                await message.reply(
                    "⚠️ Something went wrong reaching the AI. Try again.",
                    mention_author=False,
                )
            except Exception as exc:
                log.exception("unexpected_error_in_conversation", error=str(exc))
                await message.reply(
                    "⚠️ An unexpected error occurred.",
                    mention_author=False,
                )

    async def _send_chunked(
        self,
        channel: discord.TextChannel,
        text: str,
    ) -> None:
        """
        Send a response that might be longer than Discord's 2,000 character limit.

        WHY CHUNKING:
            Discord silently rejects messages over 2,000 characters.
            No error, no partial send — the message just disappears.
            We split on newlines to avoid cutting mid-sentence.

        Strategy:
            Split the text into chunks of <= DISCORD_MAX_CHARS,
            trying to break at newline boundaries when possible.
        """
        if len(text) <= DISCORD_MAX_CHARS:
            await channel.send(text)
            return

        # Split into chunks, breaking at newlines where possible
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for line in text.split("\n"):
            line_len = len(line) + 1  # +1 for the newline

            if current_len + line_len > DISCORD_MAX_CHARS:
                if current_chunk:
                    chunks.append("\n".join(current_chunk))
                current_chunk = [line]
                current_len = line_len
            else:
                current_chunk.append(line)
                current_len += line_len

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        for chunk in chunks:
            if chunk.strip():
                await channel.send(chunk)


async def setup(bot: commands.Bot) -> None:
    """
    Required by discord.py's Cog loading system.

    When bot.load_extension("bot.cogs.conversation") is called,
    discord.py looks for a top-level setup() function in the module.
    This is the entry point — it adds the Cog to the bot.
    """
    await bot.add_cog(ConversationCog(bot))
