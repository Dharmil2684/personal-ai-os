"""
bot/cogs/commands.py — Prefix commands for Nexus bot.

COMMANDS vs NATURAL CHAT:
    Natural chat (ConversationCog) → just type in the channel, agent replies.
    Commands (this file) → structured interactions with explicit intent.

    Commands are useful when you want:
    - Precise output format (e.g. !status → structured health check)
    - Actions that work from ANY channel (not just agent channels)
    - Quick shortcuts without specifying the agent explicitly

DISCORD.PY COMMAND SYNTAX:
    @commands.command(name="ask")
    async def ask(self, ctx: commands.Context, *, question: str):
        ...

    - `ctx` — the context object: has ctx.send(), ctx.author, ctx.channel, etc.
    - `*, question` — the `*` means "everything after !ask becomes question"
    - `ctx.send()` — sends a message to the same channel

AVAILABLE COMMANDS:
    !ask <question>   — Ask anything, routed to Shikamaru by default
    !status           — Show which agents are online and provider health
    !agents           — List all agents and their channels
    !help             — Custom help (replaces discord.py's default)
"""

import discord
from discord.ext import commands

from bot import personas, router
from core.config import settings
from core.exceptions import ProviderError
from core.logging import get_logger
from core.types import AgentName, Message, MessageRole, MemoryCategory, ModelConfig
from memory.store import MemoryStore
from providers.registry import registry

log = get_logger("commands_cog")

# Agent display names for the !agents and !status commands
AGENT_DISPLAY: dict[AgentName, tuple[str, str]] = {
    AgentName.PLANNER:  ("🧠 Shikamaru", "Strategic planning & orchestration"),
    AgentName.CODING:   ("⚙️ Edward",    "Code generation, review, debugging"),
    AgentName.LEARNING: ("📚 Korosensei", "Lessons, quizzes, concept explanations"),
    AgentName.RESEARCH: ("🔬 Senku",     "Papers, repos, benchmarks, analysis"),
    AgentName.NEWS:     ("📰 Morgans",   "AI news digest, model releases"),
    AgentName.MEMORY:   ("📁 Robin",     "Memory storage & retrieval"),
}


class CommandsCog(commands.Cog):
    """
    Prefix-based commands for structured interactions.
    Works from any channel — not just designated agent channels.
    """

    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.command(name="ask", help="Ask any agent a question directly.")
    async def ask(self, ctx: commands.Context, *, question: str) -> None:
        """
        Ask a question — routes to Shikamaru by default.

        Usage:
            !ask what is RAG?
            !ask explain transformer architecture

        Shikamaru will answer or redirect to the appropriate channel/agent.
        """
        async with ctx.typing():
            try:
                system_prompt = personas.get_system_prompt(AgentName.PLANNER)
                messages = [
                    Message(role=MessageRole.SYSTEM, content=system_prompt),
                    Message(
                        role=MessageRole.USER,
                        content=f"{ctx.author.display_name}: {question}",
                    ),
                ]
                config = ModelConfig(
                    model=settings.default_model,
                    temperature=0.7,
                    max_tokens=1024,
                )
                response = await registry.complete(messages, config)
                await ctx.reply(response, mention_author=False)

            except ProviderError as exc:
                log.error("ask_command_provider_error", error=str(exc))
                await ctx.reply(
                    "⚠️ AI provider error. Try again in a moment.",
                    mention_author=False,
                )

    @commands.command(name="status", help="Show Nexus system status.")
    async def status(self, ctx: commands.Context) -> None:
        """
        Display the current health and configuration of the Nexus system.

        Shows:
        - Which providers are configured
        - Active agents and their channels
        - Current model in use
        """
        embed = discord.Embed(
            title="⚡ Nexus — System Status",
            color=discord.Color.blurple(),
        )

        # Provider info
        providers_text = ""
        for name in ["gemini", "groq", "openrouter"]:
            # We check if provider is registered by trying to get it
            try:
                registry.get(name)
                providers_text += f"✅ {name.capitalize()}\n"
            except Exception:
                providers_text += f"❌ {name.capitalize()} (not configured)\n"

        embed.add_field(
            name="🔌 LLM Providers",
            value=providers_text or "None configured",
            inline=True,
        )

        # Model info
        embed.add_field(
            name="🤖 Active Model",
            value=f"`{settings.default_model}`",
            inline=True,
        )

        # Agent-channel mapping
        agents_text = ""
        for agent, (display_name, _) in AGENT_DISPLAY.items():
            channels = router.get_channel_for_agent(agent)
            ch_list = ", ".join(f"`#{c}`" for c in channels) if channels else "commands only"
            agents_text += f"{display_name}: {ch_list}\n"

        embed.add_field(
            name="🗺️ Agent → Channel Map",
            value=agents_text,
            inline=False,
        )

        embed.set_footer(text=f"Environment: {settings.environment.value}")
        await ctx.send(embed=embed)

    @commands.command(name="agents", help="List all Nexus agents and what they do.")
    async def agents(self, ctx: commands.Context) -> None:
        """
        Show all agents, their channels, and their roles.
        """
        embed = discord.Embed(
            title="⚡ Nexus Agents",
            description="Type in any agent's channel to chat naturally, or use `!ask` from anywhere.",
            color=discord.Color.blurple(),
        )

        for agent, (display_name, description) in AGENT_DISPLAY.items():
            channels = router.get_channel_for_agent(agent)
            ch_list = " ".join(f"`#{c}`" for c in channels) if channels else "*mention only*"
            embed.add_field(
                name=display_name,
                value=f"{description}\nChannels: {ch_list}",
                inline=False,
            )

        await ctx.send(embed=embed)

    @commands.command(name="nexus", help="Quick info about the Nexus system.")
    async def nexus(self, ctx: commands.Context) -> None:
        """A quick intro to what Nexus is."""
        embed = discord.Embed(
            title="⚡ What is Nexus?",
            description=(
                "Nexus is your personal AI ecosystem — a multi-agent system "
                "where each channel is owned by a specialist AI agent.\n\n"
                "**Just talk naturally in any agent channel.**\n"
                "Use `!agents` to see who's in each channel.\n"
                "Use `!ask <question>` to reach Shikamaru from anywhere."
            ),
            color=discord.Color.blurple(),
        )
        await ctx.send(embed=embed)
    @commands.command(name="remember", help="Save something to Robin's long-term memory.")
    async def remember(self, ctx: commands.Context, *, text: str) -> None:
        """
        Save a piece of text to Robin's long-term semantic memory.

        Usage:
            !remember asyncpg uses $1 $2 not %s for parameterized queries
            !remember I prefer black formatter over autopep8
            !remember RAG = Retrieval Augmented Generation

        The saved memory will be automatically surfaced by Robin when relevant
        topics come up in future conversations. This is Layer 2 of the context.
        """
        store: MemoryStore | None = getattr(self.bot, "memory_store", None)
        if store is None:
            await ctx.reply(
                "⚠️ Memory is not available (DATABASE_URL not configured).",
                mention_author=False,
            )
            return

        async with ctx.typing():
            try:
                entry = await store.save(
                    content=text,
                    category=MemoryCategory.NOTE,
                    metadata={"saved_by": str(ctx.author.id), "channel": ctx.channel.name},
                )
                await ctx.reply(
                    f"📁 **Robin saved it.**\n> {text[:100]}{'...' if len(text) > 100 else ''}\n"
                    f"ID: `{str(entry.id)[:8]}...` | Category: `{entry.category.value}`",
                    mention_author=False,
                )
            except Exception as exc:
                log.error("remember_command_failed", error=str(exc))
                await ctx.reply("⚠️ Failed to save memory. Try again.", mention_author=False)

    @commands.command(name="memories", help="Show Robin's most recent memories.")
    async def memories(self, ctx: commands.Context, limit: int = 10) -> None:
        """
        Display the most recently saved memories.

        Usage:
            !memories       — shows last 10 memories
            !memories 5     — shows last 5 memories
        """
        store: MemoryStore | None = getattr(self.bot, "memory_store", None)
        if store is None:
            await ctx.reply(
                "⚠️ Memory is not available (DATABASE_URL not configured).",
                mention_author=False,
            )
            return

        async with ctx.typing():
            try:
                entries = await store.list_recent(limit=min(limit, 20))
                total = await store.count()

                if not entries:
                    await ctx.reply("📁 Robin has no memories yet. Use `!remember <text>` to save some!", mention_author=False)
                    return

                embed = discord.Embed(
                    title=f"📁 Robin's Memory Bank ({total} total)",
                    color=discord.Color.blurple(),
                )

                for entry in entries:
                    date_str = entry.created_at.strftime("%Y-%m-%d")
                    embed.add_field(
                        name=f"`{str(entry.id)[:8]}` | {entry.category.value} | {date_str}",
                        value=entry.content[:200],
                        inline=False,
                    )

                await ctx.send(embed=embed)

            except Exception as exc:
                log.error("memories_command_failed", error=str(exc))
                await ctx.reply("⚠️ Failed to fetch memories.", mention_author=False)


async def setup(bot: commands.Bot) -> None:
    """Cog entry point — called by bot.load_extension()."""
    await bot.add_cog(CommandsCog(bot))
