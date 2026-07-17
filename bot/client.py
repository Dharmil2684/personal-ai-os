"""
bot/client.py — The main NexusBot class.

DISCORD.PY ARCHITECTURE:
    commands.Bot is the central object. It:
    - Manages the WebSocket connection to Discord
    - Dispatches events (on_message, on_ready, etc.) to Cogs
    - Owns the command prefix and router
    - Handles reconnects automatically

INTENTS:
    Discord requires you to declare what events your bot wants to receive.
    This is a privacy/performance feature — bots that don't need member lists
    don't receive them, reducing Discord's server load.

    We need:
    - message_content: True   → Read the text of messages (CRITICAL)
    - members: True           → See who's in the server
    Both require enabling in the Discord Developer Portal (you already did this).

SETUP_HOOK vs ON_READY:
    setup_hook() — runs BEFORE the bot connects to Discord.
                   Use for async initialization: loading Cogs, DB connections, etc.
                   Runs once per startup.

    on_ready()  — fires when the bot has successfully logged in and
                   received guild/channel data from Discord.
                   Can fire MULTIPLE times (after reconnects).
                   DO NOT put one-time setup here.

    Rule of thumb: setup_hook() for setup, on_ready() for logging/notification.
"""

import discord
from discord.ext import commands

from core.config import settings
from core.logging import get_logger

log = get_logger("nexus_bot")


class NexusBot(commands.Bot):
    """
    The Nexus Discord bot.

    Inherits from commands.Bot which provides:
    - Command prefix routing (!ask, !status, etc.)
    - Cog management (load_extension, add_cog)
    - Event dispatching (on_message → Cogs)
    - WebSocket connection management
    """

    def __init__(self) -> None:
        # Intents declare which Discord events we want to receive.
        # Missing intents = missing events = silent failures.
        intents = discord.Intents.default()
        intents.message_content = True   # Needed to read message text
        intents.members = True           # Needed to see member info

        super().__init__(
            command_prefix="!",
            intents=intents,
            description="Nexus — Your personal AI ecosystem",
            # Remove the built-in !help command — we define our own
            help_command=None,
        )

    async def setup_hook(self) -> None:
        """
        Called once after __init__, before connecting to Discord.

        Load all Cogs here. Each load_extension() call:
        1. Imports the module at the given path
        2. Calls its setup(bot) function
        3. Registers the Cog with the bot

        If a Cog fails to load, the bot will raise and stop.
        This is intentional — better to crash clearly than to run silently broken.
        """
        cogs = [
            "bot.cogs.conversation",   # Natural channel-based chat
            "bot.cogs.commands",       # Prefix commands (!ask, !status, etc.)
        ]

        for cog in cogs:
            await self.load_extension(cog)
            log.info("cog_loaded", cog=cog)

        log.info("nexus_setup_complete", cogs_loaded=len(cogs))

    async def on_ready(self) -> None:
        """
        Fires when the bot has successfully connected to Discord.

        Note: This can fire multiple times if the bot reconnects.
        Don't put one-time initialization here — use setup_hook() for that.
        """
        log.info(
            "nexus_online",
            user=str(self.user),
            user_id=self.user.id,
            guilds=len(self.guilds),
            guild_names=[g.name for g in self.guilds],
        )

        # Set the bot's "Playing" status in Discord
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.watching,
                name="the knowledge flow ⚡",
            )
        )

        print(f"\n⚡ Nexus is online as {self.user}")
        print(f"   Connected to {len(self.guilds)} server(s)")
        print(f"   Model: {settings.default_model}")
        print(f"   Environment: {settings.environment.value}\n")

    async def on_error(self, event_method: str, *args, **kwargs) -> None:
        """
        Fires when an exception occurs in any event handler.

        We log it with context but don't crash — the bot stays running.
        Individual Cogs have their own try/except for user-facing errors.
        """
        log.exception("discord_event_error", event=event_method)

    async def on_command_error(
        self,
        ctx: commands.Context,
        error: commands.CommandError,
    ) -> None:
        """
        Fires when a command raises an unhandled exception or is misused.

        Common cases:
        - CommandNotFound: user typed !somethingthatdoesntexist
        - MissingRequiredArgument: !ask with no question
        """
        if isinstance(error, commands.CommandNotFound):
            # Silently ignore unknown commands — don't spam the channel
            return

        if isinstance(error, commands.MissingRequiredArgument):
            await ctx.send(
                f"⚠️ Missing argument: `{error.param.name}`\n"
                f"Usage: `!{ctx.command.name} {ctx.command.signature}`"
            )
            return

        # For anything else, log and send a generic error
        log.error("command_error", command=ctx.command, error=str(error))
        await ctx.send("⚠️ Something went wrong with that command.")
