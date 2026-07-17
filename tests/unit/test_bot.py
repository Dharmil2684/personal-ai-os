"""
tests/unit/test_bot.py — Unit tests for the bot layer.

TESTING STRATEGY FOR DISCORD BOTS:
    We can't test discord.py events without connecting to Discord.
    But we CAN test all our pure Python logic independently:
    - router.py: pure dict lookup — no Discord needed
    - personas.py: pure string lookup — no Discord needed
    - memory.py: async, but the channel.history() part can be mocked

    The pattern: test the LOGIC, mock the INFRASTRUCTURE.
    Discord is infrastructure. Our channel routing, persona selection,
    and token budgeting are logic.

WHAT WE DON'T TEST HERE:
    - Actual Discord connection
    - on_message events (needs a real or deeply mocked bot)
    - API calls (covered by test_providers.py)

    These are covered by integration tests (future work) or manual testing.

MOCKING DISCORD CHANNEL HISTORY:
    discord.Channel.history() is an async generator — you iterate it with
    `async for msg in channel.history(...)`.

    To mock an async generator:
    1. Create a mock object
    2. Set __aiter__ to return an iterator of fake messages
    3. Use AsyncMock where the actual call is async

    This is a common pattern when testing anything that uses async iterators.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from bot import personas, router
from bot.memory import get_working_memory, _estimate_tokens, HISTORY_TOKEN_BUDGET
from core.types import AgentName, MessageRole


# ── Router Tests ──────────────────────────────────────────────────────────────

class TestRouter:
    """Tests for channel-to-agent routing logic."""

    def test_coding_channel_routes_to_edward(self):
        assert router.get_agent_for_channel("coding") == AgentName.CODING

    def test_review_channel_routes_to_edward(self):
        assert router.get_agent_for_channel("review") == AgentName.CODING

    def test_architecture_channel_routes_to_edward(self):
        assert router.get_agent_for_channel("architecture") == AgentName.CODING

    def test_learning_channel_routes_to_korosensei(self):
        assert router.get_agent_for_channel("learning") == AgentName.LEARNING

    def test_revision_channel_routes_to_korosensei(self):
        assert router.get_agent_for_channel("revision") == AgentName.LEARNING

    def test_papers_channel_routes_to_senku(self):
        assert router.get_agent_for_channel("papers") == AgentName.RESEARCH

    def test_github_channel_routes_to_senku(self):
        assert router.get_agent_for_channel("github") == AgentName.RESEARCH

    def test_ai_news_channel_routes_to_morgans(self):
        assert router.get_agent_for_channel("ai-news") == AgentName.NEWS

    def test_journal_channel_routes_to_robin(self):
        assert router.get_agent_for_channel("journal") == AgentName.MEMORY

    def test_planner_channel_routes_to_shikamaru(self):
        assert router.get_agent_for_channel("planner") == AgentName.PLANNER

    def test_unknown_channel_returns_none(self):
        """Channels not in the map return None — bot should not respond."""
        assert router.get_agent_for_channel("general") is None
        assert router.get_agent_for_channel("random") is None
        assert router.get_agent_for_channel("") is None

    def test_channel_lookup_is_case_insensitive(self):
        """Channel names in Discord are always lowercase, but just in case."""
        assert router.get_agent_for_channel("CODING") == AgentName.CODING
        assert router.get_agent_for_channel("Coding") == AgentName.CODING

    def test_mention_in_agent_channel_uses_that_agent(self):
        """@mention in #coding → Edward, not Shikamaru."""
        assert router.get_agent_for_mention("coding") == AgentName.CODING

    def test_mention_outside_agent_channel_falls_back_to_shikamaru(self):
        """@mention in #general → Shikamaru (orchestrator)."""
        assert router.get_agent_for_mention("general") == AgentName.PLANNER

    def test_get_channels_for_agent_returns_all_channels(self):
        """Edward owns coding, review, architecture."""
        channels = router.get_channel_for_agent(AgentName.CODING)
        assert "coding" in channels
        assert "review" in channels
        assert "architecture" in channels

    def test_get_channels_for_agent_news(self):
        """Morgans owns exactly one channel: ai-news."""
        channels = router.get_channel_for_agent(AgentName.NEWS)
        assert channels == ["ai-news"]


# ── Persona Tests ─────────────────────────────────────────────────────────────

class TestPersonas:
    """Tests for agent persona system prompts."""

    def test_all_agents_have_personas(self):
        """Every AgentName must have a corresponding persona."""
        for agent in AgentName:
            prompt = personas.get_system_prompt(agent)
            assert isinstance(prompt, str)
            assert len(prompt) > 100  # must be a real prompt, not empty

    def test_shikamaru_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.PLANNER)
        assert "Shikamaru" in prompt
        assert "plan" in prompt.lower()

    def test_edward_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.CODING)
        assert "Edward" in prompt
        assert "code" in prompt.lower()

    def test_korosensei_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.LEARNING)
        assert "Korosensei" in prompt
        assert "teach" in prompt.lower() or "learn" in prompt.lower()

    def test_senku_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.RESEARCH)
        assert "Senku" in prompt

    def test_morgans_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.NEWS)
        assert "Morgans" in prompt
        assert "news" in prompt.lower() or "NEWS" in prompt

    def test_robin_persona_content(self):
        prompt = personas.get_system_prompt(AgentName.MEMORY)
        assert "Robin" in prompt

    def test_all_personas_are_stripped(self):
        """No leading/trailing whitespace — clean for LLM injection."""
        for agent in AgentName:
            prompt = personas.get_system_prompt(agent)
            assert prompt == prompt.strip()

    def test_all_agents_returned(self):
        """get_all_agents() covers every AgentName."""
        all_agents = personas.get_all_agents()
        for agent in AgentName:
            assert agent in all_agents


# ── Working Memory Tests ──────────────────────────────────────────────────────

class TestTokenEstimation:
    """Tests for the token estimation helper."""

    def test_empty_string_returns_one(self):
        """We never return 0 — that would cause division errors."""
        assert _estimate_tokens("") == 1

    def test_four_chars_is_one_token(self):
        assert _estimate_tokens("test") == 1  # 4 chars // 4 = 1

    def test_hundred_chars_is_twenty_five_tokens(self):
        assert _estimate_tokens("a" * 100) == 25

    def test_longer_text_scales_linearly(self):
        short = _estimate_tokens("hello world")
        long = _estimate_tokens("hello world " * 10)
        # Long text should have roughly 10x the tokens of short text
        assert long >= short * 8  # allow some rounding


class TestWorkingMemory:
    """
    Tests for the async get_working_memory function.

    We mock discord.TextChannel and discord.Message to avoid needing
    a real Discord connection. This is pure unit testing.
    """

    def _make_mock_message(
        self,
        content: str,
        is_bot: bool = False,
        display_name: str = "TestUser",
    ) -> MagicMock:
        """Helper: create a fake Discord message."""
        msg = MagicMock()
        msg.content = content
        msg.author = MagicMock()
        msg.author.bot = is_bot
        msg.author.display_name = display_name
        return msg

    def _make_mock_channel(self, messages: list) -> MagicMock:
        """
        Helper: create a fake Discord channel whose history() is an async generator.

        This is the key pattern for mocking async generators in discord.py:
        1. history() itself must be callable and return an async iterable
        2. We create an async generator function for this
        """
        channel = MagicMock()
        channel.name = "coding"

        # Create an async generator that yields our fake messages
        async def fake_history(**kwargs):
            for msg in messages:
                yield msg

        channel.history = fake_history
        return channel

    @pytest.mark.asyncio
    async def test_empty_channel_returns_empty_list(self):
        channel = self._make_mock_channel([])
        current = self._make_mock_message("hello")
        result = await get_working_memory(channel, current)
        assert result == []

    @pytest.mark.asyncio
    async def test_user_messages_get_user_role(self):
        messages = [self._make_mock_message("what is RAG?", is_bot=False)]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("follow up")
        result = await get_working_memory(channel, current)
        assert len(result) == 1
        assert result[0].role == MessageRole.USER

    @pytest.mark.asyncio
    async def test_bot_messages_get_assistant_role(self):
        messages = [self._make_mock_message("RAG is...", is_bot=True)]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("thanks")
        result = await get_working_memory(channel, current)
        assert len(result) == 1
        assert result[0].role == MessageRole.ASSISTANT

    @pytest.mark.asyncio
    async def test_user_content_prefixed_with_display_name(self):
        messages = [self._make_mock_message("hello world", is_bot=False, display_name="Dharmil")]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("next message")
        result = await get_working_memory(channel, current)
        # User messages should be prefixed with their display name
        assert "Dharmil" in result[0].content
        assert "hello world" in result[0].content

    @pytest.mark.asyncio
    async def test_empty_messages_are_skipped(self):
        messages = [
            self._make_mock_message(""),          # empty — should be skipped
            self._make_mock_message("   "),       # whitespace — should be skipped
            self._make_mock_message("real msg"),  # this should appear
        ]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("current")
        result = await get_working_memory(channel, current)
        # Only the real message should be included
        assert len(result) == 1
        assert "real msg" in result[0].content

    @pytest.mark.asyncio
    async def test_token_budget_limits_history(self):
        """Messages that would exceed the budget are dropped (oldest first)."""
        # Create messages that are each ~750 tokens (3000 chars)
        # Budget is 3000 tokens, so only ~4 messages fit
        big_content = "x" * (HISTORY_TOKEN_BUDGET * 4 // 2)  # way over budget
        messages = [self._make_mock_message(big_content) for _ in range(5)]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("current")
        result = await get_working_memory(channel, current)
        # Should NOT have all 5 messages (budget exceeded)
        assert len(result) < 5

    @pytest.mark.asyncio
    async def test_messages_returned_oldest_first(self):
        """Discord returns newest first; we reverse to get chronological order."""
        messages = [
            self._make_mock_message("third"),   # Discord returns newest first
            self._make_mock_message("second"),
            self._make_mock_message("first"),
        ]
        channel = self._make_mock_channel(messages)
        current = self._make_mock_message("current")
        result = await get_working_memory(channel, current)
        # After reverse, "first" should be at index 0
        assert "first" in result[0].content
        assert "third" in result[-1].content
