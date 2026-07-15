"""
tests/unit/test_types.py — Tests for shared Pydantic type models.

WHAT WE'RE TESTING:
    - Models validate correctly on creation
    - Defaults are applied as expected
    - Invalid data is rejected
    - Serialization to/from dict works (needed for DB storage and API calls)
"""

import pytest
from pydantic import ValidationError


class TestMessage:
    def test_basic_message_creation(self):
        from core.types import Message, MessageRole

        msg = Message(role=MessageRole.USER, content="Hello")
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello"
        assert msg.metadata == {}
        assert msg.timestamp is not None  # auto-set

    def test_message_serializes_to_dict(self):
        """
        Pydantic models need to serialize to dict for:
        - Sending to LLM APIs (they expect dict/JSON)
        - Storing in the database
        """
        from core.types import Message, MessageRole

        msg = Message(role=MessageRole.ASSISTANT, content="I can help with that")
        d = msg.model_dump()  # Pydantic v2: model_dump() replaces .dict()

        assert d["role"] == "assistant"  # Enum serializes to its .value
        assert d["content"] == "I can help with that"

    def test_message_invalid_role_raises(self):
        from core.types import Message

        with pytest.raises(ValidationError):
            Message(role="invalid_role", content="test")  # type: ignore[arg-type]


class TestAgentContext:
    def test_request_id_auto_generated(self):
        """Each context should get a unique request_id without user providing it."""
        from core.types import AgentContext, AgentName

        ctx1 = AgentContext(
            user_id="u1", channel_id="c1", guild_id="g1", agent=AgentName.PLANNER
        )
        ctx2 = AgentContext(
            user_id="u1", channel_id="c1", guild_id="g1", agent=AgentName.PLANNER
        )
        assert ctx1.request_id != ctx2.request_id  # Must be unique

    def test_messages_default_empty(self):
        from core.types import AgentContext, AgentName

        ctx = AgentContext(
            user_id="u1", channel_id="c1", guild_id="g1", agent=AgentName.LEARNING
        )
        assert ctx.messages == []


class TestAgentResponse:
    def test_success_response(self):
        from core.types import AgentName, AgentResponse

        resp = AgentResponse(
            request_id="abc-123",
            agent=AgentName.PLANNER,
            content="Here's your plan for today...",
        )
        assert resp.success is True
        assert resp.error is None

    def test_error_response(self):
        from core.types import AgentName, AgentResponse

        resp = AgentResponse(
            request_id="abc-123",
            agent=AgentName.PLANNER,
            content="Sorry, I couldn't create a plan right now.",
            success=False,
            error="ProviderRateLimitError: Gemini 429",
        )
        assert resp.success is False
        assert "ProviderRateLimitError" in resp.error


class TestModelConfig:
    def test_temperature_clamped(self):
        """Temperature must be between 0.0 and 2.0."""
        from core.types import ModelConfig

        with pytest.raises(ValidationError):
            ModelConfig(model="gemini-1.5-flash", temperature=3.0)

        with pytest.raises(ValidationError):
            ModelConfig(model="gemini-1.5-flash", temperature=-0.1)

    def test_valid_config(self):
        from core.types import ModelConfig

        cfg = ModelConfig(model="gemini-1.5-flash", temperature=0.5, max_tokens=1024)
        assert cfg.model == "gemini-1.5-flash"
        assert cfg.json_mode is False  # default
