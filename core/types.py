"""
core/types.py — Shared Pydantic data models (the system's common language).

WHY SHARED TYPES MATTER:
    If the Discord bot uses dict for messages and the agent uses a different dict,
    they'll break each other in subtle ways. By defining shared models here,
    every component speaks the same language.

    Analogy: This is like defining a shared API contract. The bot, orchestrator,
    agents, and memory layer all import from here. Change a type here → the type
    checker (mypy/pyright) immediately tells you everywhere that breaks.

PYDANTIC MODELS VS DATACLASSES VS DICTS:
    - dict: No validation, no type safety, typos fail silently
    - dataclass: Type hints but no runtime validation
    - Pydantic BaseModel: Runtime validation + type hints + serialization to/from JSON

    For a system that talks to external APIs (Discord, LLMs, Supabase),
    runtime validation catches bad data before it causes mysterious bugs.
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ───────────────────────────────────────────────────────────────────

class AgentName(str, Enum):
    """
    All agents in the system.
    Using an Enum (instead of raw strings) means:
    - Typos are caught at development time, not runtime
    - IDE autocomplete works
    - Adding a new agent requires updating this file → no hidden additions
    """
    PLANNER = "planner"
    RESEARCH = "research"
    LEARNING = "learning"
    CODING = "coding"
    NEWS = "news"
    MEMORY = "memory"


class MessageRole(str, Enum):
    """
    Standard LLM conversation roles.
    Most providers (OpenAI, Gemini, Groq) use this same convention.
    """
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class MemoryCategory(str, Enum):
    """Categories for memory entries — controls how they're retrieved."""
    RESEARCH = "research"
    LEARNING = "learning"
    IDEA = "idea"
    MISTAKE = "mistake"
    BOOKMARK = "bookmark"
    NOTE = "note"
    CODE = "code"
    DECISION = "decision"


# ── Core Message Types ──────────────────────────────────────────────────────

class Message(BaseModel):
    """
    A single message in a conversation.

    This maps to the format most LLM providers expect:
    {"role": "user", "content": "What is RAG?"}

    The metadata field is a flexible dict for storing provider-specific
    extras (token counts, tool calls, etc.) without breaking the interface.
    """
    role: MessageRole
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ModelConfig(BaseModel):
    """
    Configuration for a single LLM call.

    WHY HAVE THIS AS A MODEL:
        Different agents need different settings. The Planner needs low
        temperature (deterministic). The Creative/Learning agent might
        want higher temperature. Passing this as a typed object (vs kwargs)
        means the provider adapter validates it before making the API call.
    """
    model: str
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(2048, gt=0, le=32768)
    system_prompt: str | None = None
    json_mode: bool = Field(
        False,
        description="Request structured JSON output from the model"
    )


# ── Agent Communication Types ───────────────────────────────────────────────

class AgentContext(BaseModel):
    """
    Everything an agent receives to process a request.

    DESIGN DECISION — why pass context instead of storing state in agents:
        Agents are STATELESS. They don't hold any data between calls.
        All context is passed IN, and the response is passed OUT.

        Benefits:
        - Agents can run in parallel without race conditions
        - Easy to test: just create an AgentContext and call agent.run()
        - Easy to debug: log the context and you see the full picture
        - Easy to scale: multiple instances of the same agent can run simultaneously
    """
    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique ID for this request — used for tracing and logging"
    )
    user_id: str = Field(description="Discord user ID who made the request")
    channel_id: str = Field(description="Discord channel where the response goes")
    guild_id: str = Field(description="Discord server (guild) ID")
    agent: AgentName
    messages: list[Message] = Field(
        default_factory=list,
        description="Conversation history for this session"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary extra data (command args, flags, etc.)"
    )


class AgentResponse(BaseModel):
    """
    Standardized response from every agent.

    Every agent returns this exact shape. The orchestrator and Discord bot
    only need to handle ONE response type, regardless of which agent ran.

    IMPORTANT: If success=False, content should still be a human-readable
    error message (not a traceback). The error field holds technical details.
    """
    request_id: str
    agent: AgentName
    content: str = Field(description="The response to send to the user")
    success: bool = True
    error: str | None = Field(
        None,
        description="Technical error message for logging — NOT shown to user"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int | None = Field(
        None,
        description="How long the agent took — stored in agent_runs table"
    )
    model_used: str | None = Field(
        None,
        description="Which model was used — for observability"
    )
    tokens_used: dict[str, int] | None = Field(
        None,
        description="Token counts: {'input': N, 'output': N}"
    )


# ── Orchestrator Types ──────────────────────────────────────────────────────

class Intent(BaseModel):
    """
    The result of classifying a user's message.

    Example: "/learn rag"
    → Intent(agent=AgentName.LEARNING, action="learn", subject="rag", confidence=0.95)
    """
    agent: AgentName
    action: str = Field(description="What to do, e.g. 'learn', 'research', 'plan'")
    subject: str = Field(description="What to do it with, e.g. 'rag', 'today', 'qwen-coder'")
    confidence: float = Field(ge=0.0, le=1.0)
    raw_input: str = Field(description="Original user message, unmodified")


class HealthStatus(BaseModel):
    """Response from the /health endpoint — used by Railway for health checks."""
    status: str = "ok"
    environment: str
    version: str = "0.1.0"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
