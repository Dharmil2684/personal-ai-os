"""
core/exceptions.py — Typed exception hierarchy for the entire system.

WHY A HIERARCHY INSTEAD OF JUST `Exception`:

    # Bad — tells you nothing, catches everything accidentally:
    raise Exception("provider failed")
    except Exception: ...  # This would also catch bugs in YOUR code!

    # Good — precise, catchable at the right level:
    raise ProviderRateLimitError("Gemini 429", details={"retry_after": 60})
    except ProviderRateLimitError as e:
        # We know EXACTLY what happened. We can retry intelligently.
        await asyncio.sleep(e.details["retry_after"])

TREE STRUCTURE:
    PersonalAIOSError          ← catch-all for "our system failed"
    ├── ProviderError           ← catch-all for "LLM API failed"
    │   ├── ProviderRateLimitError
    │   ├── ProviderAuthError
    │   └── ProviderUnavailableError
    ├── AgentError              ← catch-all for "agent logic failed"
    │   ├── AgentTimeoutError
    │   └── AgentNotFoundError
    ├── MemoryError             ← catch-all for "memory ops failed"
    │   ├── MemoryWriteError
    │   └── MemoryReadError
    ├── ConfigError             ← startup config is wrong
    └── IntentError             ← couldn't understand what user wanted
"""

from typing import Any


class PersonalAIOSError(Exception):
    """
    Base exception for the entire Personal AI OS system.

    All custom exceptions inherit from this, which means you can
    catch ALL system errors with `except PersonalAIOSError`.
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.message!r}, details={self.details})"


# ── Provider Exceptions ─────────────────────────────────────────────────────

class ProviderError(PersonalAIOSError):
    """
    An LLM provider call failed.
    Catch this when you don't need to distinguish the failure reason.
    Catch sub-classes when you need to handle specific cases.
    """


class ProviderRateLimitError(ProviderError):
    """
    Hit the provider's rate limit (HTTP 429).
    The caller should wait and retry.
    details may include: {"retry_after": int, "provider": str}
    """


class ProviderAuthError(ProviderError):
    """
    Authentication with the provider failed (HTTP 401/403).
    This means your API key is wrong, expired, or lacks permissions.
    Retrying will NOT help. This needs human intervention.
    """


class ProviderUnavailableError(ProviderError):
    """
    Provider is unreachable or returned an unexpected error (5xx).
    May be a transient outage — caller can try another provider.
    """


class ProviderResponseError(ProviderError):
    """
    Provider returned a response we couldn't parse or use.
    e.g. structured output validation failed.
    """


# ── Agent Exceptions ────────────────────────────────────────────────────────

class AgentError(PersonalAIOSError):
    """An agent failed to process the request."""


class AgentTimeoutError(AgentError):
    """
    Agent did not respond within the configured timeout.
    details may include: {"agent": str, "timeout_seconds": int}
    """


class AgentNotFoundError(AgentError):
    """
    A non-existent agent was requested.
    details may include: {"requested_agent": str, "available_agents": list}
    """


# ── Memory Exceptions ───────────────────────────────────────────────────────

class MemoryError(PersonalAIOSError):
    """A memory layer operation failed."""


class MemoryWriteError(MemoryError):
    """Failed to persist data to memory (DB write, embedding storage, etc.)."""


class MemoryReadError(MemoryError):
    """Failed to retrieve data from memory (DB read, vector search, etc.)."""


# ── Config & Intent Exceptions ──────────────────────────────────────────────

class ConfigError(PersonalAIOSError):
    """
    Application configuration is invalid or missing required values.
    This should only be raised at startup, never during normal operation.
    """


class IntentError(PersonalAIOSError):
    """
    The orchestrator could not determine what the user wanted.
    details may include: {"raw_input": str, "confidence": float}
    """
