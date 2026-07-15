"""
core/logging.py — Structured logging setup using structlog.

WHY STRUCTLOG OVER PYTHON'S BUILT-IN LOGGING:

    Standard library logging:
        logging.info("Agent planner took 450ms for user 123")
        # Output: 2024-01-01 12:00:00 INFO Agent planner took 450ms for user 123
        # Problem: That's a string. You can't filter by user_id or latency in production.

    structlog:
        log.info("agent_called", agent="planner", latency_ms=450, user_id="123")
        # Output (dev):  agent_called  [agent=planner latency_ms=450 user_id=123]
        # Output (prod): {"event":"agent_called","agent":"planner","latency_ms":450,...}
        # Now you can query: show me all logs where latency_ms > 1000

CONTEXT VARIABLES:
    structlog supports "bound loggers" — you bind extra fields once and they
    appear in every subsequent log call automatically.

    Example:
        log = get_logger("discord_bot").bind(user_id="123", request_id="abc")
        log.info("command_received", command="/learn")
        # → {"event":"command_received","user_id":"123","request_id":"abc","command":"/learn"}
        log.info("response_sent")
        # → {"event":"response_sent","user_id":"123","request_id":"abc"}
        # user_id and request_id appear automatically — you set them once!

DEV VS PROD:
    ENVIRONMENT=development → colored, human-readable console output
    ENVIRONMENT=production  → JSON output (for Railway logs / log aggregators)
    Same code, different renderer. No changes needed when deploying.
"""

import logging
import sys

import structlog

from core.config import Environment, LogLevel, settings


def setup_logging() -> None:
    """
    Call this ONCE at application startup (in bot.py and gateway.py).

    After this runs, every component that calls `get_logger()` will produce
    structured logs in the right format for the current environment.
    """

    # Processors run in order on every log call.
    # Think of them as a pipeline: each one receives the log event and
    # can add, modify, or format it before passing it to the next.
    shared_processors: list[structlog.types.Processor] = [
        # Merges context variables bound with structlog.contextvars.bind_contextvars()
        # This is how we propagate request_id across async calls automatically
        structlog.contextvars.merge_contextvars,

        # Adds the logger name (the string passed to get_logger())
        structlog.stdlib.add_logger_name,

        # Adds the log level ("info", "warning", etc.)
        structlog.stdlib.add_log_level,

        # Adds ISO 8601 timestamp: "2024-01-01T12:00:00.000Z"
        structlog.processors.TimeStamper(fmt="iso"),

        # Renders exception tracebacks properly in structured format
        structlog.processors.StackInfoRenderer(),
    ]

    if settings.environment == Environment.DEVELOPMENT:
        # Human-friendly colored output for local development
        # Makes debugging much easier — you can read it at a glance
        processors = [
            *shared_processors,
            structlog.dev.ConsoleRenderer(colors=True),
        ]
    else:
        # JSON output for production
        # Railway, Datadog, Loki, etc. can all parse and index this
        processors = [
            *shared_processors,
            structlog.processors.ExceptionRenderer(),  # formats exceptions as dicts
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        # make_filtering_bound_logger applies the log level filter efficiently
        # at the bound logger level, before any processors run
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.value)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        # Cache the logger after first use — big performance win in hot paths
        cache_logger_on_first_use=True,
    )

    # Route Python's standard logging (used by discord.py, asyncpg, etc.)
    # through structlog so everything appears in the same format
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.value),
    )

    # Suppress noisy loggers that don't add value
    logging.getLogger("discord").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)


def get_logger(component: str) -> structlog.BoundLogger:
    """
    Get a structured logger bound to a component name.

    Usage:
        from core.logging import get_logger
        log = get_logger("planner_agent")
        log.info("plan_created", user_id="123", items=5)
        log.error("plan_failed", error=str(e), user_id="123")

    The component name appears in every log line, letting you filter
    logs by component in production dashboards.
    """
    return structlog.get_logger(component)
