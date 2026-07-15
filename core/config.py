"""
core/config.py — Centralized configuration using Pydantic Settings.

WHY THIS EXISTS:
    Every environment variable the system needs is defined here.
    No `os.getenv()` calls anywhere else in the codebase.

    Benefits:
    - Type safety: DISCORD_GUILD_ID comes in as "12345" (str), goes out as int
    - Validation: startup fails immediately with a clear error if a variable is missing
    - Documentation: every variable has a description
    - IDE support: full autocomplete on `settings.discord_token`

HOW IT WORKS:
    Pydantic Settings reads from (in priority order):
    1. Actual environment variables (highest priority — used in production/Railway)
    2. .env file (used locally)
    3. Default values defined in the class (lowest priority)

    This means in production you just set env vars on Railway.
    Locally you use a .env file. Same code, different sources.
"""

from enum import Enum
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Deployment environment. Controls logging format, debug mode, etc."""
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TESTING = "testing"


class LogLevel(str, Enum):
    """Standard Python log levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Settings(BaseSettings):
    """
    Single source of truth for all application configuration.

    Usage:
        from core.config import settings
        print(settings.discord_token)
        print(settings.gemini_api_key)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # DISCORD_TOKEN and discord_token both work
        extra="ignore",         # Don't error if .env has extra variables
    )

    # ── Application ────────────────────────────────────────────────────────
    app_name: str = Field("Personal AI OS", description="Human-readable app name")
    environment: Environment = Field(
        Environment.DEVELOPMENT, description="Deployment environment"
    )
    log_level: LogLevel = Field(LogLevel.INFO, description="Minimum log level to output")
    debug: bool = Field(False, description="Enable extra debug output")

    # ── Discord ────────────────────────────────────────────────────────────
    discord_token: str = Field(..., description="Discord bot token from developer portal")
    discord_guild_id: int = Field(
        ..., description="Your Discord server (guild) ID — enable Developer Mode to copy it"
    )

    # ── LLM Providers ──────────────────────────────────────────────────────
    # Only gemini_api_key is required. Others are optional — the system
    # degrades gracefully if they're not set.
    gemini_api_key: str = Field(..., description="Google AI Studio API key")
    groq_api_key: str | None = Field(None, description="Groq API key (optional)")
    openrouter_api_key: str | None = Field(None, description="OpenRouter API key (optional)")
    ollama_base_url: str | None = Field(
        None, description="Ollama base URL if running locally, e.g. http://localhost:11434"
    )

    # ── Model Selection ────────────────────────────────────────────────────
    # These are defaults. Individual agents can override per-request.
    default_provider: str = Field("gemini", description="Which LLM provider to use by default")
    default_model: str = Field(
        "gemini-2.0-flash",
        description="Default model — 2.0 Flash is fast, free and supports long context",
    )
    embedding_model: str = Field(
        "models/text-embedding-004",
        description="Gemini embedding model. 768 dimensions, best free option.",
    )

    # ── Supabase / Database ────────────────────────────────────────────────
    supabase_url: str = Field(..., description="Supabase project URL from project settings")
    supabase_anon_key: str = Field(
        ..., description="Supabase anon/public key (safe for client-side use)"
    )
    supabase_service_key: str = Field(
        ...,
        description=(
            "Supabase service role key — bypasses Row Level Security. "
            "NEVER expose this to clients."
        ),
    )
    database_url: str = Field(
        ...,
        description=(
            "Direct PostgreSQL connection string. "
            "Format: postgresql://user:pass@host:port/db"
        ),
    )

    # ── Orchestrator ───────────────────────────────────────────────────────
    orchestrator_url: str = Field(
        "http://localhost:8000",
        description="Base URL of the FastAPI orchestrator service",
    )
    request_timeout_seconds: int = Field(
        30, description="How long to wait for an agent response before timing out"
    )

    # ── Validators ─────────────────────────────────────────────────────────

    @field_validator("discord_guild_id", mode="before")
    @classmethod
    def coerce_guild_id(cls, v: str | int) -> int:
        """
        Discord IDs are 'snowflakes' — large integers.
        In .env files they're stored as strings, so we convert explicitly.
        """
        try:
            return int(v)
        except (ValueError, TypeError):
            raise ValueError(f"discord_guild_id must be an integer, got: {v!r}")

    @field_validator("default_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"gemini", "groq", "openrouter", "ollama"}
        if v not in allowed:
            raise ValueError(f"default_provider must be one of {allowed}, got: {v!r}")
        return v


# ── Singleton ───────────────────────────────────────────────────────────────
# Import this object everywhere. Do NOT instantiate Settings() directly elsewhere.
# This ensures the .env file is read exactly once at startup.
settings = Settings()
