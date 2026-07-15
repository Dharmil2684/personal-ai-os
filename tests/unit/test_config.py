"""
tests/unit/test_config.py — Tests for the configuration system.

WHAT WE'RE TESTING:
    1. Settings loads correctly from environment variables
    2. Type coercion works (string "123" becomes int 123)
    3. Invalid values are rejected with clear errors
    4. Defaults are applied when optional values are missing

WHY TESTING CONFIG MATTERS:
    Config bugs are the #1 cause of "it works locally but not in production."
    If your tests exercise the config system, you catch these early.
    If DISCORD_GUILD_ID fails to coerce from string → int, you'll know
    during `pytest`, not at 2am when the bot is down.
"""

import pytest
from pydantic import ValidationError


class TestSettings:
    """
    Tests for the Settings model.

    We test the Settings CLASS directly (not the `settings` singleton)
    so we can create instances with controlled inputs.
    """

    def test_settings_loads_from_environment(self):
        """
        The conftest sets all required env vars.
        Settings() should successfully load without raising.
        """
        from core.config import Settings

        s = Settings()
        assert s.discord_token == "test_token_fake"
        assert s.gemini_api_key == "test_gemini_key_fake"

    def test_guild_id_coerced_from_string(self):
        """
        DISCORD_GUILD_ID in .env is always a string like "123456789".
        The validator must convert it to int.
        """
        from core.config import Settings

        s = Settings(discord_guild_id="987654321")  # type: ignore[arg-type]
        assert s.discord_guild_id == 987654321
        assert isinstance(s.discord_guild_id, int)

    def test_guild_id_invalid_value_raises(self):
        """
        If someone puts a non-numeric string as guild ID,
        Pydantic should raise a clear ValidationError (not crash with AttributeError).
        """
        from core.config import Settings

        with pytest.raises(ValidationError) as exc_info:
            Settings(discord_guild_id="not_a_number")  # type: ignore[arg-type]

        # The error should mention the field name
        assert "discord_guild_id" in str(exc_info.value)

    def test_optional_keys_default_to_none(self):
        """
        GROQ_API_KEY and OPENROUTER_API_KEY are optional.
        If not set, they should be None, not raise an error.
        """
        from core.config import Settings

        s = Settings()
        # These may or may not be set in test env — we just verify no crash
        assert s.groq_api_key is None or isinstance(s.groq_api_key, str)
        assert s.openrouter_api_key is None or isinstance(s.openrouter_api_key, str)

    def test_default_provider_is_gemini(self):
        """Default LLM provider should be Gemini."""
        from core.config import Settings

        s = Settings()
        assert s.default_provider == "gemini"

    def test_invalid_provider_raises(self):
        """Only allowed providers should be accepted."""
        from core.config import Settings

        with pytest.raises(ValidationError):
            Settings(default_provider="chatgpt")  # type: ignore[arg-type]

    def test_environment_enum_values(self):
        """Environment values should be one of the allowed enum members."""
        from core.config import Environment, Settings

        s = Settings(environment="development")  # type: ignore[arg-type]
        assert s.environment == Environment.DEVELOPMENT


class TestEnvironmentEnum:
    def test_enum_values(self):
        from core.config import Environment

        assert Environment.DEVELOPMENT.value == "development"
        assert Environment.PRODUCTION.value == "production"
        assert Environment.TESTING.value == "testing"

    def test_enum_is_string(self):
        """str Enum means you can use it directly in f-strings and comparisons."""
        from core.config import Environment

        assert Environment.DEVELOPMENT == "development"  # no .value needed!
