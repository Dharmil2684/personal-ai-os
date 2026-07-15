"""
tests/conftest.py — Shared test fixtures and configuration.

WHY CONFTEST.PY EXISTS:
    pytest automatically loads this file before running any tests.
    You define "fixtures" here — reusable setup/teardown for tests.

    Instead of writing this in every test file:
        settings = Settings(discord_token="fake", ...)
    You define it once here as a fixture, and every test that needs it
    just declares it as a parameter.

HOW FIXTURES WORK:
    @pytest.fixture
    def my_thing():
        return SomeThing()

    def test_it(my_thing):  # pytest sees the name, injects the fixture
        assert my_thing.works()

    Fixtures can also have "scope":
    - scope="function"  → recreated for every test (default, safest)
    - scope="module"    → recreated once per test file
    - scope="session"   → created once for the entire test run
"""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def set_test_environment():
    """
    Set ENVIRONMENT=testing before any test runs.

    autouse=True means this fixture applies to ALL tests automatically.
    We don't want to accidentally connect to real services during tests.

    We also set dummy values for all required settings so that
    importing core.config doesn't fail in tests.
    """
    os.environ.setdefault("ENVIRONMENT", "testing")
    os.environ.setdefault("DISCORD_TOKEN", "test_token_fake")
    os.environ.setdefault("DISCORD_GUILD_ID", "123456789")
    os.environ.setdefault("GEMINI_API_KEY", "test_gemini_key_fake")
    os.environ.setdefault("SUPABASE_URL", "https://test.supabase.co")
    os.environ.setdefault("SUPABASE_ANON_KEY", "test_anon_key")
    os.environ.setdefault("SUPABASE_SERVICE_KEY", "test_service_key")
    os.environ.setdefault("DATABASE_URL", "postgresql://postgres:test@localhost:5432/test")
    yield
    # teardown happens here (nothing needed for env vars)
