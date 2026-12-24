import pytest

import api.main as api_main
from core.ratelimit import RateLimiter


@pytest.fixture(autouse=True)
def _defaults_for_tests(monkeypatch):
    """Other tests should not trip the limiter or need an API key;
    tests that cover those behaviours install their own settings."""
    monkeypatch.setattr(api_main, "limiter", RateLimiter(100_000, 60.0))
    monkeypatch.setattr(api_main, "AUTH_OFF", True)
