import threading
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, get_pipeline
from core.pipeline import Pipeline, MAX_SESSIONS
from core.ratelimit import RateLimiter


# ── RateLimiter unit tests (fake clock) ───────────────────────────────────
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_limiter_blocks_after_max_calls_and_recovers():
    clock = Clock()
    rl = RateLimiter(3, 60.0, clock=clock)
    assert all(rl.allow("a")[0] for _ in range(3))
    ok, retry = rl.allow("a")
    assert not ok and 1 <= retry <= 60
    clock.t = 61.0
    assert rl.allow("a")[0]


def test_limiter_is_per_key():
    rl = RateLimiter(1, 60.0, clock=Clock())
    assert rl.allow("a")[0]
    assert not rl.allow("a")[0]
    assert rl.allow("b")[0]


# ── Session cap ───────────────────────────────────────────────────────────
def test_sessions_are_bounded_and_oldest_dropped():
    p = Pipeline(client=None, model="m")
    for i in range(MAX_SESSIONS + 5):
        p._session(f"s{i}")
    assert len(p.sessions) == MAX_SESSIONS
    assert "s0" not in p.sessions
    assert f"s{MAX_SESSIONS + 4}" in p.sessions


# ── API limits ────────────────────────────────────────────────────────────
HELLO = NS(content="Hello!", tool_calls=None)


@pytest.fixture
def client(monkeypatch):
    fake = NS(
        chat=NS(completions=NS(create=lambda **k: NS(choices=[NS(message=HELLO)])))
    )
    pipeline = Pipeline(fake, "m")
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(api_main, "limiter", RateLimiter(2, 60.0))
    body = {"session_id": "s1", "text": "hi"}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat", json=body).status_code == 200
    r = client.post("/chat", json=body)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1


def test_health_is_not_rate_limited(client, monkeypatch):
    monkeypatch.setattr(api_main, "limiter", RateLimiter(1, 60.0))
    for _ in range(5):
        assert client.get("/health").status_code == 200


def test_api_sheds_load_with_503_when_all_slots_busy(client, monkeypatch):
    busy = threading.BoundedSemaphore(1)
    busy.acquire()  # the only slot is taken
    monkeypatch.setattr(api_main, "_slots", busy)
    monkeypatch.setattr(api_main, "QUEUE_WAIT_SECS", 0.05)
    r = client.post("/chat", json={"session_id": "s1", "text": "hi"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "2"


def test_slot_is_released_after_a_failed_call(client, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(api_main, "_slots", slots)

    def boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(Pipeline, "handle_text", boom)
    assert (
        client.post("/chat", json={"session_id": "s1", "text": "hi"}).status_code == 502
    )
    assert slots.acquire(blocking=False)  # slot came back
