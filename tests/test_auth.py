from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, get_pipeline
from core.pipeline import Pipeline

HELLO = NS(content="Hello!", tool_calls=None)
BODY = {"session_id": "s1", "text": "hi"}


@pytest.fixture
def client(monkeypatch):
    fake = NS(
        chat=NS(completions=NS(create=lambda **k: NS(choices=[NS(message=HELLO)])))
    )
    pipeline = Pipeline(fake, "m")
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    monkeypatch.setattr(api_main, "AUTH_OFF", False)
    monkeypatch.setattr(api_main, "API_KEYS", {"secret-key-1", "secret-key-2"})
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_missing_key_is_401(client):
    assert client.post("/chat", json=BODY).status_code == 401


def test_wrong_key_is_401(client):
    assert (
        client.post("/chat", json=BODY, headers={"X-API-Key": "nope"}).status_code
        == 401
    )


def test_valid_keys_are_accepted(client):
    for key in ("secret-key-1", "secret-key-2"):
        assert (
            client.post("/chat", json=BODY, headers={"X-API-Key": key}).status_code
            == 200
        )


def test_confirm_and_voice_are_protected_too(client):
    confirm = {"session_id": "s1", "pending_id": "0" * 32, "approve": True}
    assert client.post("/confirm", json=confirm).status_code == 401
    r = client.post(
        "/voice",
        data={"session_id": "s1"},
        files={"audio": ("a.wav", b"RIFF", "audio/wav")},
    )
    assert r.status_code == 401


def test_health_stays_open_for_platform_health_checks(client):
    assert client.get("/health").status_code == 200


def test_no_keys_configured_fails_closed(client, monkeypatch):
    monkeypatch.setattr(api_main, "API_KEYS", set())
    r = client.post("/chat", json=BODY, headers={"X-API-Key": "anything"})
    assert r.status_code == 503


def test_auth_off_switch_is_explicit(client, monkeypatch):
    monkeypatch.setattr(api_main, "AUTH_OFF", True)
    assert client.post("/chat", json=BODY).status_code == 200
