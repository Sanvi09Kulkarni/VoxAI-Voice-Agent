from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_pipeline
from core import pipeline as pl
from core.pipeline import Pipeline


def tc(name, args):
    return NS(function=NS(name=name, arguments=args))


FILE_CALL = NS(content=None, tool_calls=[tc("create_file", '{"filename": "a.txt"}')])
HELLO = NS(content="Hello!", tool_calls=None)


def fake_client(replies):
    def create(**kwargs):
        reply = replies[kwargs["messages"][-1]["content"]]
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=reply)])

    return NS(chat=NS(completions=NS(create=create)))


@pytest.fixture
def api(monkeypatch):
    ran = []
    monkeypatch.setattr(
        pl,
        "run_calls",
        lambda calls, text, backend, model: (ran.append(1) or ("did it", "ok", None)),
    )
    replies = {
        "hi": HELLO,
        "make a file": FILE_CALL,
        "boom": RuntimeError("secret internal detail"),
    }
    pipeline = Pipeline(fake_client(replies), "m")
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app), ran
    app.dependency_overrides.clear()


def test_health(api):
    client, _ = api
    assert client.get("/health").json()["status"] == "ok"


def test_chat_answer(api):
    client, ran = api
    r = client.post("/chat", json={"session_id": "s1", "text": "hi"})
    assert r.status_code == 200
    assert r.json()["status"] == "answered"
    assert ran == []


def test_risky_call_waits_for_confirm(api):
    client, ran = api
    r = client.post("/chat", json={"session_id": "s1", "text": "make a file"}).json()
    assert r["status"] == "needs_confirmation"
    assert ran == []
    done = client.post(
        "/confirm",
        json={"session_id": "s1", "pending_id": r["pending_id"], "approve": True},
    )
    assert done.status_code == 200 and done.json()["status"] == "done"
    assert ran == [1]


def test_confirm_with_unknown_id_is_404(api):
    client, ran = api
    r = client.post(
        "/confirm", json={"session_id": "s1", "pending_id": "0" * 32, "approve": True}
    )
    assert r.status_code == 404
    assert ran == []


def test_invalid_input_is_rejected(api):
    client, _ = api
    assert (
        client.post("/chat", json={"session_id": "bad id!", "text": "hi"}).status_code
        == 422
    )
    assert (
        client.post("/chat", json={"session_id": "s1", "text": "x" * 2001}).status_code
        == 422
    )
    assert (
        client.post("/chat", json={"session_id": "s1", "text": ""}).status_code == 422
    )


def test_provider_failure_is_502_without_leaking_details(api):
    client, _ = api
    r = client.post("/chat", json={"session_id": "s1", "text": "boom"})
    assert r.status_code == 502
    assert "secret internal detail" not in r.text
