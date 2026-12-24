from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, get_pipeline, MAX_AUDIO_BYTES
from core import pipeline as pl
from core.pipeline import Pipeline


def tc(name, args):
    return NS(function=NS(name=name, arguments=args))


FILE_CALL = NS(content=None, tool_calls=[tc("create_file", '{"filename": "a.txt"}')])


def fake_client(replies):
    def create(**kwargs):
        return NS(choices=[NS(message=replies[kwargs["messages"][-1]["content"]])])

    return NS(chat=NS(completions=NS(create=create)))


@pytest.fixture
def api(monkeypatch):
    ran = []
    monkeypatch.setattr(
        pl,
        "run_calls",
        lambda calls, text, backend, model: (ran.append(1) or ("did it", "ok", None)),
    )
    state = {"transcript": "make a file", "error": None}
    monkeypatch.setattr(
        api_main,
        "transcribe_audio",
        lambda path, backend="Groq API": (state["transcript"], state["error"]),
    )
    pipeline = Pipeline(fake_client({"make a file": FILE_CALL}), "m")
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app), ran, state
    app.dependency_overrides.clear()


def post(client, name="cmd.wav", data=b"RIFFfake", session="s1"):
    return client.post(
        "/voice",
        data={"session_id": session},
        files={"audio": (name, data, "audio/wav")},
    )


def test_voice_goes_through_the_confirmation_gate(api):
    client, ran, _ = api
    r = post(client)
    body = r.json()
    assert r.status_code == 200
    assert body["transcript"] == "make a file"
    assert body["status"] == "needs_confirmation"
    assert ran == []
    done = client.post(
        "/confirm",
        json={"session_id": "s1", "pending_id": body["pending_id"], "approve": True},
    )
    assert done.status_code == 200 and ran == [1]


def test_unsupported_extension_rejected(api):
    client, _, _ = api
    assert post(client, name="evil.exe").status_code == 415


def test_oversized_audio_rejected(api):
    client, _, _ = api
    assert post(client, data=b"x" * (MAX_AUDIO_BYTES + 1)).status_code == 413


def test_empty_audio_rejected(api):
    client, _, _ = api
    assert post(client, data=b"").status_code == 422


def test_no_speech_rejected(api):
    client, _, state = api
    state["transcript"] = "   "
    assert post(client).status_code == 422


def test_stt_error_is_502_without_details(api):
    client, _, state = api
    state["error"] = "Invalid API Key sk-secret"
    r = post(client)
    assert r.status_code == 502
    assert "sk-secret" not in r.text


def test_bad_session_id_rejected(api):
    client, _, _ = api
    assert post(client, session="bad id!").status_code == 422
