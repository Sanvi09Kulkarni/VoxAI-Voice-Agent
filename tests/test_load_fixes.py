import threading
import time
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app, get_pipeline
from core import pipeline as pl
from core.pipeline import Pipeline
from tools.registry import TOOLS


def tc(name, args):
    return NS(function=NS(name=name, arguments=args))


FILE_CALL = NS(content=None, tool_calls=[tc("create_file", '{"filename": "a.txt"}')])
CODE_CALL = NS(
    content=None, tool_calls=[tc("write_code", '{"description": "reverse a string"}')]
)


def make_client(replies):
    def create(**kwargs):
        return NS(choices=[NS(message=replies[kwargs["messages"][-1]["content"]])])

    return NS(chat=NS(completions=NS(create=create)))


def test_registry_marks_tools_that_call_the_llm():
    assert TOOLS["create_file"].uses_llm is False
    assert TOOLS["write_code"].uses_llm is True
    assert TOOLS["summarize"].uses_llm is True


def test_get_pipeline_builds_exactly_one_instance_under_concurrency(monkeypatch):
    built = []

    def slow_builder():
        time.sleep(0.05)  # widen the race window
        built.append(1)
        return object()

    monkeypatch.setattr(api_main, "_pipeline", None)
    monkeypatch.setattr(api_main, "_build_pipeline", slow_builder)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(api_main.get_pipeline()))
        for _ in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
    assert len({id(r) for r in results}) == 1


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(pl, "run_calls", lambda *a, **k: ("did it", "ok", None))
    pipeline = Pipeline(make_client({"make": FILE_CALL, "code": CODE_CALL}), "m")
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_confirm_for_a_non_llm_tool_does_not_wait_for_a_slot(client, monkeypatch):
    pid = client.post("/chat", json={"session_id": "s1", "text": "make"}).json()[
        "pending_id"
    ]
    busy = threading.BoundedSemaphore(1)
    busy.acquire()  # every LLM slot is now taken
    monkeypatch.setattr(api_main, "_slots", busy)
    monkeypatch.setattr(api_main, "QUEUE_WAIT_SECS", 0.05)
    r = client.post(
        "/confirm", json={"session_id": "s1", "pending_id": pid, "approve": True}
    )
    assert r.status_code == 200 and r.json()["status"] == "done"


def test_confirm_for_an_llm_tool_does_wait_for_a_slot(client, monkeypatch):
    pid = client.post("/chat", json={"session_id": "s2", "text": "code"}).json()[
        "pending_id"
    ]
    busy = threading.BoundedSemaphore(1)
    busy.acquire()
    monkeypatch.setattr(api_main, "_slots", busy)
    monkeypatch.setattr(api_main, "QUEUE_WAIT_SECS", 0.05)
    r = client.post(
        "/confirm", json={"session_id": "s2", "pending_id": pid, "approve": True}
    )
    assert r.status_code == 503


def test_inflight_cap_sheds_immediately_but_not_health(client, monkeypatch):
    monkeypatch.setattr(api_main, "MAX_INFLIGHT", 0)
    assert (
        client.post("/chat", json={"session_id": "s1", "text": "make"}).status_code
        == 503
    )
    assert client.get("/health").status_code == 200
