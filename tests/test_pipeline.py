from types import SimpleNamespace as NS

from core import pipeline as pl
from core.pipeline import Pipeline, MAX_CONTEXT


def tc(name, args):
    return NS(function=NS(name=name, arguments=args))


def client_for(replies):
    """replies: dict of user text -> assistant message."""

    def create(**kwargs):
        return NS(choices=[NS(message=replies[kwargs["messages"][-1]["content"]])])

    return NS(chat=NS(completions=NS(create=create)))


def make(monkeypatch, replies):
    ran = []
    monkeypatch.setattr(
        pl,
        "run_calls",
        lambda calls, text, backend, model: (ran.append(1) or ("did it", "ok", None)),
    )
    return Pipeline(client_for(replies), "m"), ran


FILE_CALL = NS(content=None, tool_calls=[tc("create_file", '{"filename": "a.txt"}')])
SUM_CALL = NS(content=None, tool_calls=[tc("summarize", '{"text": "hello"}')])


def test_answer_needs_no_tool(monkeypatch):
    p, ran = make(monkeypatch, {"hi": NS(content="Hello!", tool_calls=None)})
    out = p.handle_text("s1", "hi")
    assert out["status"] == "answered" and out["text"] == "Hello!"
    assert ran == []


def test_risky_call_is_held_until_confirmed(monkeypatch):
    p, ran = make(monkeypatch, {"make": FILE_CALL})
    out = p.handle_text("s1", "make")
    assert out["status"] == "needs_confirmation"
    assert ran == []  # nothing ran yet
    done = p.confirm("s1", out["pending_id"], True)
    assert done["status"] == "done" and ran == [1]


def test_confirmation_is_single_use(monkeypatch):
    p, ran = make(monkeypatch, {"make": FILE_CALL})
    pid = p.handle_text("s1", "make")["pending_id"]
    p.confirm("s1", pid, True)
    again = p.confirm("s1", pid, True)
    assert again["status"] == "error" and ran == [1]


def test_cancel_runs_nothing(monkeypatch):
    p, ran = make(monkeypatch, {"make": FILE_CALL})
    pid = p.handle_text("s1", "make")["pending_id"]
    assert p.confirm("s1", pid, False)["status"] == "cancelled"
    assert ran == []


def test_wrong_pending_id_rejected(monkeypatch):
    p, ran = make(monkeypatch, {"make": FILE_CALL})
    p.handle_text("s1", "make")
    assert p.confirm("s1", "guess", True)["status"] == "error"
    assert ran == []


def test_other_session_cannot_confirm(monkeypatch):
    p, ran = make(monkeypatch, {"make": FILE_CALL})
    pid = p.handle_text("alice", "make")["pending_id"]
    assert p.confirm("bob", pid, True)["status"] == "error"
    assert ran == []


def test_new_message_cancels_pending(monkeypatch):
    p, ran = make(
        monkeypatch, {"make": FILE_CALL, "hi": NS(content="Hello!", tool_calls=None)}
    )
    pid = p.handle_text("s1", "make")["pending_id"]
    p.handle_text("s1", "hi")
    assert p.confirm("s1", pid, True)["status"] == "error"
    assert ran == []


def test_safe_tool_runs_without_confirmation(monkeypatch):
    p, ran = make(monkeypatch, {"sum": SUM_CALL})
    out = p.handle_text("s1", "sum")
    assert out["status"] == "done" and ran == [1]


def test_invalid_call_is_blocked(monkeypatch):
    bad = NS(content=None, tool_calls=[tc("create_file", '{"filename": "../x.txt"}')])
    p, ran = make(monkeypatch, {"bad": bad})
    out = p.handle_text("s1", "bad")
    assert out["status"] == "blocked" and ran == []


def test_context_is_capped_and_per_session(monkeypatch):
    p, _ = make(monkeypatch, {"hi": NS(content="Hello!", tool_calls=None)})
    for _ in range(MAX_CONTEXT):
        p.handle_text("a", "hi")
    assert len(p.sessions["a"]["context"]) == MAX_CONTEXT
    p.handle_text("b", "hi")
    assert len(p.sessions["b"]["context"]) == 2
