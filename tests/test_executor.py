from core import executor


def _fake(name, calls):
    def f(*a, **k):
        calls.append(name)
        return (name, "ok")

    return f


def test_intents_capped(monkeypatch):
    calls = []
    for fn, name in [
        ("create_file_tool", "create_file"),
        ("generate_code_tool", "write_code"),
        ("summarize_tool", "summarize"),
        ("chat_tool", "general_chat"),
    ]:
        monkeypatch.setattr(executor, fn, _fake(name, calls))
    executor.execute_intent(
        "x",
        {
            "intents": ["create_file", "write_code", "summarize", "general_chat"],
            "params": {},
        },
    )
    assert "general_chat" not in calls
    assert len(calls) <= 3


def test_bad_filename_dropped(monkeypatch):
    seen = {}

    def fake_create(params):
        seen.update(params)
        return ("a", "r")

    monkeypatch.setattr(executor, "create_file_tool", fake_create)
    executor.execute_intent(
        "x", {"intents": ["create_file"], "params": {"filename": "../../evil.txt"}}
    )
    assert seen.get("filename") is None
