from core import runner
from tools.registry import validate_call


def call(name, args):
    tool, parsed = validate_call(name, args)
    return {"tool": tool, "args": parsed}


def test_dispatch_create_file(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        runner, "create_file_tool", lambda p: (seen.update(p) or ("created", "ok"))
    )
    action, result, err = runner.run_calls(
        [call("create_file", {"filename": "a.txt"})], "t", "Groq API", "m"
    )
    assert seen["filename"] == "a.txt"
    assert err is None and "created" in action


def test_write_code_drops_duplicate_create_file(monkeypatch):
    ran = []
    monkeypatch.setattr(
        runner, "create_file_tool", lambda p: (ran.append("create") or ("a", "r"))
    )
    monkeypatch.setattr(
        runner, "generate_code_tool", lambda *a, **k: (ran.append("code") or ("a", "r"))
    )
    runner.run_calls(
        [
            call("create_file", {"filename": "x.py"}),
            call("write_code", {"description": "reverse a string", "filename": "x.py"}),
        ],
        "t",
        "Groq API",
        "m",
    )
    assert ran == ["code"]


def test_tool_error_is_captured_not_raised(monkeypatch):
    def boom(p):
        raise ValueError("Blocked path outside output/")

    monkeypatch.setattr(runner, "create_file_tool", boom)
    action, result, err = runner.run_calls(
        [call("create_file", {"filename": "a.txt"})], "t", "Groq API", "m"
    )
    assert "Blocked" in err
    assert action.startswith("FAILED")
