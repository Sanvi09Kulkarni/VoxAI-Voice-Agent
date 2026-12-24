from types import SimpleNamespace as NS

from core.agent import plan_turn, MAX_CALLS

MSGS = [{"role": "user", "content": "x"}]


def fake_client(message):
    resp = NS(choices=[NS(message=message)])
    return NS(chat=NS(completions=NS(create=lambda **kwargs: resp)))


def tc(name, args):
    return NS(function=NS(name=name, arguments=args))


def test_plain_answer():
    out = plan_turn(fake_client(NS(content="Hi!", tool_calls=None)), "m", MSGS)
    assert out == {"type": "answer", "text": "Hi!"}


def test_valid_tool_call_needs_confirm():
    msg = NS(content=None, tool_calls=[tc("create_file", '{"filename": "a.txt"}')])
    out = plan_turn(fake_client(msg), "m", MSGS)
    assert out["type"] == "tool_calls"
    assert len(out["calls"]) == 1
    assert out["needs_confirm"] is True


def test_safe_tool_needs_no_confirm():
    msg = NS(content=None, tool_calls=[tc("summarize", '{"text": "hello world"}')])
    out = plan_turn(fake_client(msg), "m", MSGS)
    assert out["needs_confirm"] is False


def test_traversal_filename_rejected():
    msg = NS(content=None, tool_calls=[tc("create_file", '{"filename": "../x.txt"}')])
    out = plan_turn(fake_client(msg), "m", MSGS)
    assert out["calls"] == []
    assert len(out["rejected"]) == 1


def test_unknown_tool_rejected():
    msg = NS(content=None, tool_calls=[tc("delete_everything", "{}")])
    out = plan_turn(fake_client(msg), "m", MSGS)
    assert out["calls"] == [] and len(out["rejected"]) == 1


def test_bad_json_rejected():
    msg = NS(content=None, tool_calls=[tc("create_file", "not json")])
    out = plan_turn(fake_client(msg), "m", MSGS)
    assert out["calls"] == [] and len(out["rejected"]) == 1


def test_call_cap():
    many = [tc("summarize", '{"text": "t"}') for _ in range(10)]
    out = plan_turn(fake_client(NS(content=None, tool_calls=many)), "m", MSGS)
    assert len(out["calls"]) == MAX_CALLS
