from core.agent import plan_turn
from core.mock_llm import make_mock_client


def test_mock_answers_plain_text():
    out = plan_turn(make_mock_client(0), "mock", [{"role": "user", "content": "hello"}])
    assert out["type"] == "answer"


def test_mock_requests_a_valid_tool_call_for_files():
    out = plan_turn(
        make_mock_client(0), "mock", [{"role": "user", "content": "make a file"}]
    )
    assert out["type"] == "tool_calls"
    assert out["calls"][0]["tool"].name == "create_file"
    assert out["needs_confirm"] is True
