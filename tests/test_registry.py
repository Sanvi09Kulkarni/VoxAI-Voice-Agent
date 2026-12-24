import pytest
from pydantic import ValidationError

from tools.registry import validate_call, tool_specs


def test_valid_call():
    tool, args = validate_call("create_file", {"filename": "a.txt"})
    assert args.filename == "a.txt"
    assert tool.risky


def test_bad_filename_rejected():
    with pytest.raises(ValidationError):
        validate_call("create_file", {"filename": "../x.txt"})


def test_unknown_tool_rejected():
    with pytest.raises(ValueError):
        validate_call("delete_everything", {})


def test_specs_list_all_tools():
    names = {s["function"]["name"] for s in tool_specs()}
    assert names == {"create_file", "write_code", "summarize"}
