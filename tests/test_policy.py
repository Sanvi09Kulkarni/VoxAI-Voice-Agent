from core.policy import needs_confirm


def test_risky_needs_confirm():
    assert needs_confirm(["create_file"])
    assert needs_confirm(["general_chat", "write_code"])


def test_safe_no_confirm():
    assert not needs_confirm(["general_chat"])
    assert not needs_confirm(["summarize"])
