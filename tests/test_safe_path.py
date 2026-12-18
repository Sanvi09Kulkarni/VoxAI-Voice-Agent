import pytest
from tools.safe_path import safe_path, OUTPUT_DIR


def test_normal_name_ok():
    assert safe_path("notes.txt").parent == OUTPUT_DIR


@pytest.mark.parametrize(
    "bad",
    [
        "../secret.txt",
        "../../etc/passwd",
        "/etc/passwd",
        "sub/../../x.txt",
    ],
)
def test_blocked(bad):
    with pytest.raises(ValueError):
        safe_path(bad)
