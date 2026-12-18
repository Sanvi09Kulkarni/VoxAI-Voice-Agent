import pytest

from tools import safe_path as sp
from tools.file_ops import create_file_tool


def test_create_file_inside_output(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "OUTPUT_DIR", tmp_path.resolve())
    create_file_tool({"filename": "a.txt"})
    assert (tmp_path / "a.txt").exists()


def test_create_file_default_name(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "OUTPUT_DIR", tmp_path.resolve())
    create_file_tool({"filename": None})
    assert (tmp_path / "new_file.txt").exists()


def test_create_file_blocks_traversal(monkeypatch, tmp_path):
    monkeypatch.setattr(sp, "OUTPUT_DIR", tmp_path.resolve())
    with pytest.raises(ValueError):
        create_file_tool({"filename": "../evil.txt"})
    assert not (tmp_path.parent / "evil.txt").exists()
