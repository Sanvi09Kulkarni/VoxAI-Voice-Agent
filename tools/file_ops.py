from __future__ import annotations
from typing import Dict, Any, Tuple

from tools.safe_path import safe_path


def create_file_tool(params: Dict[str, Any]) -> Tuple[str, str]:
    filename = params.get("filename") or "new_file.txt"
    path = safe_path(filename)  # raises ValueError if outside output/
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return (
            f"Checked file: output/{path.name}",
            f"ℹ️ File `output/{path.name}` already exists.",
        )
    path.touch()
    return (
        f"Created file: output/{path.name}",
        f"✅ Empty file created at `output/{path.name}`.",
    )
