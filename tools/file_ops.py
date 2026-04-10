from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, Any, Tuple

OUTPUT_DIR = Path("output")

def create_file_tool(params: Dict[str, Any]) -> Tuple[str, str]:
    filename = os.path.basename(params.get("filename") or "new_file.txt")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    if path.exists():
        return f"Checked file: output/{filename}", f"ℹ️ File `output/{filename}` already exists."
    path.touch()
    return f"Created file: output/{filename}", f"✅ Empty file created at `output/{filename}`."