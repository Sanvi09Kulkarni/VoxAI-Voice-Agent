"""
Runs tool calls that plan_turn already validated.
"""

from typing import Any, Dict, List, Optional, Tuple

from tools.file_ops import create_file_tool
from tools.code_gen import generate_code_tool
from tools.summarizer import summarize_tool


def run_calls(
    calls: List[Dict[str, Any]],
    transcript: str,
    backend: str,
    model: str,
) -> Tuple[str, str, Optional[str]]:
    """Returns (action_taken, result, error)."""
    names = [c["tool"].name for c in calls]
    # write_code already creates the file, so drop a duplicate create_file
    if "write_code" in names:
        calls = [c for c in calls if c["tool"].name != "create_file"]

    actions: List[str] = []
    results: List[str] = []
    error = None

    for c in calls:
        name, a = c["tool"].name, c["args"]
        try:
            if name == "create_file":
                action, result = create_file_tool({"filename": a.filename})
            elif name == "write_code":
                params = {
                    "filename": a.filename,
                    "language": a.language,
                    "description": a.description,
                }
                action, result = generate_code_tool(transcript, params, backend, model)
            elif name == "summarize":
                action, result = summarize_tool(
                    transcript, {"description": a.text}, backend, model
                )
            else:
                action, result = f"Unknown tool: {name}", "Not executed."
            actions.append(action)
            results.append(result)
        except Exception as exc:
            error = str(exc)
            actions.append(f"FAILED: {name}")
            results.append(f"Error during {name}: {exc}")

    action_taken = " → ".join(actions) if actions else "No action"
    return action_taken, "\n\n---\n\n".join(results), error
