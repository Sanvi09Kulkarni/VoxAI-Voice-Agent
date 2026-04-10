"""
Tool Executor Module
Dispatches to the right tool based on intent_result and runs it.
"""

from __future__ import annotations
from typing import Tuple, Dict, Any, List

from tools.file_ops   import create_file_tool
from tools.code_gen   import generate_code_tool
from tools.summarizer import summarize_tool
from tools.chat       import chat_tool


def execute_intent(
    transcript: str,
    intent_result: Dict[str, Any],
    backend: str = "Ollama (local)",
    model: str = "llama3",
    chat_context: List[Dict[str, str]] | None = None,
) -> Tuple[str, str, str | None]:
    """
    Execute all detected intents in order.
    Returns (action_taken, result, error)
    """
    intents = intent_result.get("intents", ["general_chat"])
    params  = intent_result.get("params",  {})

    actions: List[str] = []
    results: List[str] = []
    error = None

    # write_code already creates the file, so drop duplicate create_file
    if "write_code" in intents and "create_file" in intents:
        intents = [i for i in intents if i != "create_file"]

    for intent in intents:
        try:
            if intent == "create_file":
                action, result = create_file_tool(params)
            elif intent == "write_code":
                action, result = generate_code_tool(transcript, params, backend, model)
            elif intent == "summarize":
                action, result = summarize_tool(transcript, params, backend, model)
            elif intent == "general_chat":
                action, result = chat_tool(transcript, backend, model, chat_context)
            else:
                action = f"Unknown intent: {intent}"
                result = "No tool matched this intent."

            actions.append(action)
            results.append(result)

        except Exception as exc:
            error = str(exc)
            actions.append(f"FAILED: {intent}")
            results.append(f"Error during {intent}: {exc}")

    action_taken     = " → ".join(actions) if actions else "No action"
    combined_result  = "\n\n---\n\n".join(results) if results else ""

    return action_taken, combined_result, error