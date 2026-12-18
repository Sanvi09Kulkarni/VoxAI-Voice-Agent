from __future__ import annotations
import os
from typing import Dict, Any, Tuple

from tools.safe_path import safe_path

_SYS = "You are a concise summarizer. Summarize in 3-5 bullet points. Be factual."


def summarize_tool(transcript, params, backend, model) -> Tuple[str, str]:
    content = params.get("description") or transcript
    summary = _call_llm(content, backend, model)
    filename = params.get("filename")
    saved_msg = ""
    saved_to = ""
    if filename:
        try:
            path = safe_path(filename)  # raises ValueError if outside output/
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(summary, encoding="utf-8")
            saved_msg = f"\n\n📁 Saved to `output/{path.name}`."
            saved_to = f" → output/{path.name}"
        except ValueError:
            saved_msg = "\n\n⚠️ Summary not saved: invalid filename."
    action = "Summarized text" + saved_to
    return action, f"📝 **Summary**\n\n{summary}{saved_msg}"


def _call_llm(content, backend, model):
    prompt = f"Summarize the following:\n\n{content}"
    msgs = [{"role": "system", "content": _SYS}, {"role": "user", "content": prompt}]
    if backend == "Ollama (local)":
        import requests

        resp = requests.post(
            "http://localhost:11434/api/chat",
            json={"model": model, "messages": msgs, "stream": False},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    elif backend == "Groq API":
        from groq import Groq

        return (
            Groq(api_key=os.getenv("GROQ_API_KEY", ""))
            .chat.completions.create(model=model, messages=msgs)
            .choices[0]
            .message.content
        )
    elif backend == "OpenAI API":
        from openai import OpenAI

        return (
            OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
            .chat.completions.create(model=model or "gpt-4o-mini", messages=msgs)
            .choices[0]
            .message.content
        )
    raise RuntimeError(f"Unknown backend: {backend}")
