from __future__ import annotations
import os
from typing import List, Dict, Tuple

_CHAT_SYSTEM = "You are a helpful, friendly AI assistant. Keep answers concise unless asked for detail."

def chat_tool(
    transcript: str,
    backend: str,
    model: str,
    chat_context: List[Dict[str, str]] | None = None,
) -> Tuple[str, str]:
    reply = _call_llm(transcript, backend, model, chat_context or [])
    return "General chat response", reply

def _build_messages(transcript, ctx):
    messages = [{"role": "system", "content": _CHAT_SYSTEM}]
    messages.extend(ctx[-10:])
    messages.append({"role": "user", "content": transcript})
    return messages

def _call_llm(transcript, backend, model, ctx):
    messages = _build_messages(transcript, ctx)
    if backend == "Ollama (local)":
        import requests
        resp = requests.post("http://localhost:11434/api/chat",
            json={"model": model, "messages": messages, "stream": False}, timeout=60)
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    elif backend == "Groq API":
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
        return client.chat.completions.create(model=model, messages=messages).choices[0].message.content
    elif backend == "OpenAI API":
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        return client.chat.completions.create(model=model or "gpt-4o-mini", messages=messages).choices[0].message.content
    raise RuntimeError(f"Unknown backend: {backend}")