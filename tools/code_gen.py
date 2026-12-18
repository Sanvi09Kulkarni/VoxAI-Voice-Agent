"""
Tool: Code Generation
Calls the LLM to generate code, then saves it to output/<filename>.
"""

from __future__ import annotations
import os
import re
from typing import Dict, Any, Tuple

from tools.safe_path import safe_path

_CODE_SYSTEM = """
You are an expert software engineer.
Generate ONLY clean, well-commented code — no explanations outside the code block.
The response must be a single code block (``` ... ```) and nothing else.
Include helpful inline comments so the code is easy to understand.
""".strip()


def generate_code_tool(
    transcript: str,
    params: Dict[str, Any],
    backend: str,
    model: str,
) -> Tuple[str, str]:
    filename = params.get("filename") or _infer_filename(params, transcript)
    language = params.get("language") or _infer_language(filename)
    description = params.get("description") or transcript

    prompt = (
        f"Write a {language} program/function for the following request:\n"
        f"{description}\n\n"
        f"Return ONLY the code, wrapped in a single ``` code block."
    )

    raw_code = _call_llm(prompt, backend, model)
    code = _extract_code(raw_code)

    fpath = safe_path(filename)  # raises ValueError if outside output/
    fpath.parent.mkdir(parents=True, exist_ok=True)
    fpath.write_text(code, encoding="utf-8")
    filename = fpath.name

    return (
        f"Generated {language} code → output/{filename}",
        f"✅ Code written to `output/{filename}`.\n\n```{language}\n{code}\n```",
    )


# ── LLM callers ───────────────────────────────────────────────────────────────


def _call_llm(prompt: str, backend: str, model: str) -> str:
    if backend == "Ollama (local)":
        return _ollama(prompt, model)
    elif backend == "Groq API":
        return _groq(prompt, model)
    elif backend == "OpenAI API":
        return _openai(prompt, model)
    raise RuntimeError(f"Unknown backend: {backend}")


def _ollama(prompt: str, model: str) -> str:
    import requests

    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _CODE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _groq(prompt: str, model: str) -> str:
    from groq import Groq

    client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
    comp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _CODE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return comp.choices[0].message.content


def _openai(prompt: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
    comp = client.chat.completions.create(
        model=model or "gpt-4o-mini",
        messages=[
            {"role": "system", "content": _CODE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return comp.choices[0].message.content


# ── Helpers ───────────────────────────────────────────────────────────────────


def _extract_code(raw: str) -> str:
    match = re.search(r"```(?:\w+)?\n?(.*?)```", raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw.strip()


def _infer_filename(params: Dict[str, Any], transcript: str) -> str:
    lang = (params.get("language") or "").lower()
    ext_map = {
        "python": "py",
        "javascript": "js",
        "typescript": "ts",
        "java": "java",
        "go": "go",
        "rust": "rs",
        "bash": "sh",
        "shell": "sh",
        "html": "html",
        "css": "css",
    }
    ext = ext_map.get(lang, "py")
    desc = params.get("description") or transcript
    slug = re.sub(r"[^a-z0-9]+", "_", desc.lower())[:30].strip("_")
    return f"{slug}.{ext}"


def _infer_language(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return {
        "py": "python",
        "js": "javascript",
        "ts": "typescript",
        "java": "java",
        "go": "go",
        "rs": "rust",
        "sh": "bash",
        "html": "html",
        "css": "css",
    }.get(ext, "python")
