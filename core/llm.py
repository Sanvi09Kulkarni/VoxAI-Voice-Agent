import os


def get_client(backend: str):
    """Build an API client for the chosen backend (both support function calling)."""
    if backend == "Groq API":
        from groq import Groq

        return Groq(api_key=os.getenv("GROQ_API_KEY", ""))
    if backend == "OpenAI API":
        from openai import OpenAI

        return OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
    raise ValueError(f"Function calling needs Groq or OpenAI, got: {backend}")
