from __future__ import annotations
import os
from typing import Tuple

# Cache the model so it only loads once per session
_whisper_model = None

def _get_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _whisper_model

def transcribe_audio(audio_path: str, backend: str = "faster-whisper (local)") -> Tuple[str, str | None]:
    try:
        if backend == "faster-whisper (local)":
            model = _get_model()
            segments, _ = model.transcribe(audio_path, beam_size=1)  # beam_size=1 is faster
            return " ".join(s.text.strip() for s in segments).strip(), None
        elif backend == "Groq API":
            from groq import Groq
            key = os.getenv("GROQ_API_KEY", "")
            if not key:
                return "", "GROQ_API_KEY not set."
            client = Groq(api_key=key)
            with open(audio_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    file=(os.path.basename(audio_path), f.read()),
                    model="whisper-large-v3", response_format="text")
            return str(result).strip(), None
        elif backend == "OpenAI Whisper API":
            from openai import OpenAI
            key = os.getenv("OPENAI_API_KEY", "")
            if not key:
                return "", "OPENAI_API_KEY not set."
            with open(audio_path, "rb") as f:
                result = OpenAI(api_key=key).audio.transcriptions.create(model="whisper-1", file=f)
            return result.text.strip(), None
        return "", f"Unknown STT backend: {backend}"
    except Exception as e:
        return "", str(e)