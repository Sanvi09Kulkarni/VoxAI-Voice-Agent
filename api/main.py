"""
HTTP API around the pipeline.

  uvicorn api.main:app --reload
  open http://127.0.0.1:8000/docs
"""

import hmac
import logging
import os
import tempfile
import threading
from typing import Optional
from contextlib import asynccontextmanager, contextmanager, nullcontext

import anyio.to_thread
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Security,
    UploadFile,
)
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core import config
from core.llm import get_client
from core.pipeline import Pipeline
from core.ratelimit import RateLimiter
from core.stt import transcribe_audio

log = logging.getLogger("voxagent.api")

SESSION_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"
MAX_AUDIO_BYTES = 10 * 1024 * 1024
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".m4a", ".webm"}

# Limits (override with environment variables)
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
MAX_CONCURRENT_LLM = int(os.getenv("MAX_CONCURRENT_LLM", "8"))
QUEUE_WAIT_SECS = float(os.getenv("QUEUE_WAIT_SECS", "5"))
WORKER_THREADS = int(
    os.getenv("WORKER_THREADS", "100")
)  # sync endpoints run in a thread pool
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "80"))  # keep below WORKER_THREADS

limiter = RateLimiter(RATE_LIMIT_PER_MIN, 60.0)

# Auth: set API_KEYS="key1,key2" on the server. Local dev only: VOX_AUTH=off.
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
AUTH_OFF = os.getenv("VOX_AUTH") == "off"
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: Optional[str] = Security(_api_key_header)):
    if AUTH_OFF:
        return
    if not API_KEYS:  # fail closed: a forgotten env var must not open the API
        raise HTTPException(
            status_code=503, detail="Server misconfigured: no API keys set"
        )
    if not key or not any(hmac.compare_digest(key, k) for k in API_KEYS):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@asynccontextmanager
async def lifespan(_app):
    # Default pool is 40 threads; with slow LLM calls that becomes the hidden queue.
    anyio.to_thread.current_default_thread_limiter().total_tokens = WORKER_THREADS
    yield


app = FastAPI(title="VoxAgent API", version="0.3.0", lifespan=lifespan)
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_LLM)


def rate_limit(request: Request):
    """Per-client-IP limit. Behind a proxy, key on the forwarded address instead."""
    key = request.client.host if request.client else "unknown"
    allowed, retry_after = limiter.allow(key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many requests",
            headers={"Retry-After": str(retry_after)},
        )


@contextmanager
def llm_slot():
    """Cap concurrent provider calls; shed load with 503 instead of queueing forever."""
    if not _slots.acquire(timeout=QUEUE_WAIT_SECS):
        raise HTTPException(
            status_code=503,
            detail="Server busy, try again shortly",
            headers={"Retry-After": "2"},
        )
    try:
        yield
    finally:
        _slots.release()


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_PATTERN)
    text: str = Field(min_length=1, max_length=2000)


class ConfirmRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_PATTERN)
    pending_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    approve: bool


_pipeline = None
_pipeline_lock = threading.Lock()
_inflight = 0


def _build_pipeline() -> Pipeline:
    if os.getenv("VOX_MOCK_LLM") == "1":  # load testing only: no real API calls
        from core.mock_llm import make_mock_client

        latency = float(os.getenv("MOCK_LATENCY_SECS", "0.6"))
        return Pipeline(make_mock_client(latency), "mock")
    return Pipeline(get_client("Groq API"), config.GROQ_MODEL)


def get_pipeline() -> Pipeline:
    """Exactly one shared pipeline per process (double-checked lock).
    functools.lru_cache is not enough: concurrent first calls can each build their own
    instance, and a session's pending action would then live in the wrong one."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = _build_pipeline()
    return _pipeline


@app.middleware("http")
async def shed_load(request: Request, call_next):
    """Bound total in-flight requests so queueing delay cannot grow without limit."""
    global _inflight
    if request.url.path == "/health":
        return await call_next(request)
    if _inflight >= MAX_INFLIGHT:
        return JSONResponse(
            {"detail": "Server busy, try again shortly"},
            status_code=503,
            headers={"Retry-After": "2"},
        )
    _inflight += 1
    try:
        return await call_next(request)
    finally:
        _inflight -= 1


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": config.GROQ_MODEL,
        "mock": os.getenv("VOX_MOCK_LLM") == "1",
    }


# Plain `def` endpoints run in FastAPI's threadpool, so a slow LLM call
# does not block other requests.
@app.post("/chat", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def chat(req: ChatRequest, pipeline: Pipeline = Depends(get_pipeline)):
    try:
        with llm_slot():
            return pipeline.handle_text(req.session_id, req.text)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("chat failed")
        raise HTTPException(
            status_code=502, detail=f"LLM provider error ({type(exc).__name__})"
        )


@app.post("/voice", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def voice(
    session_id: str = Form(pattern=SESSION_PATTERN),
    audio: UploadFile = File(...),
    pipeline: Pipeline = Depends(get_pipeline),
):
    """Audio in -> transcript -> same pipeline (and same confirmation gate) as /chat."""
    ext = os.path.splitext(audio.filename or "")[1].lower()
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=415, detail=f"Unsupported audio type: {ext or 'none'}"
        )

    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 10 MB)")
    if not data:
        raise HTTPException(status_code=422, detail="Empty audio file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        with llm_slot():
            try:
                transcript, stt_error = transcribe_audio(tmp_path, backend="Groq API")
            except Exception as exc:
                log.exception("stt crashed")
                raise HTTPException(
                    status_code=502,
                    detail=f"Speech-to-text error ({type(exc).__name__})",
                )
            finally:
                os.unlink(tmp_path)

            if stt_error:
                log.error("stt error: %s", stt_error)
                raise HTTPException(status_code=502, detail="Speech-to-text error")
            if not transcript or not transcript.strip():
                raise HTTPException(status_code=422, detail="No speech detected")

            try:
                out = pipeline.handle_text(session_id, transcript.strip()[:2000])
            except Exception as exc:
                log.exception("voice failed")
                raise HTTPException(
                    status_code=502, detail=f"LLM provider error ({type(exc).__name__})"
                )
    except HTTPException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return {"transcript": transcript.strip(), **out}


@app.post("/confirm", dependencies=[Depends(rate_limit), Depends(require_api_key)])
def confirm(req: ConfirmRequest, pipeline: Pipeline = Depends(get_pipeline)):
    # Only actions that call the LLM again compete for the LLM slots.
    needs_llm = req.approve and pipeline.confirm_needs_llm(
        req.session_id, req.pending_id
    )
    with llm_slot() if needs_llm else nullcontext():
        out = pipeline.confirm(req.session_id, req.pending_id, req.approve)
    if out["status"] == "error":
        raise HTTPException(status_code=404, detail=out["error"])
    return out
