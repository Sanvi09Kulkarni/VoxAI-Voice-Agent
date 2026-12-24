"""
Framework-free pipeline: text in, result out. Streamlit, FastAPI or a CLI can all
call it. The confirmation gate lives here (server side), so no client can skip it.
"""

import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from core.agent import plan_turn
from core.runner import run_calls

MAX_CONTEXT = 20
MAX_SESSIONS = 1000  # oldest session is dropped beyond this


class Pipeline:
    def __init__(self, client, model: str, backend: str = "Groq API"):
        self.client = client
        self.model = model
        self.backend = backend
        self.sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    # ── public API ────────────────────────────────────────────────────────
    def handle_text(self, session_id: str, text: str) -> Dict[str, Any]:
        s = self._session(session_id)
        s["pending"] = None  # a new message cancels any old pending action

        t0 = time.time()
        plan = plan_turn(
            self.client, self.model, s["context"] + [{"role": "user", "content": text}]
        )
        plan_secs = round(time.time() - t0, 3)

        if plan["type"] == "answer":
            self._remember(s, text, plan["text"])
            return {"status": "answered", "text": plan["text"], "plan_secs": plan_secs}

        calls = plan["calls"]
        if not calls:
            return {
                "status": "blocked",
                "rejected": plan["rejected"],
                "plan_secs": plan_secs,
            }

        if plan["needs_confirm"]:
            pending_id = uuid.uuid4().hex
            s["pending"] = {"id": pending_id, "calls": calls, "text": text}
            return {
                "status": "needs_confirmation",
                "pending_id": pending_id,
                "calls": self._summarize(calls),
                "rejected": plan["rejected"],
                "plan_secs": plan_secs,
            }

        out = self._execute(s, text, calls)
        out["plan_secs"] = plan_secs
        return out

    def confirm(
        self, session_id: str, pending_id: str, approve: bool
    ) -> Dict[str, Any]:
        s = self._session(session_id)
        pending: Optional[Dict[str, Any]] = s["pending"]
        if not pending or pending["id"] != pending_id:
            return {"status": "error", "error": "No such pending action"}
        s["pending"] = None  # single use
        if not approve:
            return {"status": "cancelled"}
        return self._execute(s, pending["text"], pending["calls"])

    def confirm_needs_llm(self, session_id: str, pending_id: str) -> bool:
        """True if running this pending action will make another LLM call."""
        pending = self._session(session_id)["pending"]
        return bool(
            pending
            and pending["id"] == pending_id
            and any(c["tool"].uses_llm for c in pending["calls"])
        )

    # ── internals ─────────────────────────────────────────────────────────
    def _session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            s = self.sessions.get(session_id)
            if s is None:
                s = {"context": [], "pending": None}
                self.sessions[session_id] = s
                while len(self.sessions) > MAX_SESSIONS:
                    self.sessions.popitem(last=False)
            else:
                self.sessions.move_to_end(session_id)
            return s

    def _execute(self, s, text: str, calls: List[Dict[str, Any]]) -> Dict[str, Any]:
        action, result, error = run_calls(calls, text, self.backend, self.model)
        self._remember(s, text, result)
        return {"status": "done", "action": action, "result": result, "error": error}

    @staticmethod
    def _remember(s, user_text: str, reply: str) -> None:
        s["context"].append({"role": "user", "content": user_text})
        s["context"].append({"role": "assistant", "content": reply[:500]})
        s["context"] = s["context"][-MAX_CONTEXT:]

    @staticmethod
    def _summarize(calls):
        return [{"tool": c["tool"].name, "args": c["args"].model_dump()} for c in calls]
