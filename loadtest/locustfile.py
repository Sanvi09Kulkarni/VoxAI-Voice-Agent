"""
Load test against the API running with a mock LLM (no provider calls).

Terminal 1 (Windows cmd):
  set VOX_MOCK_LLM=1
  set RATE_LIMIT_PER_MIN=1000000
  uvicorn api.main:app --port 8000

Terminal 2:
  locust -f loadtest/locustfile.py --headless -u 50 -r 10 -t 30s --host http://127.0.0.1:8000 --csv loadtest/run50
"""

import time
import uuid

from locust import HttpUser, between, task


class Caller(HttpUser):
    wait_time = between(0.2, 0.8)

    def on_start(self):
        self.sid = uuid.uuid4().hex[:16]

    def _post(self, path, payload, name):
        """Like a well-behaved client: back off when the server sheds load (503).
        Shed responses are reported under their own name so served latency stays readable.
        """
        with self.client.post(path, json=payload, name=name, catch_response=True) as r:
            if r.status_code == 503:
                r.request_meta["name"] = "503 shed"
                r.failure("shed")
                time.sleep(int(r.headers.get("Retry-After", "2")))
            elif r.status_code != 200:
                r.failure(f"{r.status_code} {r.text[:80]}")
        return r

    @task(4)
    def chat(self):
        self._post("/chat", {"session_id": self.sid, "text": "hello there"}, "/chat")

    @task(1)
    def file_flow(self):
        """Risky tool: /chat returns a pending id, then /confirm runs it."""
        r = self._post(
            "/chat",
            {"session_id": self.sid, "text": "make a file"},
            "/chat (needs confirm)",
        )
        if r.status_code == 200 and r.json().get("status") == "needs_confirmation":
            self._post(
                "/confirm",
                {
                    "session_id": self.sid,
                    "pending_id": r.json()["pending_id"],
                    "approve": True,
                },
                "/confirm",
            )
