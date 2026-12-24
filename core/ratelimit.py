import math
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Tuple


class RateLimiter:
    """Sliding-window limiter, in memory (works for a single process)."""

    def __init__(
        self,
        max_calls: int,
        window_secs: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_calls = max_calls
        self.window = window_secs
        self._clock = clock
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> Tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            if len(self._hits) > 10_000:  # keep memory bounded
                self._prune(now)
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.max_calls:
                return False, max(1, math.ceil(self.window - (now - q[0])))
            q.append(now)
            return True, 0

    def _prune(self, now: float) -> None:
        for k in list(self._hits):
            q = self._hits[k]
            while q and now - q[0] >= self.window:
                q.popleft()
            if not q:
                del self._hits[k]
