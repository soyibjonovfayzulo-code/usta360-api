"""Per-IP in-memory token bucket.

shortcut: in-memory, per-process only — move to Redis when the backend runs with several workers.
"""

import math
import threading
import time
from collections.abc import Callable

MAX_KEYS = 10_000  # bound memory: stale buckets are dropped when this many IPs are tracked


class TokenBucket:
    def __init__(self, capacity: int, per_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.rate = capacity / per_seconds  # tokens per second
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last)
        self._lock = threading.Lock()

    def take(self, key: str) -> float:
        """Consumes one token. Returns 0 when allowed, else seconds until a token is available."""
        now = self._clock()
        with self._lock:
            if len(self._buckets) >= MAX_KEYS and key not in self._buckets:
                self._prune(now)
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1 - tokens) / self.rate

    def _prune(self, now: float) -> None:
        full_after = self.capacity / self.rate
        self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < full_after}

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def retry_after_header(wait: float) -> dict[str, str]:
    return {"Retry-After": str(max(1, math.ceil(wait)))}
