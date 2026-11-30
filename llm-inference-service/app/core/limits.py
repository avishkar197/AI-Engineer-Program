"""Step 7 - Traffic control: rate limiting and concurrency limiting (load shedding).

* RateLimiter: a token bucket per API key. Each client gets N requests per minute,
  and short bursts are allowed. Over the limit, the client gets 429.
* ConcurrencyLimiter: caps how many generations run at once. When the server is
  full, it answers 503 immediately. Without this, requests would pile up and
  every client would time out.

Both limiters keep their state in memory, which is correct for one replica. With
several replicas, move the rate limiter to Redis so the limit is shared.
"""

import time
from typing import Dict, Tuple

from app.core.errors import APIError
from app.observability.metrics import IN_FLIGHT


class RateLimiter:
    _MAX_KEYS = 10_000

    def __init__(self, requests_per_minute: int) -> None:
        self.capacity = float(requests_per_minute)
        self.refill_per_second = requests_per_minute / 60.0
        self._buckets: Dict[str, Tuple[float, float]] = {}  # key -> (tokens, last_ts)

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    def check(self, key: str) -> None:
        """Consume one token for ``key`` or raise 429."""
        if not self.enabled:
            return
        now = time.monotonic()
        tokens, last = self._buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.refill_per_second)

        if tokens < 1:
            self._buckets[key] = (tokens, now)
            retry_after = max(1, int((1 - tokens) / self.refill_per_second) + 1)
            raise APIError(
                429,
                "Rate limit exceeded. Slow down and retry later.",
                "rate_limit_error",
                "rate_limited",
                headers={"Retry-After": str(retry_after)},
            )

        self._buckets[key] = (tokens - 1, now)
        if len(self._buckets) > self._MAX_KEYS:
            self._prune(now)

    def _prune(self, now: float) -> None:
        # Drop buckets that have fully refilled - they hold no useful state.
        full_after = self.capacity / self.refill_per_second
        self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < full_after}


class Slot:
    """One reserved generation slot. release() is idempotent."""

    def __init__(self, limiter: "ConcurrencyLimiter") -> None:
        self._limiter = limiter
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._limiter._in_flight -= 1
            IN_FLIGHT.dec()


class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int) -> None:
        self.max_concurrent = max_concurrent
        self._in_flight = 0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def acquire(self) -> Slot:
        if self._in_flight >= self.max_concurrent:
            raise APIError(
                503,
                "Server is at capacity. Retry shortly.",
                "overloaded_error",
                "server_overloaded",
                headers={"Retry-After": "1"},
            )
        self._in_flight += 1
        IN_FLIGHT.inc()
        return Slot(self)
