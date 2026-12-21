"""Per-host rate limiting (token bucket) and polite crawling delays."""

from __future__ import annotations

import asyncio
import time
from urllib.parse import urlparse


class TokenBucket:
    """Async token bucket: `rate` tokens/second with `burst` capacity."""

    def __init__(self, rate: float, burst: int):
        self.rate = max(0.01, float(rate))
        self.burst = max(1, int(burst))
        self._tokens = float(self.burst)
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, n: float = 1.0) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self._tokens = min(self.burst,
                                   self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= n:
                    self._tokens -= n
                    return
                wait = (n - self._tokens) / self.rate
                await asyncio.sleep(wait)


class HostRateLimiter:
    """Maintains one token bucket per host (keyed by hostname)."""

    def __init__(self, rate: float, burst: int):
        self.rate = rate
        self.burst = burst
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, url: str) -> None:
        host = urlparse(url).netloc.lower() or "_default"
        async with self._lock:
            bucket = self._buckets.get(host)
            if bucket is None:
                bucket = TokenBucket(self.rate, self.burst)
                self._buckets[host] = bucket
        await bucket.acquire()
