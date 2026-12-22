"""API hosts get their documented rates; rate limits are waited out or the
host is skipped, and a host that keeps failing is left alone for a while."""

from __future__ import annotations

import asyncio
import time

import httpx

from datafactory.collect.fetcher import AsyncFetcher
from datafactory.collect.ratelimit import HostRateLimiter
from datafactory.config import NetworkConfig


def _run(handler, *urls, **overrides):
    """Fetch ``urls`` in order through a mocked transport."""
    calls: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return handler(request, len(calls))

    cfg = NetworkConfig(backoff_base=0.0, per_host_rps=1000.0,
                        per_host_burst=1000, **overrides)

    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(record))
        async with AsyncFetcher(cfg, client=client) as fetcher:
            results = [await fetcher.fetch(u, check_robots=False)
                       for u in urls]
        await client.aclose()
        return results, fetcher.stats

    results, stats = asyncio.run(go())
    return results, stats, calls


def test_api_hosts_get_their_rates_without_slowing_a_faster_setting():
    async def rates(global_rate):
        limiter = HostRateLimiter(global_rate, 4, {"api.github.com": 10.0})
        for url in ("https://API.github.com/x", "https://example.org/"):
            await limiter.acquire(url)
        return {host: bucket.rate
                for host, bucket in limiter._buckets.items()}

    assert asyncio.run(rates(2.0)) == {"api.github.com": 10.0,
                                       "example.org": 2.0}
    assert asyncio.run(rates(20.0))["api.github.com"] == 20.0


def test_short_rate_limits_are_waited_out():
    def handler(_request, n):
        if n == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, content=b"ok")

    [res], stats, calls = _run(handler, "https://api.github.com/a")
    assert res.ok and len(calls) == 2
    assert stats["rate_limit_waits"] == 1


def test_long_rate_limits_skip_the_host():
    def handler(_request, _n):
        return httpx.Response(403, headers={
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(time.time()) + 3600)})

    [first, second, other], stats, calls = _run(
        handler, "https://api.github.com/a", "https://api.github.com/b",
        "https://example.org/c")
    assert first.status == 403
    assert second.error == "circuit_open:rate_limited"
    assert len(calls) == 2 and other.status == 403
    assert stats["circuit_open"] == 1


def test_repeated_network_errors_open_the_circuit():
    def handler(request, _n):
        raise httpx.ConnectError("refused", request=request)

    [first, second], _stats, calls = _run(
        handler, "https://down.example/a", "https://down.example/b",
        max_retries=5, circuit_breaker_failures=3)
    assert not first.ok and len(calls) == 3
    assert second.error == "circuit_open:repeated network errors"
