"""Async HTTP fetcher: retries, backoff, rate limits, robots.txt, size caps.

This is the single network gateway of the system.  It never bypasses
authentication, paywalls or anti-bot protections: it sends an honest
User-Agent, honours robots.txt (configurable), respects per-host rate
limits and stops reading responses that exceed the configured size cap.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from ..config import NetworkConfig
from .ratelimit import HostRateLimiter
from .robots import RobotsCache

log = logging.getLogger("datafactory.fetcher")

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    url: str
    ok: bool
    status: int = 0
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    elapsed: float = 0.0
    error: str = ""
    attempts: int = 0
    truncated: bool = False
    final_url: str = ""
    content_type: str = ""
    from_cache: bool = False

    @property
    def text(self) -> str:
        return decode_body(self.body, self.content_type)

    def meta(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "final_url": self.final_url or self.url,
            "status": self.status,
            "content_type": self.content_type,
            "bytes": len(self.body),
            "elapsed": round(self.elapsed, 3),
            "attempts": self.attempts,
            "truncated": self.truncated,
        }


def resolve_verify(cfg: NetworkConfig) -> bool | str:
    """Pick a working TLS trust store.

    Some environments (sandboxes, corporate proxies) ship a custom CA that
    certifi's bundle does not know about; in that case the system bundle is
    used.  Order: explicit config off -> env overrides -> system bundle ->
    library default.
    """
    if not cfg.verify_ssl:
        return False
    candidates = [
        os.environ.get("SSL_CERT_FILE", ""),
        os.environ.get("REQUESTS_CA_BUNDLE", ""),
        os.environ.get("CURL_CA_BUNDLE", ""),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/cert.pem",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return True


def decode_body(body: bytes, content_type: str = "") -> str:
    """Decode bytes to text honoring charset in content-type, with fallbacks."""
    charset = ""
    if "charset=" in (content_type or "").lower():
        charset = content_type.lower().split("charset=")[-1].split(";")[0].strip()
    candidates = [charset, "utf-8", "utf-8-sig", "latin-1"]
    for enc in [c for c in candidates if c]:
        try:
            return body.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return body.decode("utf-8", errors="replace")


class AsyncFetcher:
    """Polite, resilient async fetcher shared by all providers/crawlers."""

    def __init__(self, cfg: NetworkConfig, client: httpx.AsyncClient | None = None,
                 validator_store: Any = None,
                 rate_limiter: HostRateLimiter | None = None):
        self.cfg = cfg
        self.validator_store = validator_store
        self._owns_client = client is None
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=16,
                              keepalive_expiry=30.0)
        self.client = client or httpx.AsyncClient(
            follow_redirects=True,
            verify=resolve_verify(cfg),
            http2=cfg.http2,
            timeout=httpx.Timeout(cfg.timeout_seconds,
                                 connect=cfg.connect_timeout_seconds),
            limits=limits,
            headers={
                "User-Agent": cfg.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/json,"
                          "text/plain,*/*;q=0.8",
                "Accept-Language": "en,*;q=0.5",
                "Accept-Encoding": "gzip, deflate",
            },
        )
        self.limiter = rate_limiter or HostRateLimiter(
            cfg.per_host_rps, cfg.per_host_burst, cfg.api_host_rps)
        # circuit breaker: host -> (blocked until, reason)
        self._blocked: dict[str, tuple[float, str]] = {}
        self._net_errors: dict[str, int] = {}
        self.robots = RobotsCache(self.client, cfg.user_agent,
                                  enabled=cfg.respect_robots)
        self._host_next: dict[str, float] = {}
        self.stats = {"requests": 0, "failures": 0, "retries": 0,
                      "robots_blocked": 0, "bytes": 0}

    # ------------------------------------------------------------- helpers
    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> AsyncFetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def _backoff_delay(self, attempt: int) -> float:
        base = min(self.cfg.backoff_max,
                   self.cfg.backoff_base * (2 ** attempt))
        return base + random.uniform(0, base * 0.25)

    @staticmethod
    def _rate_limit_wait(result: FetchResult) -> float | None:
        """Seconds a rate-limited response asks us to wait, else None."""
        if result.status not in (403, 429):
            return None
        retry_after = result.headers.get("retry-after", "").strip()
        if retry_after.isdigit():
            return float(retry_after)
        if result.headers.get("x-ratelimit-remaining", "").strip() == "0":
            reset = result.headers.get("x-ratelimit-reset", "").strip()
            if reset.isdigit():
                return max(1.0, int(reset) - time.time() + 1)
        return None

    def _open_circuit(self, host: str, seconds: float, reason: str) -> None:
        self._blocked[host] = (time.monotonic() + seconds, reason)
        log.warning("%s: %s; skipping requests to it for %.0f s",
                    host, reason, seconds)

    # -------------------------------------------------------------- fetch
    async def fetch(self, url: str, *, method: str = "GET",
                    headers: dict[str, str] | None = None,
                    check_robots: bool = True,
                    max_bytes: int | None = None) -> FetchResult:
        """Fetch a URL with retries/backoff. Returns a FetchResult (never raises
        for ordinary network/HTTP errors).

        When a validator store is attached, conditional requests
        (If-None-Match / If-Modified-Since) are sent for previously seen
        URLs; a 304 is served from the stored small-response body (see
        :mod:`datafactory.collect.revalidate`)."""
        max_bytes = max_bytes or self.cfg.max_response_bytes
        host = urlparse(url).netloc.lower()
        blocked = self._blocked.get(host)
        if blocked and time.monotonic() < blocked[0]:
            self.stats["circuit_open"] = self.stats.get("circuit_open", 0) + 1
            return FetchResult(url=url, ok=False, status=0,
                               error=f"circuit_open:{blocked[1]}")
        reval_headers = {}
        if self.validator_store is not None and method == "GET":
            reval_headers = self.validator_store.validators_for(url)
        if reval_headers:
            headers = {**(headers or {}), **reval_headers}
        if check_robots and not await self.robots.can_fetch(url):
            self.stats["robots_blocked"] += 1
            return FetchResult(url=url, ok=False, status=0,
                               error="blocked_by_robots_txt")
        delay = await self.robots.crawl_delay(url)
        if delay:
            await asyncio.sleep(delay)
        await self.limiter.acquire(url)

        started = time.monotonic()
        last_error = ""
        for attempt in range(self.cfg.max_retries + 1):
            if attempt:
                self.stats["retries"] += 1
                await asyncio.sleep(self._backoff_delay(attempt - 1))
            try:
                result = await self._fetch_once(url, method, headers, max_bytes)
                result.attempts = attempt + 1
                result.elapsed = time.monotonic() - started
                self._net_errors.pop(host, None)
                wait = self._rate_limit_wait(result)
                if wait is not None:
                    if wait > self.cfg.rate_limit_max_wait:
                        self._open_circuit(host, wait, "rate_limited")
                    elif attempt < self.cfg.max_retries:
                        self.stats["rate_limit_waits"] = \
                            self.stats.get("rate_limit_waits", 0) + 1
                        await asyncio.sleep(wait)
                        last_error = f"http_{result.status}"
                        continue
                    self.stats["requests"] += 1
                    self.stats["failures"] += 1
                    return result
                if result.status == 304 and self.validator_store is not None:
                    body = self.validator_store.cached_body(url)
                    if body:
                        # not modified: serve the stored body, no transfer
                        self.validator_store.note_304(url)
                        result.ok = True
                        result.body = body
                        result.from_cache = True
                        self.stats["requests"] += 1
                        return result
                    # 304 without a cached body (oversize response): re-fetch
                    # once WITHOUT the conditional headers to get the content
                    plain_headers = {k: v for k, v in (headers or {}).items()
                                     if k not in ("If-None-Match",
                                                  "If-Modified-Since")}
                    result = await self._fetch_once(url, method, plain_headers,
                                                    max_bytes)
                    result.attempts = attempt + 1
                    result.elapsed = time.monotonic() - started
                    self.stats["revalidated_refetch"] = \
                        self.stats.get("revalidated_refetch", 0) + 1
                if result.ok and self.validator_store is not None \
                        and method == "GET" and result.body:
                    self.validator_store.record(url, result.headers,
                                                result.body)
                if result.ok or result.status not in RETRYABLE_STATUS:
                    self.stats["requests"] += 1
                    if not result.ok:
                        self.stats["failures"] += 1
                    return result
                last_error = f"http_{result.status}"
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError, asyncio.TimeoutError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                log.debug("fetch error %s (attempt %d): %s", url, attempt, exc)
                errors = self._net_errors.get(host, 0) + 1
                self._net_errors[host] = errors
                if errors >= self.cfg.circuit_breaker_failures:
                    self._open_circuit(host,
                                       self.cfg.circuit_breaker_cooldown,
                                       "repeated network errors")
                    break
        self.stats["requests"] += 1
        self.stats["failures"] += 1
        return FetchResult(url=url, ok=False, error=last_error or "unknown",
                           elapsed=time.monotonic() - started,
                           attempts=self.cfg.max_retries + 1)

    async def _fetch_once(self, url: str, method: str,
                          headers: dict[str, str] | None,
                          max_bytes: int) -> FetchResult:
        async with self.client.stream(method, url, headers=headers) as resp:
            status = resp.status_code
            ctype = resp.headers.get("content-type", "")
            # Stream the body with a hard byte cap (protects RAM + disk).
            chunks: list[bytes] = []
            total = 0
            truncated = False
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > max_bytes:
                    keep = len(chunk) - (total - max_bytes)
                    if keep > 0:
                        chunks.append(chunk[:keep])
                    truncated = True
                    break
                chunks.append(chunk)
            body = b"".join(chunks)
            return FetchResult(
                url=url, ok=200 <= status < 400, status=status, body=body,
                headers={k.lower(): v for k, v in resp.headers.items()},
                truncated=truncated, final_url=str(resp.url),
                content_type=ctype,
            )

    async def get_text(self, url: str, **kw: Any) -> str:
        res = await self.fetch(url, **kw)
        if not res.ok:
            raise RuntimeError(f"fetch failed for {url}: {res.error or res.status}")
        return decode_body(res.body, res.content_type)

    async def get_json(self, url: str, **kw: Any) -> Any:
        import json
        text = await self.get_text(url, **kw)
        return json.loads(text)
