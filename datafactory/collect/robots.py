"""robots.txt handling: fetch, parse and cache per host (async)."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

log = logging.getLogger("datafactory.robots")


class RobotsCache:
    """Caches robots.txt per host. Fail-open on network errors (standard
    practice: if robots.txt is unreachable we allow fetching, and hard
    failures such as 401/403 responses still block us naturally)."""

    def __init__(self, client: httpx.AsyncClient, user_agent: str,
                 enabled: bool = True):
        self._client = client
        self._user_agent = user_agent
        self._enabled = enabled
        self._parsers: dict[str, RobotFileParser | None] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _lock_for(self, host: str) -> asyncio.Lock:
        if host not in self._locks:
            self._locks[host] = asyncio.Lock()
        return self._locks[host]

    async def _load(self, url: str) -> RobotFileParser | None:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        robots_url = urljoin(origin + "/", "robots.txt")
        parser = RobotFileParser()
        try:
            resp = await self._client.get(
                robots_url, headers={"Accept": "text/plain,*/*"})
            if resp.status_code >= 400:
                # 404/410 => no restrictions; 401/403 => treat as disallow all
                if resp.status_code in (401, 403):
                    parser.parse(["User-agent: *", "Disallow: /"])
                else:
                    parser.parse([])
                return parser
            text = resp.text[:512 * 1024]
            parser.parse(text.splitlines())
            return parser
        except (httpx.HTTPError, ValueError) as exc:
            log.debug("robots.txt fetch failed for %s: %s", robots_url, exc)
            parser.parse([])  # unreachable -> no rules
            return parser

    async def can_fetch(self, url: str) -> bool:
        if not self._enabled:
            return True
        parsed = urlparse(url)
        if not parsed.netloc:
            return False
        host = parsed.netloc.lower()
        async with await self._lock_for(host):
            if host not in self._parsers:
                self._parsers[host] = await self._load(url)
        parser = self._parsers[host]
        if parser is None:
            return True
        try:
            return parser.can_fetch(self._user_agent, url)
        except Exception:  # noqa: BLE001 - never crash the crawl on robots
            return True

    async def crawl_delay(self, url: str) -> float | None:
        if not self._enabled:
            return None
        host = urlparse(url).netloc.lower()
        parser = self._parsers.get(host)
        if parser is None:
            return None
        try:
            delay = parser.crawl_delay(self._user_agent)
            return float(delay) if delay else None
        except Exception:  # noqa: BLE001
            return None
