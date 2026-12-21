"""Scope-limited, resumable, async web crawler.

The crawler consumes a *durable frontier* (sqlite-backed by default) so jobs
can be paused/crashed and resumed without losing discovered URLs.  It enforces
per-host rate limits, robots.txt (via the shared fetcher), depth limits,
domain scope and page/byte budgets with backpressure between stages.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from ..config import CrawlConfig
from ..tuning import AdaptiveGate, AdaptiveTuner, make_tuner
from .fetcher import AsyncFetcher, FetchResult

log = logging.getLogger("datafactory.crawler")

_TAG_RE = re.compile(r"<[^>]+>")


class Frontier(Protocol):
    def frontier_add(self, items) -> int: ...
    def frontier_claim(self) -> dict[str, Any] | None: ...
    def frontier_complete(self, url: str, record_id: str = "") -> None: ...
    def frontier_fail(self, url: str, error: str, retry: bool = True) -> None: ...


class MemoryFrontier:
    """In-memory frontier for standalone/testing use."""

    def __init__(self):
        self._pending: list[dict[str, Any]] = []
        self._seen: set[str] = set()
        self.done: list[str] = []
        self.failed: list[tuple[str, str]] = []

    def frontier_add(self, items) -> int:
        added = 0
        for url, provider, depth, meta in items:
            if url in self._seen:
                continue
            self._seen.add(url)
            self._pending.append({"url": url, "provider": provider,
                                  "depth": depth, "meta": meta, "attempts": 0})
            added += 1
        return added

    def frontier_claim(self) -> dict[str, Any] | None:
        return self._pending.pop(0) if self._pending else None

    def frontier_complete(self, url: str, record_id: str = "") -> None:
        self.done.append(url)

    def frontier_fail(self, url: str, error: str, retry: bool = True) -> None:
        self.failed.append((url, error))

    def frontier_pending(self) -> int:
        return len(self._pending)


@dataclass
class PageEvent:
    """Emitted for every successfully fetched page inside scope."""
    result: FetchResult
    depth: int
    links: list[str] = field(default_factory=list)
    claimed_url: str = ""   # frontier URL as enqueued (pre-redirect)


class ScopeRules:
    """Decides whether a URL is inside the approved crawl scope."""

    def __init__(self, cfg: CrawlConfig, seed_hosts: set[str] | None = None):
        self.cfg = cfg
        self.seed_hosts = seed_hosts or set()
        self.host_counts: dict[str, int] = {}
        self._include = [re.compile(p) for p in cfg.url_include_patterns]
        self._exclude = [re.compile(p) for p in cfg.url_exclude_patterns]

    def host_of(self, url: str) -> str:
        return urlparse(url).netloc.lower()

    def allows(self, url: str, depth: int) -> bool:
        cfg = self.cfg
        try:
            parsed = urlparse(url)
        except ValueError:
            return False
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.netloc.lower()
        if not host:
            return False
        if cfg.blocked_domains and any(_host_match(host, d)
                                       for d in cfg.blocked_domains):
            return False
        if cfg.allowed_domains:
            if not any(_host_match(host, d) for d in cfg.allowed_domains):
                return False
        elif cfg.same_domain_only and self.seed_hosts:
            if not any(_host_match(host, h) for h in self.seed_hosts):
                return False
        if depth > cfg.max_depth:
            return False
        if self.host_counts.get(host, 0) >= cfg.max_pages_per_host:
            return False
        if self._exclude and any(r.search(url) for r in self._exclude):
            return False
        if self._include and not any(r.search(url) for r in self._include):
            return False
        return True

    def note_fetched(self, url: str) -> None:
        host = self.host_of(url)
        self.host_counts[host] = self.host_counts.get(host, 0) + 1


def _host_match(host: str, pattern: str) -> bool:
    p = pattern.lower().lstrip("*.").strip(".")
    return host == p or host.endswith("." + p)


def extract_links(html: str, base_url: str) -> list[str]:
    """Extract and normalize http(s) links from an HTML document."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # noqa: BLE001
        return []
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:",
                                        "tel:", "data:")):
            continue
        absolute = urldefrag(urljoin(base_url, href))[0]
        if absolute.startswith(("http://", "https://")):
            links.append(absolute)
    return links


class Crawler:
    """Recursive async crawler driven by a durable frontier."""

    def __init__(self, fetcher: AsyncFetcher, cfg: CrawlConfig,
                 frontier: Frontier,
                 on_page: Callable[[PageEvent], Awaitable[None]] | None = None,
                 max_total_pages: int | None = None,
                 stop_event: asyncio.Event | None = None,
                 defer_complete: bool = False,
                 tuner: AdaptiveTuner | None = None):
        self.fetcher = fetcher
        self.cfg = cfg
        self.frontier = frontier
        self.on_page = on_page
        self.max_total_pages = max_total_pages or cfg.max_pages_total
        self.stop_event = stop_event or asyncio.Event()
        # Adaptive concurrency (spec §8): shared tuner when provided by the
        # orchestrator, otherwise a private one; 'off' keeps fixed workers.
        if tuner is not None:
            self.tuner: AdaptiveTuner | None = tuner
        elif cfg.adaptive_concurrency:
            max_c = cfg.max_concurrency or max(16, cfg.concurrency * 2)
            self.tuner = make_tuner(cfg.concurrency, max_c,
                                    window_seconds=cfg.tuner_window_seconds,
                                    latency_target=cfg.tuner_latency_target)
        else:
            self.tuner = None
        self.gate = (AdaptiveGate(self.tuner.concurrency)
                     if self.tuner is not None else None)
        # when True, frontier completion for fetched pages is deferred to the
        # consumer (the orchestrator) so crash-resume never loses a page
        self.defer_complete = defer_complete
        self.scope = ScopeRules(cfg)
        self.pages_fetched = 0
        self.pages_failed = 0
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    def seed(self, urls: list[str], provider: str = "web") -> int:
        seeds = []
        for u in urls:
            self.scope.seed_hosts.add(self.host(u))
            if self.scope.allows(u, 0):
                seeds.append((u, provider, 0, {"seed": True}))
        return self.frontier.frontier_add(seeds)

    @staticmethod
    def host(url: str) -> str:
        return urlparse(url).netloc.lower()

    async def run(self) -> dict[str, int]:
        """Run until the frontier is drained or budgets are exhausted."""
        workers = [asyncio.create_task(self._worker(i))
                   for i in range(max(1, self.cfg.concurrency))]
        tune_task = (asyncio.create_task(self._tune_loop())
                     if self.tuner is not None and self.gate is not None
                     else None)
        try:
            while True:
                if self.stop_event.is_set():
                    break
                if (self._active == 0 and self.frontier.frontier_pending() == 0):
                    break
                if self.pages_fetched + self.pages_failed >= self.max_total_pages:
                    break
                await asyncio.sleep(0.05)
        finally:
            self.stop_event.set()
            if tune_task is not None:
                tune_task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if tune_task is not None:
                await asyncio.gather(tune_task, return_exceptions=True)
        return {"pages_fetched": self.pages_fetched,
                "pages_failed": self.pages_failed}

    async def _tune_loop(self) -> None:
        """Periodically apply the adaptive tuner's decisions to the gate."""
        assert self.tuner is not None and self.gate is not None
        window = max(0.5, self.cfg.tuner_window_seconds)
        while not self.stop_event.is_set():
            await asyncio.sleep(window)
            try:
                self.tuner.step()
                if self.gate.limit != self.tuner.concurrency:
                    self.gate.set_limit(self.tuner.concurrency)
            except Exception:  # noqa: BLE001 - tuning must never kill a crawl
                log.debug("tuner step failed", exc_info=True)

    async def _worker(self, worker_id: int) -> None:
        while not self.stop_event.is_set():
            if (self.pages_fetched + self.pages_failed
                    >= self.max_total_pages):
                return
            item = self.frontier.frontier_claim()
            if item is None:
                await asyncio.sleep(0.1)
                continue
            url: str = item["url"]
            depth: int = int(item.get("depth", 0))
            attempts: int = int(item.get("attempts", 0))
            self._active += 1
            try:
                if not self.scope.allows(url, depth):
                    self.frontier.frontier_fail(url, "out_of_scope", retry=False)
                    continue
                # Adaptive gate: never more in-flight fetches than the tuner's
                # current limit (spec §8).
                if self.gate is not None:
                    await self.gate.slot()
                try:
                    result = await self.fetcher.fetch(url)
                finally:
                    if self.gate is not None:
                        self.gate.release()
                if not result.ok:
                    if attempts < 3 and result.status not in (404, 410, 451):
                        self.frontier.frontier_fail(url,
                                                    result.error or f"status_{result.status}")
                    else:
                        self.frontier.frontier_fail(
                            url, result.error or f"status_{result.status}",
                            retry=False)
                        self.pages_failed += 1
                    continue
                self.pages_fetched += 1
                self.scope.note_fetched(url)
                if not (self.defer_complete and self.on_page):
                    self.frontier.frontier_complete(url)
                links: list[str] = []
                ctype = result.content_type.lower()
                if "html" in ctype or result.body[:200].lstrip()[:1] == b"<":
                    links = extract_links(result.text, result.final_url or url)
                    new = [l for l in links if self.scope.allows(l, depth + 1)]
                    if new and depth < self.cfg.max_depth:
                        self.frontier.frontier_add(
                            [(l, item.get("provider", "web"), depth + 1, {})
                             for l in new])
                if self.on_page:
                    await self.on_page(PageEvent(result=result, depth=depth,
                                                 links=links, claimed_url=url))
            finally:
                # In-flight guard: run() must not treat a claimed-but-still-
                # fetching URL as drained (the original loop raced here).
                self._active -= 1
