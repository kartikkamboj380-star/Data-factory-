"""Generic web provider: search-driven seed discovery + scoped crawling.

Seeds come from search engines (when reachable) plus explicit ``seed_urls``
options — never from a hardcoded site list.  The crawl itself is delegated
to the shared async crawler (robots.txt, rate limits, depth & scope rules).
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

from ...collect.crawler import Crawler, MemoryFrontier, PageEvent
from ...config import CrawlConfig
from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, topic_keywords)
from ..search import SearchAggregator

log = logging.getLogger("datafactory.provider.web")


@register_provider("web")
class WebProvider(SourceProvider):
    name = "web"
    description = ("Open web crawl: search-engine seed discovery, sitemaps "
                   "and recursive in-scope crawling of public pages")
    tags = {"crawl", "search", "docs"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        per_query = int(opts.get("results_per_query", 8))
        max_pages = int(opts.get("max_pages", 200))

        # ---------------------------------------------------------- seeds
        seeds: list[str] = [str(u) for u in (opts.get("seed_urls") or [])]
        queries = opts.get("queries") or [" ".join(keywords[:4])]
        if opts.get("use_search", True) and not ctx.should_stop():
            search = SearchAggregator(ctx.fetcher.client)
            found = await search.discover_urls([str(q) for q in queries],
                                               per_query)
            seeds.extend(found)
        # de-dup
        seen: set[str] = set()
        seeds = [u for u in seeds if not (u in seen or seen.add(u))]
        if not seeds:
            log.info("web: no reachable seed sources for topic %r", ctx.topic)
            return
        log.info("web: crawling with %d seed URLs", len(seeds))

        # --------------------------------------------------------- crawl
        crawl_cfg = CrawlConfig(**{
            **ctx.config.crawl.__dict__,
            "max_pages_total": max_pages,
            "max_depth": int(opts.get("max_depth", ctx.config.crawl.max_depth)),
        })
        # Multi-domain topic crawl: seeds may span hosts; scope still applies
        # (allowed_domains if configured, otherwise the discovered hosts).
        crawl_cfg.same_domain_only = bool(opts.get("same_domain_only", False))

        frontier = ctx.state if ctx.state is not None else MemoryFrontier()
        queue: asyncio.Queue[PageEvent | None] = asyncio.Queue(
            maxsize=max(16, crawl_cfg.concurrency * 4))
        local_stop = asyncio.Event()

        async def on_page(ev: PageEvent) -> None:
            await queue.put(ev)

        crawler = Crawler(ctx.fetcher, crawl_cfg, frontier, on_page=on_page,
                          max_total_pages=max_pages,
                          stop_event=local_stop, defer_complete=True,
                          tuner=ctx.tuner)
        crawler.seed(seeds, provider=self.name)
        run_task = asyncio.create_task(crawler.run())

        try:
            while True:
                if run_task.done() and queue.empty():
                    break
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if run_task.done():
                        break
                    continue
                if ev is None:
                    continue
                yield RawItem(
                    url=ev.result.final_url or ev.result.url,
                    provider=self.name, body=ev.result.body,
                    content_type=ev.result.content_type,
                    meta={"depth": ev.depth, "status": ev.result.status,
                          "title": "",
                          "frontier_url": ev.claimed_url or ev.result.url},
                    depth=ev.depth,
                )
        finally:
            local_stop.set()
            try:
                stats = await asyncio.wait_for(run_task, timeout=15)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                run_task.cancel()
                stats = "cancelled"
            log.info("web crawl finished: %s", stats)
