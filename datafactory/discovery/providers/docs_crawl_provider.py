"""Documentation-oriented deep crawl provider.

Takes seed URLs (from search/other providers/config) and performs a deeper,
docs-focused crawl: sitemap discovery first, then in-scope recursion with a
preference for documentation-like paths (docs/, guide/, tutorial/, reference/,
api/, manual/, examples/).  No hardcoded site list — seeds always come from
the run configuration or upstream discovery.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import AsyncIterator
from urllib.parse import urlparse

from ...collect.crawler import Crawler, MemoryFrontier, PageEvent
from ...collect.sitemap import SitemapDiscovery
from ...config import CrawlConfig
from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider)

log = logging.getLogger("datafactory.provider.docs")

DOC_PATH_RE = re.compile(
    r"/(docs?|guide|guides|tutorial|tutorials|manual|handbook|reference|"
    r"api|examples?|learn|curriculum|course|howto|faq|wiki)(/|$)", re.I)


@register_provider("docs")
class DocsCrawlProvider(SourceProvider):
    name = "docs"
    description = ("Deep documentation crawl: sitemap-first discovery then "
                   "recursive crawl of documentation-shaped paths")
    tags = {"crawl", "docs"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        seeds = [str(u) for u in (opts.get("seed_urls") or [])]
        if not seeds:
            log.info("docs: no seed URLs configured; skipping")
            return
        max_pages = int(opts.get("max_pages", 300))

        # 1) sitemap expansion per seed host
        sitemaps = SitemapDiscovery(ctx.fetcher.client,
                                    max_urls=int(opts.get("sitemap_max_urls",
                                                           500)))
        expanded: list[str] = []
        for seed in seeds:
            if ctx.should_stop():
                break
            urls = await sitemaps.discover(seed)
            doc_like = [u for u in urls if DOC_PATH_RE.search(urlparse(u).path)]
            expanded.extend(doc_like[: max_pages // 2] or urls[:100])
        # 2) crawl: sitemap URLs first, then recursion
        crawl_cfg = CrawlConfig(**{
            **ctx.config.crawl.__dict__,
            "max_pages_total": max_pages,
            "max_depth": int(opts.get("max_depth", 3)),
            "same_domain_only": True,
        })
        frontier = ctx.state if ctx.state is not None else MemoryFrontier()
        queue: asyncio.Queue[PageEvent] = asyncio.Queue(
            maxsize=max(16, crawl_cfg.concurrency * 4))
        local_stop = asyncio.Event()

        async def on_page(ev: PageEvent) -> None:
            await queue.put(ev)

        crawler = Crawler(ctx.fetcher, crawl_cfg, frontier, on_page=on_page,
                          max_total_pages=max_pages, stop_event=local_stop,
                          defer_complete=True, tuner=ctx.tuner)
        crawler.seed(seeds + expanded, provider=self.name)
        run_task = asyncio.create_task(crawler.run())
        log.info("docs: seeds=%d expanded=%d", len(seeds), len(expanded))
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
                yield RawItem(
                    url=ev.result.final_url or ev.result.url,
                    provider=self.name, body=ev.result.body,
                    content_type=ev.result.content_type,
                    meta={"depth": ev.depth, "status": ev.result.status,
                          "frontier_url": ev.claimed_url or ev.result.url,
                          "doc_path": bool(DOC_PATH_RE.search(
                              urlparse(ev.result.url).path))},
                    depth=ev.depth,
                )
        finally:
            local_stop.set()
            try:
                await asyncio.wait_for(run_task, timeout=15)
            except Exception:  # noqa: BLE001
                run_task.cancel()
