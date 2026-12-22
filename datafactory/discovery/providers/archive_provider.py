"""Large web-archive provider (Common Crawl).

Given URL match patterns (e.g. ``docs.python.org/*``) or seed domains
discovered from other providers, queries the CDX index and downloads the
captured public pages.  Degrades gracefully when the archive hosts are
unreachable from the current environment.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from ...collect.archive import CommonCrawlClient
from ..base import (
    DiscoveryContext,
    RawItem,
    SourceProvider,
    register_provider,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.archive")


@register_provider("commoncrawl")
class CommonCrawlProvider(SourceProvider):
    name = "commoncrawl"
    description = ("Common Crawl archive: CDX index queries + ranged WARC "
                   "downloads of previously captured public pages")
    tags = {"archive", "crawl"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        patterns = [str(p) for p in (opts.get("match_patterns") or [])]
        domains = [str(d) for d in (opts.get("domains") or [])]
        limit = int(opts.get("max_results", 200))
        per_pattern = max(1, limit // max(1, len(patterns) or len(domains) or 1))

        if not patterns and domains:
            patterns = [f"{d.strip('.')}/*" for d in domains]
        if not patterns:
            keywords = topic_keywords(ctx.topic, ctx.dataset_type)
            log.info("commoncrawl: no match patterns/domains configured for "
                     "topic %r (keyword=%s); skipping", ctx.topic, keywords[:3])
            return

        client = CommonCrawlClient(ctx.fetcher.client)
        try:
            fetched = 0
            for pattern in patterns:
                if ctx.should_stop() or fetched >= limit:
                    break
                snaps = await client.cdx_query(pattern, limit=per_pattern)
                if not snaps:
                    log.info("commoncrawl: no snapshots for %r", pattern)
                    continue
                for snap in snaps:
                    if ctx.should_stop() or fetched >= limit:
                        break
                    payload = await client.fetch_record(
                        snap, max_bytes=ctx.config.network.max_response_bytes)
                    if not payload:
                        continue
                    fetched += 1
                    yield RawItem(
                        url=snap.url,
                        provider=self.name,
                        body=payload,
                        content_type=snap.mime or "text/html",
                        meta={"timestamp": snap.timestamp,
                              "collection": snap.collection,
                              "license": "",
                              "title": "",
                              "archive": True},
                    )
        finally:
            await client.close()
