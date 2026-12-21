"""Hugging Face datasets provider (open dataset discovery + README cards).

Uses the public HF API:
  * dataset search   GET https://huggingface.co/api/datasets?search=...
  * dataset card     GET https://huggingface.co/datasets/{id}/raw/main/README.md
  * dataset rows     (optional) datasets-server rows endpoint for small samples

When huggingface.co is unreachable from the environment the provider logs
and yields nothing (the run continues with other providers).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, topic_keywords)

log = logging.getLogger("datafactory.provider.hf")

API = "https://huggingface.co/api/datasets"


@register_provider("huggingface")
class HuggingFaceProvider(SourceProvider):
    name = "huggingface"
    description = ("Hugging Face open datasets: dataset search, dataset "
                   "cards (README) and license metadata")
    tags = {"datasets", "api"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        query = opts.get("query") or " ".join(keywords[:3])
        max_results = int(opts.get("max_results", 100))
        concurrency = int(opts.get("concurrency", 4))

        url = f"{API}?search={query}&limit={max_results}&full=1"
        res = await ctx.fetcher.fetch(url, check_robots=False)
        if not res.ok:
            log.info("huggingface search unreachable/failed: %s",
                     res.error or res.status)
            return
        try:
            datasets = json.loads(res.body)
        except json.JSONDecodeError:
            return
        if not isinstance(datasets, list):
            return
        log.info("huggingface: %d datasets matched", len(datasets))
        sem = asyncio.Semaphore(concurrency)

        async def one(ds: dict) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                ds_id = ds.get("id", "")
                card_url = f"https://huggingface.co/datasets/{ds_id}/raw/main/README.md"
                card = await ctx.fetcher.fetch(card_url, check_robots=False)
                if card.ok and card.body:
                    body = card.body
                else:
                    body = json.dumps({
                        "id": ds_id,
                        "description": ds.get("description") or "",
                        "tags": ds.get("tags") or [],
                    }, ensure_ascii=False).encode()
                license_field = ""
                tags = ds.get("tags") or []
                for t in tags:
                    if isinstance(t, str) and t.startswith(("license:",
                                                            "license_")):
                        license_field = t.split(":", 1)[-1]
                return RawItem(
                    url=f"https://huggingface.co/datasets/{ds_id}",
                    provider=self.name, body=body,
                    content_type="text/markdown",
                    meta={"source_id": ds_id, "license": license_field,
                          "title": ds_id,
                          "downloads": ds.get("downloads", 0)},
                )

        tasks = [asyncio.create_task(one(d)) for d in datasets[:max_results]]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
