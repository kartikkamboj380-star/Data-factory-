"""npm registry provider.

Uses the public npm registry API:
  * relevance search   GET /-/v1/search?text=...&size=...&from=...
  * package metadata   GET /{package}   (includes README, license, keywords)

Everything is rate-limited and robots-aware through the shared fetcher.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

from ..base import (
    DiscoveryContext,
    RawItem,
    SearchFailed,
    SourceProvider,
    query_from_keywords,
    register_provider,
    relevance_score,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.npm")

SEARCH_URL = "https://registry.npmjs.org/-/v1/search"


@register_provider("npm")
class NpmProvider(SourceProvider):
    name = "npm"
    description = ("npm registry: keyword search over package metadata and "
                   "READMEs (documentation, examples, usage snippets)")
    tags = {"api", "docs", "code"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        query = opts.get("query") or query_from_keywords(keywords, 4)
        max_results = int(opts.get("max_results", 1000))
        page_size = min(250, int(opts.get("page_size", 250)))
        min_score = float(opts.get("min_relevance", 0.0))
        concurrency = int(opts.get("concurrency", 6))
        include_readme = bool(opts.get("include_readme", True))

        log.info("npm search query=%r max=%d", query, max_results)
        hits: list[dict] = []
        offset = 0
        while len(hits) < max_results and not ctx.should_stop():
            params = {"text": query, "size": page_size, "from": offset}
            url = SEARCH_URL + "?" + "&".join(
                f"{k}={v}" for k, v in params.items())
            result = await ctx.fetcher.fetch(url, check_robots=False)
            if not result.ok:
                if not hits:
                    raise SearchFailed(f"npm search failed: "
                                       f"{result.error or result.status}")
                log.warning("npm search failed: %s", result.error or result.status)
                break
            try:
                payload = json.loads(result.body)
            except json.JSONDecodeError:
                break
            objects = payload.get("objects") or []
            if not objects:
                break
            for obj in objects:
                pkg = obj.get("package", {})
                score = relevance_score(
                    " ".join([pkg.get("name", ""), pkg.get("description", ""),
                              " ".join(pkg.get("keywords") or [])]), keywords)
                if score < min_score:
                    continue
                hits.append({**pkg, "_relevance": score})
                if len(hits) >= max_results:
                    break
            offset += page_size
            if offset >= int(payload.get("total", 0)):
                break

        log.info("npm: %d candidate packages", len(hits))
        sem = asyncio.Semaphore(concurrency)

        def _done(url: str) -> bool:
            return bool(ctx.state is not None
                        and getattr(ctx.state, "url_processed", None)
                        and ctx.state.url_processed(url))

        async def one(pkg: dict) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                name = pkg.get("name", "")
                meta_url = f"https://registry.npmjs.org/{name}"
                if _done(meta_url):        # resume: skip without refetching
                    return None
                res = await ctx.fetcher.fetch(meta_url, check_robots=False)
                if not res.ok:
                    # fall back to search-result fields only
                    body = json.dumps(pkg, ensure_ascii=False).encode()
                    return RawItem(
                        url=meta_url, provider=self.name, body=body,
                        content_type="application/json",
                        meta={"source_id": name,
                              "license": pkg.get("license") or "",
                              "title": pkg.get("description", "")[:200],
                              "relevance": pkg.get("_relevance", 0.0),
                              "partial": True},
                    )
                try:
                    full = json.loads(res.body)
                except json.JSONDecodeError:
                    return None
                # Trim very large packuments to what we need.
                slim = {
                    "name": full.get("name", name),
                    "description": full.get("description")
                    or pkg.get("description", ""),
                    "readme": full.get("readme", "") if include_readme else "",
                    "keywords": full.get("keywords") or pkg.get("keywords") or [],
                    "license": full.get("license")
                    or pkg.get("license") or "",
                    "versions": list((full.get("versions") or {}).keys())[-20:],
                    "time": full.get("time", {}).get("modified", ""),
                    "links": pkg.get("links", {}),
                    "date": pkg.get("date", ""),
                    "_relevance": pkg.get("_relevance", 0.0),
                }
                body = json.dumps(slim, ensure_ascii=False).encode()
                return RawItem(
                    url=meta_url, provider=self.name, body=body,
                    content_type="application/json",
                    meta={"source_id": slim["name"],
                          "license": slim["license"] or "",
                          "title": (slim["description"] or "")[:200],
                          "relevance": slim["_relevance"],
                          "partial": False},
                )

        tasks = [asyncio.create_task(one(p)) for p in hits]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
