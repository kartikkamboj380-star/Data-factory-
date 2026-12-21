"""GitHub provider.

Uses the GitHub REST API (real search, real READMEs):
  * repo discovery  GET /search/repositories?q=...   (topic/keyword search)
  * README content  GET /repos/{owner}/{repo}/readme  (raw markdown)

Supports authenticated requests via the GITHUB_TOKEN / GH_TOKEN environment
variables (5000 req/h instead of 60).  Never touches private data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import AsyncIterator

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, relevance_score, topic_keywords)

log = logging.getLogger("datafactory.provider.github")

API = "https://api.github.com"


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@register_provider("github")
class GithubProvider(SourceProvider):
    name = "github"
    description = ("GitHub search API: repository READMEs, docs and code "
                   "samples for the topic (stars-ranked, license-aware)")
    tags = {"api", "search", "docs", "code"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        max_results = int(opts.get("max_results", 300))
        per_page = min(100, int(opts.get("per_page", 100)))
        sort = str(opts.get("sort", "stars"))
        concurrency = int(opts.get("concurrency", 4))
        query = opts.get("query") or self._build_query(keywords)

        results: list[dict] = []
        page = 1
        while len(results) < max_results and not ctx.should_stop():
            url = (f"{API}/search/repositories?q={query}"
                   f"&sort={sort}&order=desc&per_page={per_page}&page={page}")
            res = await ctx.fetcher.fetch(url, headers=_headers(),
                                          check_robots=False)
            if not res.ok:
                log.warning("github search failed: %s (status=%s)",
                            res.error or "http", res.status)
                break
            try:
                payload = json.loads(res.body)
            except json.JSONDecodeError:
                break
            items = payload.get("items") or []
            if not items:
                break
            results.extend(items)
            if page * per_page >= int(payload.get("total_count", 0)):
                break
            page += 1
            if page > 10:  # search API caps deep pagination at ~1000 results
                break

        log.info("github: %d repositories matched", len(results))
        sem = asyncio.Semaphore(concurrency)

        def _done(url: str) -> bool:
            return bool(ctx.state is not None
                        and getattr(ctx.state, "url_processed", None)
                        and ctx.state.url_processed(url))

        async def one(repo: dict) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                full = repo.get("full_name", "")
                readme_url = f"{API}/repos/{full}/readme"
                if _done(repo.get("html_url", readme_url)):
                    return None             # resume: skip without refetching
                res = await ctx.fetcher.fetch(
                    readme_url,
                    headers={**_headers(),
                             "Accept": "application/vnd.github.raw+json"},
                    check_robots=False)
                if res.ok and res.body:
                    body = res.body
                else:
                    # README missing: use repo description as a weak fallback
                    desc = repo.get("description") or ""
                    if not desc:
                        return None
                    body = desc.encode("utf-8")
                license_info = (repo.get("license") or {}).get("spdx_id") or ""
                if license_info == "NOASSERTION":
                    license_info = ""
                meta = {
                    "source_id": full,
                    "license": license_info,
                    "title": (repo.get("name") or "")[:200],
                    "relevance": relevance_score(
                        f"{repo.get('name','')} "
                        f"{' '.join(repo.get('topics') or [])} "
                        f"{repo.get('description') or ''}", keywords),
                    "stars": repo.get("stargazers_count", 0),
                    "language": repo.get("language") or "",
                }
                return RawItem(
                    url=repo.get("html_url", readme_url),
                    provider=self.name, body=body,
                    content_type="text/markdown",
                    meta=meta,
                )

        tasks = [asyncio.create_task(one(r)) for r in results[:max_results]]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    @staticmethod
    def _build_query(keywords: list[str]) -> str:
        # Topic search first, keyword-in-name fallback; language filter left
        # to the keywords so multi-language topics work.
        if not keywords:
            return "stars:>100"
        terms = " ".join(f'"{k}"' if " " in k else k for k in keywords[:4])
        return f"{terms} in:name,description,readme stars:>5"
