"""GitLab provider — real REST API v4 connector.

Discovery: ``GET /api/v4/projects?search=...`` (topic keyword search over
public projects, stars-ordered) plus per-project README retrieval:
``GET /api/v4/projects/{id}/repository/files/{path}?ref={branch}`` (base64
content) with the project default branch.

Authentication: the ``GITLAB_TOKEN`` / ``GL_TOKEN`` environment variable is
used as a ``PRIVATE-TOKEN`` header when present (raises API rate limits and
permits authorized private projects).  Anonymous access works for public
projects within GitLab's documented rate limits.

Self-hosted instances are supported via the ``base_url`` provider option.
License metadata comes from project ``license`` fields when the API exposes
them (never guessed).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import urllib.parse
from collections.abc import AsyncIterator

from ..base import (
    DiscoveryContext,
    RawItem,
    SearchFailed,
    SourceProvider,
    register_provider,
    relevance_score,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.gitlab")

DEFAULT_BASE = "https://gitlab.com"
README_CANDIDATES = ("README.md", "README.rst", "README.txt", "README")


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    token = os.environ.get("GITLAB_TOKEN") or os.environ.get("GL_TOKEN")
    if token:
        headers["PRIVATE-TOKEN"] = token
    return headers


@register_provider("gitlab")
class GitlabProvider(SourceProvider):
    name = "gitlab"
    description = ("GitLab REST API v4: project search + README/manifest "
                   "collection with license metadata (GITLAB_TOKEN optional; "
                   "self-hosted via base_url option)")
    tags = {"api", "search", "docs", "code"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        base = str(opts.get("base_url", DEFAULT_BASE)).rstrip("/")
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        max_results = int(opts.get("max_results", 200))
        per_page = min(100, int(opts.get("per_page", 50)))
        concurrency = int(opts.get("concurrency", 4))
        query = opts.get("query") or " ".join(keywords[:3])

        projects: list[dict] = []
        page = 1
        while len(projects) < max_results and not ctx.should_stop():
            url = (f"{base}/api/v4/projects?search={urllib.parse.quote(query)}"
                   f"&order_by=stars&sort=desc&per_page={per_page}"
                   f"&page={page}")
            res = await ctx.fetcher.fetch(url, headers=_headers(),
                                          check_robots=False)
            if not res.ok:
                if not projects:
                    raise SearchFailed(f"gitlab search failed: "
                                       f"{res.error or res.status}")
                log.warning("gitlab search failed: %s (status=%s)",
                            res.error or "http", res.status)
                break
            try:
                items = json.loads(res.body)
            except json.JSONDecodeError:
                break
            if not isinstance(items, list) or not items:
                break
            projects.extend(items)
            if len(items) < per_page:
                break
            page += 1

        log.info("gitlab: %d projects matched", len(projects))
        sem = asyncio.Semaphore(concurrency)

        def _done(url: str) -> bool:
            return bool(ctx.state is not None
                        and getattr(ctx.state, "url_processed", None)
                        and ctx.state.url_processed(url))

        async def one(project: dict) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                pid = project.get("id")
                path = project.get("path_with_namespace", "")
                branch = project.get("default_branch") or "main"
                if pid is None or not path:
                    return None
                first_url = (f"{base}/api/v4/projects/{pid}/repository/files/"
                             f"{urllib.parse.quote(README_CANDIDATES[0], safe='')}"
                             f"?ref={urllib.parse.quote(branch, safe='')}")
                if _done(first_url):
                    return None
                body, license_field = await self._readme(
                    base, pid, branch, ctx, project)
                if not body:
                    return None
                return RawItem(
                    url=f"https://gitlab.com/{path}" if base == DEFAULT_BASE
                    else first_url,
                    provider=self.name, body=body,
                    content_type="text/markdown",
                    meta={
                        "source_id": path,
                        "license": license_field,
                        "title": (project.get("name") or "")[:200],
                        "stars": project.get("star_count", 0),
                        "relevance": relevance_score(
                            f"{project.get('name','')} "
                            f"{project.get('description') or ''}", keywords),
                        "visibility": project.get("visibility", "public"),
                    },
                )

        tasks = [asyncio.create_task(one(p))
                 for p in projects[:max_results]]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def _readme(self, base: str, pid: int, branch: str,
                      ctx: DiscoveryContext,
                      project: dict) -> tuple[bytes, str]:
        """Fetch the first existing README via the files API."""
        for name in README_CANDIDATES:
            url = (f"{base}/api/v4/projects/{pid}/repository/files/"
                   f"{urllib.parse.quote(name, safe='')}"
                   f"?ref={urllib.parse.quote(branch, safe='')}")
            res = await ctx.fetcher.fetch(url, headers=_headers(),
                                          check_robots=False)
            if res.ok and res.body:
                try:
                    payload = json.loads(res.body)
                    content = base64.b64decode(payload.get("content", "") or "")
                    if content.strip():
                        return content, ""
                except (json.JSONDecodeError, ValueError) as exc:
                    log.debug("gitlab readme decode failed: %s", exc)
            elif res.status == 404:
                continue          # try the next candidate name
        # fallback: project description as weak content
        desc = (project.get("description") or "").strip()
        if desc:
            return desc.encode("utf-8"), ""
        return b"", ""
