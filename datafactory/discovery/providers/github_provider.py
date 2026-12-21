"""GitHub provider.

Uses the GitHub REST API (real search, real READMEs):
  * repo discovery  GET /search/repositories?q=...   (topic/keyword search)
  * README content  GET /repos/{owner}/{repo}/readme  (raw markdown)
  * optional repo archive collection (``fetch_archives: true``): streams the
    codeload tarball to disk, verifies gzip completeness, extracts code/doc
    files with path-traversal protection, and falls back to the README API
    when an archive is truncated or too large — the historical
    ``EOFError: Compressed file ended before the end-of-stream marker was
    reached`` crash is converted into a reported, retried, degraded path.

Supports authenticated requests via the GITHUB_TOKEN / GH_TOKEN environment
variables (5000 req/h instead of 60).  Never touches private data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import AsyncIterator

from ...collect.archive_safe import download_stream, extract_tar_safe
from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, relevance_score, topic_keywords)

log = logging.getLogger("datafactory.provider.github")

API = "https://api.github.com"
CODELOAD = "https://codeload.github.com"
_ARCHIVE_SUFFIXES = {".py", ".md", ".rst", ".txt", ".js", ".ts", ".java",
                     ".cs", ".cpp", ".cc", ".c", ".h", ".go", ".rs", ".rb",
                     ".sql", ".ipynb", ".yaml", ".yml", ".json"}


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
        fetch_archives = bool(opts.get("fetch_archives", False))
        archive_max_repos = int(opts.get("archive_max_repos", 0))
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

        # ---- optional archive-based source collection -------------------
        if fetch_archives and archive_max_repos > 0:
            sem_a = asyncio.Semaphore(max(1, concurrency))
            repos_for_archives = [r for r in results[:archive_max_repos]
                                  if (r.get("default_branch") or "main")]

            async def one_archive(repo: dict) -> list[RawItem]:
                async with sem_a:
                    if ctx.should_stop():
                        return []
                    return await self._repo_archive_items(repo, ctx)

            tasks_a = [asyncio.create_task(one_archive(r))
                       for r in repos_for_archives]
            produced_archives = 0
            try:
                for coro in asyncio.as_completed(tasks_a):
                    for item in await coro:
                        produced_archives += 1
                        yield item
            finally:
                for t in tasks_a:
                    if not t.done():
                        t.cancel()
            if produced_archives:
                log.info("github: %d archive-sourced items", produced_archives)
            # READMEs still flow (cheap, reliable) unless disabled
            if not opts.get("archives_only", False):
                async for item in self._readme_items(
                        results, ctx, opts, concurrency, keywords,
                        max_results):
                    yield item
            return

        async for item in self._readme_items(results, ctx, opts, concurrency,
                                             keywords, max_results):
            yield item

    async def _readme_items(self, results: list[dict], ctx: DiscoveryContext,
                            opts: dict, concurrency: int,
                            keywords: list[str],
                            max_results: int = 300) -> AsyncIterator[RawItem]:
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

    async def _repo_archive_items(self, repo: dict,
                                  ctx: DiscoveryContext) -> list[RawItem]:
        """Stream a repo tarball, verify + safely extract source files.

        Failure modes are handled explicitly (and never crash the job):
        truncated archive -> one retry -> fallback to the README API item;
        oversized archives / path escapes are skipped and reported.
        """
        full = repo.get("full_name", "")
        branch = repo.get("default_branch") or "main"
        license_info = (repo.get("license") or {}).get("spdx_id") or ""
        if license_info == "NOASSERTION":
            license_info = ""
        archive_url = f"{CODELOAD}/{full}/tar.gz/refs/heads/{branch}"
        # content-addressed cache: identical archives never re-download
        cache = getattr(ctx, "cache", None)
        cache_key = None
        if cache is not None:
            try:
                cache_key = cache.key_for("gh-archive", archive_url)
            except Exception:  # noqa: BLE001
                cache_key = None
            if cache_key and cache.has(cache_key):
                cached = cache.path(cache_key) / "src"
                return self._items_from_dir(cached, repo, full, license_info,
                                            branch, ctx, cache_key)
        work = Path(tempfile.mkdtemp(prefix="df-gh-"))
        try:
            await ctx.fetcher.limiter.acquire(archive_url)  # polite rate limit
            dl = await download_stream(
                ctx.fetcher.client, archive_url, work,
                max_bytes=int(ctx.options.get("archive_max_bytes",
                                              64 * 1024 * 1024)),
                headers=_headers())
            if not dl.ok:
                # one clean retry (transient truncation); then fallback
                dl = await download_stream(
                    ctx.fetcher.client, archive_url, work,
                    max_bytes=int(ctx.options.get("archive_max_bytes",
                                                  64 * 1024 * 1024)),
                    headers=_headers())
            if not dl.ok:
                log.warning("github: archive for %s unusable (%s); fallback "
                            "to README API", full, dl.error)
                return []
            ex = extract_tar_safe(
                dl.path, work / "src",
                allowed_suffixes=_ARCHIVE_SUFFIXES,
                max_files=int(ctx.options.get("archive_max_files", 2000)),
                max_total=int(ctx.options.get("archive_max_total",
                                              32 * 1024 * 1024)))
            if not ex.ok:
                log.warning("github: archive extraction for %s failed (%s)",
                            full, ex.error)
                return []
            if cache is not None and cache_key:
                cache.put_dir(cache_key, work / "src",
                              meta={"archive_sha256": dl.sha256,
                                    "repo": full,
                                    "url": archive_url})
                cached = cache.path(cache_key) / "src"
                return self._items_from_dir(cached, repo, full, license_info,
                                            branch, ctx, cache_key)
            return self._items_from_dir(work / "src", repo, full,
                                        license_info, branch, ctx, "")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _items_from_dir(self, src_dir: Path, repo: dict, full: str,
                        license_info: str, branch: str,
                        ctx: DiscoveryContext, cache_key: str) -> list[RawItem]:
        """Yield RawItems for files extracted from a (cached) archive."""
        items: list[RawItem] = []
        if not src_dir.is_dir():
            return items
        base = f"https://raw.githubusercontent.com/{full}/{branch}/"
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        max_files = int(ctx.options.get("archive_max_files", 2000))
        n = 0
        for path in sorted(src_dir.rglob("*")):
            if n >= max_files:
                break
            if not path.is_file():
                continue
            try:
                body = path.read_bytes()
            except OSError:
                continue
            if not body.strip():
                continue
            n += 1
            rel = path.relative_to(src_dir)
            items.append(RawItem(
                url=base + str(Path(rel).as_posix()),
                provider=self.name, body=body,
                content_type=("text/markdown"
                              if rel.suffix in (".md", ".rst")
                              else "text/plain"),
                meta={
                    "source_id": full,
                    "license": license_info,
                    "title": (repo.get("name") or "")[:200],
                    "path": str(rel),
                    "relevance": relevance_score(
                        f"{repo.get('name','')} "
                        f"{' '.join(repo.get('topics') or [])} "
                        f"{repo.get('description') or ''}", keywords),
                    "stars": repo.get("stargazers_count", 0),
                    "language": repo.get("language") or "",
                    "cached": bool(cache_key),
                },
            ))
        return items

    @staticmethod
    def _build_query(keywords: list[str]) -> str:
        # Topic search first, keyword-in-name fallback; language filter left
        # to the keywords so multi-language topics work.
        if not keywords:
            return "stars:>100"
        terms = " ".join(f'"{k}"' if " " in k else k for k in keywords[:4])
        return f"{terms} in:name,description,readme stars:>5"
