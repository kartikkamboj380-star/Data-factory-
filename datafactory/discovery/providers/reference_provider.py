"""Curated reference provider: authoritative tutorials from GitHub.

Lists the configured files through the GitHub contents API (pinned ref),
fetches them (without a token from raw.githubusercontent.com, which does not
use the 60 requests/hour unauthenticated API quota) and resolves reStructuredText cross-references across the whole
collection, so "see :ref:`tut-match`" names the section it points to.
Sources live in :mod:`datafactory.discovery.reference_sources`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

from ...extract.markup import rst_labels
from ..base import DiscoveryContext, RawItem, SourceProvider, register_provider
from ..reference_sources import matching_sources
from .github_provider import API, _headers

log = logging.getLogger("datafactory.provider.reference")

RAW = "https://raw.githubusercontent.com"
_SUFFIXES = (".md", ".rst")
_MAX_FILE_BYTES = 400_000
_REF_TARGET_RE = re.compile(r":ref:`(?:[^`<]*<)?([^`<>]+?)>?`")


@register_provider("reference")
class ReferenceProvider(SourceProvider):
    name = "reference"
    description = ("curated, license-checked tutorials and guides for the "
                   "topic (e.g. the official Python tutorial and HOWTOs)")
    tags = {"api", "docs", "reference"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        sources = matching_sources(ctx.topic,
                                   str(ctx.options.get("language", "")),
                                   ctx.options.get("sources"))
        if not sources:
            log.info("reference: no curated sources for topic %r", ctx.topic)
            return
        for source in sources:
            if ctx.should_stop():
                return
            async for item in self._source_items(source, ctx):
                yield item

    async def _source_items(self, source: dict[str, Any],
                            ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        repo, ref = str(source["repo"]), str(source.get("ref", "main"))
        paths = await self._list_files(source, repo, ref, ctx)
        semaphore = asyncio.Semaphore(int(ctx.options.get("concurrency", 4)))

        async def fetch(path: str) -> tuple[str, bytes]:
            url = f"https://github.com/{repo}/blob/{ref}/{path}"
            if ctx.state is not None and ctx.state.url_processed(url):
                return path, b""            # resume: already consumed
            async with semaphore:
                if ctx.should_stop():
                    return path, b""
                res = await self._fetch_file(repo, ref, path, ctx)
            if not res.ok:
                log.warning("reference: %s/%s not fetched (status=%s)",
                            repo, path, res.status)
                return path, b""
            return path, res.body

        files = [(p, body) for p, body in
                 await asyncio.gather(*(fetch(p) for p in paths)) if body]
        labels: dict[str, str] = {}
        for path, body in files:
            if path.endswith(".rst"):
                labels.update(rst_labels(body.decode("utf-8", "replace")))
        for path, body in files:
            text = body.decode("utf-8", "replace")
            targets = {t.strip().lower() for t in _REF_TARGET_RE.findall(text)}
            yield RawItem(
                url=f"https://github.com/{repo}/blob/{ref}/{path}",
                provider=self.name, body=body,
                content_type=("text/x-rst" if path.endswith(".rst")
                              else "text/markdown"),
                meta={
                    "source_id": repo,
                    "path": path,
                    "license": str(source.get("license", "")),
                    "license_url": str(source.get("license_url", "")),
                    "rst_labels": {t: labels[t] for t in targets
                                   if t in labels},
                    "rst_substitutions":
                        dict(source.get("substitutions", {})),
                })
        log.info("reference: %s: %d files", repo, len(files))

    async def _fetch_file(self, repo: str, ref: str, path: str,
                          ctx: DiscoveryContext) -> Any:
        headers = {**_headers(), "Accept": "application/vnd.github.raw+json"}
        if "Authorization" not in headers:
            res = await ctx.fetcher.fetch(f"{RAW}/{repo}/{ref}/{path}",
                                          check_robots=False)
            if res.ok:
                return res
        return await ctx.fetcher.fetch(
            f"{API}/repos/{repo}/contents/{path}?ref={ref}",
            headers=headers, check_robots=False)

    async def _list_files(self, source: dict[str, Any], repo: str, ref: str,
                          ctx: DiscoveryContext) -> list[str]:
        """The configured files; directories expand to their documents."""
        excluded = set(source.get("exclude", ()))
        out: list[str] = []
        for path in source.get("paths", ()):
            path = str(path).strip("/")
            if path.endswith(_SUFFIXES):
                out.append(path)
                continue
            res = await ctx.fetcher.fetch(
                f"{API}/repos/{repo}/contents/{path}?ref={ref}",
                headers=_headers(), check_robots=False)
            try:
                entries = json.loads(res.body) if res.ok else None
            except json.JSONDecodeError:
                entries = None
            if not isinstance(entries, list):
                log.warning("reference: cannot list %s/%s (status=%s)",
                            repo, path, res.status)
                continue
            out += sorted(
                e["path"] for e in entries
                if e.get("type") == "file" and e["name"].endswith(_SUFFIXES)
                and e["name"] not in excluded
                and int(e.get("size", 0)) <= _MAX_FILE_BYTES)
        return out
