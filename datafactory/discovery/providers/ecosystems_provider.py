"""Package-ecosystem registry providers beyond PyPI/npm.

Three independently tested connectors over their documented public APIs:

* **crates.io** (Rust)  ``GET https://crates.io/api/v1/crates?q=...``
* **NuGet** (.NET)      ``GET https://azuresearch-usnc.nuget.org/query?q=...``
* **Maven Central** (JVM) ``GET https://search.maven.org/solrsearch/select?q=...``

These registries expose package metadata, long descriptions and license
fields — useful documentation/reference material for their ecosystems.  The
provider description states exactly what it yields (metadata + descriptions),
never claiming README-quality tutorials.  License fields are normalized
downstream; unknown stays unknown.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from ..base import (
    DiscoveryContext,
    RawItem,
    SearchFailed,
    SourceProvider,
    register_provider,
    relevance_score,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.ecosystems")


def _run_searches(coros: list) -> AsyncIterator[RawItem]:
    """Yield results from concurrent search coroutines in provider order."""
    async def _gen():
        tasks = [asyncio.create_task(coro) for coro in coros]
        try:
            for coro in asyncio.as_completed(tasks):
                for item in await coro:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
    return _gen()


def _slim_json(url: str, provider: str, name: str, summary: str,
               body: str, license_field: str, keywords: list[str],
               extra: dict[str, Any] | None = None) -> RawItem:
    slim = {
        "name": name,
        "summary": summary,
        "description": body,
        "description_content_type": "text/plain",
        "license": license_field,
        "keywords": ", ".join(keywords[:8]),
        "url": extra.get("url", "") if extra else "",
        "extra": extra or {},
    }
    return RawItem(
        url=url, provider=provider,
        body=json.dumps(slim, ensure_ascii=False).encode("utf-8"),
        content_type="application/json",
        meta={
            "source_id": name,
            "license": license_field,
            "title": (summary or name)[:200],
            "relevance": relevance_score(f"{name} {summary} {body[:500]}",
                                         keywords),
        },
    )


# --------------------------------------------------------------- crates.io
@register_provider("crates")
class CratesIoProvider(SourceProvider):
    name = "crates"
    description = ("crates.io API: Rust crate descriptions, documentation "
                   "links and license metadata (metadata + descriptions, "
                   "not full READMEs)")
    tags = {"api", "code", "docs"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        opts = ctx.options
        max_results = int(opts.get("max_results", 200))
        query = opts.get("query") or " ".join(keywords[:2])
        headers = {"Accept": "application/json",
                   "User-Agent": "datafactory/0.3 (dataset research)"}
        base = str(opts.get("base_url", "https://crates.io")).rstrip("/")

        url = (f"{base}/api/v1/crates?q={query}"
               f"&per_page={min(100, max_results)}")
        res = await ctx.fetcher.fetch(url, headers=headers, check_robots=False)
        if not res.ok:
            raise SearchFailed(f"crates.io search failed: "
                               f"{res.error or res.status}")
        try:
            payload = json.loads(res.body)
        except json.JSONDecodeError:
            return
        crates = (payload.get("crates") or [])[:max_results]
        log.info("crates.io: %d crates matched", len(crates))

        sem = asyncio.Semaphore(int(opts.get("concurrency", 4)))

        async def one(crate: dict) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                name = crate.get("name", "")
                if not name:
                    return None
                detail_url = f"{base}/api/v1/crates/{name}"
                res2 = await ctx.fetcher.fetch(detail_url, headers=headers,
                                               check_robots=False)
                license_field, desc = "", crate.get("description") or ""
                if res2.ok and res2.body:
                    try:
                        detail = json.loads(res2.body)
                        versions = detail.get("versions") or []
                        if versions:
                            license_field = versions[0].get("license") or ""
                    except json.JSONDecodeError:
                        pass
                if not desc or not license_field:
                    return None
                repo = crate.get("repository") or ""
                return _slim_json(
                    detail_url, self.name, name,
                    crate.get("description") or "", desc, license_field,
                    keywords,
                    extra={"repository": repo,
                           "documentation": crate.get("documentation") or "",
                           "downloads": crate.get("downloads", 0),
                           "url": repo or crate.get("documentation") or ""})

        tasks = [asyncio.create_task(one(c)) for c in crates]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()


# ------------------------------------------------------------------- NuGet
@register_provider("nuget")
class NuGetProvider(SourceProvider):
    name = "nuget"
    description = ("NuGet search API: .NET package descriptions, license "
                   "expressions and project links (metadata + descriptions)")
    tags = {"api", "code", "docs"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        opts = ctx.options
        take = min(100, int(opts.get("max_results", 100)))
        query = opts.get("query") or " ".join(keywords[:2])
        base = str(opts.get("base_url",
                            "https://azuresearch-usnc.nuget.org")).rstrip("/")
        url = f"{base}/query?q={query}&take={take}"
        res = await ctx.fetcher.fetch(
            url, headers={"Accept": "application/json"}, check_robots=False)
        if not res.ok:
            raise SearchFailed(f"nuget search failed: "
                               f"{res.error or res.status}")
        try:
            payload = json.loads(res.body)
        except json.JSONDecodeError:
            return
        packages = (payload.get("data") or [])[:take]
        log.info("nuget: %d packages matched", len(packages))
        for pkg in packages:
            if ctx.should_stop():
                return
            name = pkg.get("id", "")
            desc = pkg.get("description") or ""
            if not name or len(desc) < 40:
                continue
            license_field = (pkg.get("licenseExpression")
                             or pkg.get("licenseUrl") or "")
            project = pkg.get("projectUrl") or ""
            yield _slim_json(
                pkg.get("packageUrl") or url, self.name, name,
                pkg.get("summary") or name, desc, license_field, keywords,
                extra={"total_downloads": pkg.get("totalDownloads", 0),
                       "version": pkg.get("version", ""),
                       "url": project})


# ----------------------------------------------------------- Maven Central
@register_provider("maven")
class MavenProvider(SourceProvider):
    name = "maven"
    description = ("Maven Central search API: JVM artifact descriptions and "
                   "coordinates (metadata + descriptions; license rarely "
                   "exposed by the search API and left honest)")
    tags = {"api", "code"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        opts = ctx.options
        rows = min(200, int(opts.get("max_results", 100)))
        query = opts.get("query") or " ".join(keywords[:2])
        base = str(opts.get("base_url",
                            "https://search.maven.org")).rstrip("/")
        url = f"{base}/solrsearch/select?q={query}&rows={rows}&wt=json"
        res = await ctx.fetcher.fetch(
            url, headers={"Accept": "application/json"}, check_robots=False)
        if not res.ok:
            raise SearchFailed(f"maven search failed: "
                               f"{res.error or res.status}")
        try:
            payload = json.loads(res.body)
        except json.JSONDecodeError:
            return
        docs = (((payload.get("response") or {}).get("docs")) or [])[:rows]
        log.info("maven: %d artifacts matched", len(docs))
        for doc in docs:
            if ctx.should_stop():
                return
            name = f"{doc.get('id', '')}"
            desc = doc.get("description") or ""
            if not name or len(desc) < 40:
                continue
            yield _slim_json(
                url, self.name, name, name, desc, "", keywords,
                extra={"groupId": doc.get("groupId", ""),
                       "artifactId": doc.get("artifactId", ""),
                       "version": doc.get("latestVersion", "")})
