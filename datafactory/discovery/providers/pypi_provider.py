"""PyPI provider.

Discovery: streams the public PyPI simple index (the official package
directory, designed for automated access) and selects candidate package
names by keyword match, with reservoir sampling as a relevance fallback.
Collection: fetches ``https://pypi.org/pypi/{name}/json`` which carries the
full long description (docs/tutorials often live there), license, keywords
and home-page metadata.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from collections.abc import AsyncIterator

from ...licensing import normalize_license
from ..base import (
    DiscoveryContext,
    RawItem,
    SourceProvider,
    register_provider,
    relevance_score,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.pypi")

SIMPLE_INDEX = "https://pypi.org/simple/"
_LINK_RE = re.compile(rb'<a\s[^>]*>([^<]+)</a>', re.IGNORECASE)
_MAX_INDEX_BYTES = 400 * 1024 * 1024  # safety cap while streaming the index


def _pick_license(info: dict) -> str:
    """The license statement from the PyPI JSON API fields/classifiers.

    Prefers the first candidate that names a recognised license (a free-text
    ``license`` field must not hide a precise classifier); otherwise returns
    the first statement as evidence (it will normalize to unknown).
    """
    candidates = [info.get("license_expression"), info.get("license")]
    for cls in info.get("classifiers") or []:
        if isinstance(cls, str) and cls.startswith("License ::"):
            # "License :: OSI Approved :: MIT License" -> "MIT License"
            candidates.append(cls.split("::")[-1])
    statements = [c.strip() for c in candidates
                  if isinstance(c, str) and c.strip()]
    for statement in statements:
        if normalize_license(statement):
            return statement[:200]
    return statements[0][:200] if statements else ""


@register_provider("pypi")
class PypiProvider(SourceProvider):
    name = "pypi"
    description = ("PyPI simple index + JSON API: package long descriptions, "
                   "documentation, usage examples and license metadata")
    tags = {"api", "docs", "code"}

    async def _stream_index_names(self, ctx: DiscoveryContext,
                                  keywords: list[str],
                                  max_candidates: int) -> tuple[list[str], bool]:
        """Stream the simple index, returning (names, exact_matches_found).

        Names are matched case-insensitively against topic keywords; when few
        matches exist we reservoir-sample the whole index so collection can
        still proceed (relevance is re-checked later during cleaning).
        """
        matched: list[str] = []
        reservoir: list[str] = []
        seen = 0
        matched_set: set[str] = set()
        rng = random.Random(ctx.config.seed)
        opts = ctx.options
        prefix = str(opts.get("prefix", "")).lower()

        try:
            async with ctx.fetcher.client.stream(
                    "GET", SIMPLE_INDEX,
                    headers={"Accept": "text/html"}) as resp:
                if resp.status_code != 200:
                    log.warning("PyPI simple index HTTP %s", resp.status_code)
                    return [], False
                buf = b""
                async for chunk in resp.aiter_bytes(65536):
                    if seen > _MAX_INDEX_BYTES or ctx.should_stop():
                        break
                    buf += chunk
                    # keep the tail in case a tag straddles chunks
                    cut = buf.rfind(b"<a ")
                    process, buf = (buf[:cut], buf[cut:]) if cut != -1 else (b"", buf)
                    for m in _LINK_RE.finditer(process):
                        name = m.group(1).decode("utf-8", "replace").strip()
                        seen += 1
                        low = name.lower()
                        if prefix and not low.startswith(prefix):
                            continue
                        hit = any(k.lower() in low for k in keywords)
                        if hit and name not in matched_set:
                            matched_set.add(name)
                            matched.append(name)
                        # reservoir sample for fallback diversity
                        if len(reservoir) < max_candidates:
                            reservoir.append(name)
                        else:
                            j = rng.randint(0, seen - 1)
                            if j < max_candidates:
                                reservoir[j] = name
        except Exception as exc:  # noqa: BLE001 - degrade, never crash the run
            log.warning("PyPI index streaming failed: %s", exc)
        log.info("PyPI index scanned: %d names, %d keyword matches",
                 seen, len(matched))
        # Rank by relevance: whole-token keyword matches in the package name
        # first (these carry real topical content), then substring matches,
        # shorter names first.  Alphabetical order would burn the request
        # budget on low-signal names.
        def _rank(name: str) -> tuple:
            low = name.lower()
            tokens = set(re.split(r"[-_.]+", low))
            whole = sum(1 for k in keywords if k.lower() in tokens)
            substr = sum(1 for k in keywords
                         if k.lower() in low and k.lower() not in tokens)
            return (-(whole * 10 + substr), len(name), low)
        matched.sort(key=_rank)
        reservoir.sort(key=_rank)
        return matched, bool(matched)

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        max_results = int(opts.get("max_results", 800))
        concurrency = int(opts.get("concurrency", 6))
        explicit = list(opts.get("packages") or [])

        if explicit:
            candidates = explicit[:max_results]
            exact = True
        else:
            min_matches = int(opts.get("min_matches", 30))
            matched, exact = await self._stream_index_names(
                ctx, keywords, max_candidates=max_results)
            candidates = matched
            if len(candidates) < min_matches:
                # Relevance fallback: keyword match was too sparse for this
                # topic, sample the index instead (cleaning re-checks topic
                # relevance later).
                log.info("PyPI: only %d keyword matches, falling back to "
                         "index sampling", len(candidates))
                more, _ = await self._stream_index_names(
                    ctx, [], max_candidates=max_results)
                seen = set(candidates)
                for name in more:
                    if name not in seen:
                        seen.add(name)
                        candidates.append(name)
                        if len(candidates) >= max_results:
                            break
                exact = False
        candidates = candidates[:max_results]
        log.info("PyPI: collecting %d packages", len(candidates))

        sem = asyncio.Semaphore(concurrency)

        def _done(url: str) -> bool:
            return bool(ctx.state is not None
                        and getattr(ctx.state, "url_processed", None)
                        and ctx.state.url_processed(url))

        async def one(name: str) -> RawItem | None:
            async with sem:
                if ctx.should_stop():
                    return None
                url = f"https://pypi.org/pypi/{name}/json"
                if _done(url):            # resume: skip without refetching
                    return None
                res = await ctx.fetcher.fetch(url, check_robots=False)
                if not res.ok:
                    return None
                try:
                    payload = json.loads(res.body)
                except json.JSONDecodeError:
                    return None
                info = payload.get("info") or {}
                desc = info.get("description") or ""
                if not desc:
                    return None
                license_str = _pick_license(info)
                slim = {
                    "name": info.get("name", name),
                    "summary": info.get("summary") or "",
                    "description": desc,
                    "description_content_type":
                        info.get("description_content_type") or "text/plain",
                    "license": license_str,
                    "license_expression": info.get("license_expression") or "",
                    "keywords": info.get("keywords") or "",
                    "home_page": info.get("home_page") or "",
                    "project_urls": info.get("project_urls") or {},
                    "requires_python": info.get("requires_python") or "",
                    "version": info.get("version") or "",
                    "author": info.get("author") or "",
                    "relevance": relevance_score(
                        f"{info.get('name','')} {info.get('summary') or ''}"
                        f" {info.get('keywords') or ''}", keywords),
                }
                body = json.dumps(slim, ensure_ascii=False).encode()
                return RawItem(
                    url=url, provider=self.name, body=body,
                    content_type="application/json",
                    meta={"source_id": slim["name"],
                          "license": slim["license"] or "",
                          "title": (slim["summary"] or "")[:200],
                          "relevance": slim["relevance"],
                          "keyword_matched": exact},
                )

        tasks = [asyncio.create_task(one(n)) for n in candidates]
        try:
            for coro in asyncio.as_completed(tasks):
                item = await coro
                if item is not None:
                    yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
