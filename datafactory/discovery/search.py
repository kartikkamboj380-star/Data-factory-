"""Search engine integration (source discovery, not content scraping).

Pluggable engines: DuckDuckGo HTML endpoint by default, plus any SearxNG /
Brave / Bing endpoint the operator configures.  Engines are used only to
*discover* relevant public URLs; if none are reachable from the current
environment the planner falls back to API-based providers (reported, not
silently ignored).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

log = logging.getLogger("datafactory.search")


@dataclass
class SearchResult:
    url: str
    title: str = ""
    snippet: str = ""
    engine: str = ""


@dataclass
class SearchEngine:
    name: str = "duckduckgo"
    base_url: str = "https://html.duckduckgo.com/html/"
    method: str = "GET"
    result_selector: str = "a.result__a"
    param: str = "q"
    headers: dict = field(default_factory=dict)

    async def search(self, client: httpx.AsyncClient, query: str,
                     max_results: int = 20) -> list[SearchResult]:
        try:
            if self.method == "POST":
                resp = await client.post(self.base_url,
                                         data={self.param: query},
                                         headers=self.headers, timeout=15)
            else:
                resp = await client.get(
                    self.base_url, params={self.param: query},
                    headers=self.headers, timeout=15)
        except (httpx.HTTPError, ValueError) as exc:
            log.info("search engine %s unreachable: %s", self.name, exc)
            return []
        if resp.status_code != 200:
            log.info("search engine %s HTTP %s", self.name, resp.status_code)
            return []
        return self._parse(resp.text, max_results)

    def _parse(self, html: str, max_results: int) -> list[SearchResult]:
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:  # noqa: BLE001
            return []
        out: list[SearchResult] = []
        for a in soup.select(self.result_selector):
            href = a.get("href") or ""
            url = _unwrap_redirect(href)
            if not url.startswith(("http://", "https://")):
                continue
            snippet_el = a.find_parent(class_=re.compile("result", re.IGNORECASE))
            snippet = ""
            if snippet_el:
                sn = snippet_el.select_one(".result__snippet")
                snippet = sn.get_text(" ", strip=True) if sn else ""
            out.append(SearchResult(url=url, title=a.get_text(" ", strip=True),
                                    snippet=snippet, engine=self.name))
            if len(out) >= max_results:
                break
        return out


def _unwrap_redirect(href: str) -> str:
    """Handle DuckDuckGo-style redirect links (//duckduckgo.com/l/?uddg=...)."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs:
            return unquote(qs["uddg"][0])
    return href


BUILTIN_ENGINES = [
    SearchEngine(name="duckduckgo"),
    SearchEngine(name="searxng", base_url="https://searx.be/search",
                 result_selector="a.url_wrapper, h3 a"),
    SearchEngine(name="bing", base_url="https://www.bing.com/search",
                 result_selector="li.b_algo h2 a"),
]


class SearchAggregator:
    """Runs queries across one or more engines until enough URLs found."""

    def __init__(self, client: httpx.AsyncClient,
                 engines: list[SearchEngine] | None = None):
        self.client = client
        self.engines = engines or list(BUILTIN_ENGINES)

    async def search(self, query: str, max_results: int = 20) -> list[SearchResult]:
        out: list[SearchResult] = []
        seen: set[str] = set()
        for engine in self.engines:
            if len(out) >= max_results:
                break
            for r in await engine.search(self.client, query, max_results):
                if r.url in seen:
                    continue
                seen.add(r.url)
                out.append(r)
                if len(out) >= max_results:
                    break
        return out

    async def discover_urls(self, queries: list[str],
                            per_query: int = 10) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()
        for q in queries:
            for r in await self.search(q, per_query):
                if r.url not in seen:
                    seen.add(r.url)
                    urls.append(r.url)
        return urls
