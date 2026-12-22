"""Sitemap discovery: fetch sitemap.xml / robots-declared sitemaps.

Supports nested sitemap indexes, gzipped sitemaps and a hard URL budget.
"""

from __future__ import annotations

import gzip
import io
import logging
from collections.abc import Iterable
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET

import httpx

log = logging.getLogger("datafactory.sitemap")

MAX_SITEMAP_DEPTH = 3


def _parse_xml(data: bytes) -> ET.Element | None:
    try:
        if data[:2] == b"\x1f\x8b":  # gzip magic
            data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
        return ET.fromstring(data)
    except (ET.ParseError, OSError, EOFError) as exc:
        log.debug("sitemap parse error: %s", exc)
        return None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def extract_urls_from_sitemap(
        data: bytes, base_url: str) -> tuple[list[str], list[str]]:
    """Return (page_urls, child_sitemap_urls) from a sitemap document."""
    root = _parse_xml(data)
    pages: list[str] = []
    children: list[str] = []
    if root is None:
        return pages, children
    tag = _local(root.tag)
    if tag == "urlset":
        for node in root:
            if _local(node.tag) == "url":
                for child in node:
                    if _local(child.tag) == "loc" and child.text:
                        pages.append(child.text.strip())
            elif _local(node.tag) == "loc" and node.text:
                pages.append(node.text.strip())
    elif tag == "sitemapindex":
        for node in root:
            if _local(node.tag) == "sitemap" :
                for child in node:
                    if _local(child.tag) == "loc" and child.text:
                        children.append(child.text.strip())
    return pages, children


def robots_sitemaps(robots_text: str) -> list[str]:
    out = []
    for line in robots_text.splitlines():
        if line.lower().startswith("sitemap:"):
            out.append(line.split(":", 1)[1].strip())
    return out


class SitemapDiscovery:
    def __init__(self, client: httpx.AsyncClient, max_urls: int = 2000,
                 max_depth: int = MAX_SITEMAP_DEPTH):
        self.client = client
        self.max_urls = max_urls
        self.max_depth = max_depth

    async def discover(self, site_url: str) -> list[str]:
        """Discover URLs for a site from its sitemap(s). Never raises."""
        parsed = urlparse(site_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        candidates: list[str] = []
        # robots.txt declared sitemaps first
        try:
            resp = await self.client.get(urljoin(origin + "/", "robots.txt"))
            if resp.status_code == 200:
                candidates.extend(robots_sitemaps(resp.text))
        except (httpx.HTTPError, ValueError):
            pass
        candidates.append(urljoin(origin + "/", "sitemap.xml"))
        candidates.append(urljoin(origin + "/", "sitemap_index.xml"))

        seen_sitemaps: set[str] = set()
        urls: list[str] = []
        for sm in candidates:
            if len(urls) >= self.max_urls:
                break
            urls.extend(await self._walk(sm, 0, seen_sitemaps))
            if len(urls) >= self.max_urls:
                break
        # de-dup preserving order
        out: list[str] = []
        seen: set[str] = set()
        for u in urls:
            if u not in seen and _same_site(u, origin):
                seen.add(u)
                out.append(u)
                if len(out) >= self.max_urls:
                    break
        return out

    async def _walk(self, sitemap_url: str, depth: int,
                    seen: set[str]) -> list[str]:
        if depth > self.max_depth or sitemap_url in seen or len(seen) > 50:
            return []
        seen.add(sitemap_url)
        try:
            resp = await self.client.get(sitemap_url)
            if resp.status_code != 200:
                return []
            pages, children = extract_urls_from_sitemap(resp.content, sitemap_url)
        except (httpx.HTTPError, ValueError) as exc:
            log.debug("sitemap fetch failed %s: %s", sitemap_url, exc)
            return []
        result = list(pages)
        for child in children:
            if len(result) >= self.max_urls:
                break
            result.extend(await self._walk(child, depth + 1, seen))
        return result


def _same_site(url: str, origin: str) -> bool:
    try:
        return urlparse(url).netloc == urlparse(origin).netloc
    except ValueError:
        return False


def filter_urls(urls: Iterable[str], *, include: list[str] | None = None,
                exclude: list[str] | None = None) -> list[str]:
    out = []
    for u in urls:
        if include and not any(pat in u for pat in include):
            continue
        if exclude and any(pat in u for pat in exclude):
            continue
        out.append(u)
    return out
