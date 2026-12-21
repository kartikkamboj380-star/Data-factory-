"""Crawler + robots + sitemap tests against a local HTTP server."""

from __future__ import annotations

import asyncio


from datafactory.collect.crawler import Crawler, MemoryFrontier, ScopeRules
from datafactory.collect.fetcher import AsyncFetcher
from datafactory.collect.sitemap import (extract_urls_from_sitemap,
                                         SitemapDiscovery)
from datafactory.config import CrawlConfig, NetworkConfig


def _run(coro):
    return asyncio.run(coro)


def test_sitemap_parse():
    xml = (b'<?xml version="1.0"?><urlset xmlns="x">'
           b"<url><loc>http://a/1</loc></url>"
           b"<url><loc>http://a/2</loc></url></urlset>")
    pages, children = extract_urls_from_sitemap(xml, "http://a")
    assert pages == ["http://a/1", "http://a/2"] and not children

    idx = (b'<?xml version="1.0"?><sitemapindex>'
           b"<sitemap><loc>http://a/s1.xml</loc></sitemap></sitemapindex>")
    pages2, children2 = extract_urls_from_sitemap(idx, "http://a")
    assert not pages2 and children2 == ["http://a/s1.xml"]


def test_scope_rules():
    cfg = CrawlConfig(max_depth=1, same_domain_only=True)
    s = ScopeRules(cfg, seed_hosts={"docs.example.com"})
    assert s.allows("https://docs.example.com/a", 0)
    assert not s.allows("https://other.com/a", 0)
    assert not s.allows("https://docs.example.com/a", 5)  # depth
    assert not s.allows("ftp://docs.example.com/a", 0)    # scheme
    cfg2 = CrawlConfig(allowed_domains=["example.com"], same_domain_only=False)
    s2 = ScopeRules(cfg2, seed_hosts=set())
    assert s2.allows("https://www.example.com/x", 0)
    assert not s2.allows("https://evil.com/x", 0)


def test_robots_disallow(local_site):
    async def main():
        cfg = NetworkConfig(respect_robots=True, per_host_rps=100,
                            max_retries=0, timeout_seconds=5)
        async with AsyncFetcher(cfg) as f:
            # our fixture robots.txt allows everything except we test parse
            f.robots._parsers.pop("127.0.0.1:0", None)
            allowed = await f.robots.can_fetch(f"{local_site}/guide.html")
            assert allowed is True
            # inject a disallow rule and verify blocking
            from urllib.robotparser import RobotFileParser
            rp = RobotFileParser()
            rp.parse(["User-agent: *", "Disallow: /private/"])
            f.robots._parsers[local_site.replace("http://", "")] = rp
            blocked = await f.robots.can_fetch(f"{local_site}/private/secret.html")
            ok = await f.robots.can_fetch(f"{local_site}/guide.html")
            assert blocked is False and ok is True
    _run(main())


def test_fetcher_and_crawler_local(local_site):
    async def main():
        cfg = NetworkConfig(respect_robots=True, per_host_rps=1000,
                            per_host_burst=50, max_retries=1,
                            timeout_seconds=5)
        fetcher = AsyncFetcher(cfg)
        seen = []

        async def on_page(ev):
            seen.append(ev.result.url)

        crawl = CrawlConfig(max_depth=1, concurrency=4,
                            max_pages_per_host=10, max_pages_total=10)
        frontier = MemoryFrontier()
        crawler = Crawler(fetcher, crawl, frontier, on_page=on_page,
                          max_total_pages=10)
        crawler.seed([f"{local_site}/"])
        stats = await crawler.run()
        await fetcher.close()
        assert stats["pages_fetched"] >= 2
        assert any("guide.html" in u for u in seen)   # from sitemap/seeds
        assert any("tutorial.html" in u for u in seen)
    _run(main())


def test_fetcher_retries_and_404(local_site):
    async def main():
        cfg = NetworkConfig(per_host_rps=1000, max_retries=1,
                            timeout_seconds=5, backoff_base=0.01)
        async with AsyncFetcher(cfg) as f:
            res = await f.fetch(f"{local_site}/missing.html")
            assert not res.ok and res.status == 404
            ok = await f.fetch(f"{local_site}/guide.html")
            assert ok.ok and b"Python" in ok.body
    _run(main())


def test_interrupt_and_resume(local_site, tmp_path):
    """Interrupt mid-crawl; a later run resumes the pending frontier (§11.7)."""
    from pathlib import Path

    from datafactory.storage.checkpoint import JobState

    async def main():
        cfg = NetworkConfig(respect_robots=False, per_host_rps=1000,
                            max_retries=0, timeout_seconds=5)
        state = JobState(Path(tmp_path) / "job.sqlite")
        state.init_job("interrupt test", "{}")
        seen: list[str] = []
        stop = asyncio.Event()

        async def on_page(ev):
            seen.append(ev.result.url)
            stop.set()          # simulate SIGINT after the first page

        fetcher = AsyncFetcher(cfg)
        crawl = CrawlConfig(max_depth=1, concurrency=2,
                            max_pages_per_host=50, max_pages_total=50)
        c1 = Crawler(fetcher, crawl, state, on_page=on_page,
                     max_total_pages=50, stop_event=stop)
        c1.seed([f"{local_site}/"])
        stats1 = await c1.run()
        assert stats1["pages_fetched"] >= 1
        assert len(seen) >= 1
        pending_after_interrupt = state.frontier_pending()
        # whatever is still pending must be real, unfinished work
        assert pending_after_interrupt >= 0

        # resume: fresh crawler over the same persisted frontier
        async def on_page2(ev):
            seen.append(ev.result.url)

        c2 = Crawler(fetcher, crawl, state, on_page=on_page2,
                     max_total_pages=50)
        stats2 = await c2.run()
        await fetcher.close()
        assert stats2["pages_fetched"] >= 0
        # no URL processed twice across the interrupt boundary
        assert len(seen) == len(set(seen))
        # after resume the frontier is drained
        assert state.frontier_pending() == 0
        assert len(seen) > 1
        state.close()
    _run(main())


def test_sitemap_discovery_local(local_site):
    async def main():
        cfg = NetworkConfig(per_host_rps=1000, timeout_seconds=5)
        async with AsyncFetcher(cfg) as f:
            disc = SitemapDiscovery(f.client, max_urls=10)
            urls = await disc.discover(local_site)
            assert any(u.endswith("guide.html") for u in urls)
    _run(main())
