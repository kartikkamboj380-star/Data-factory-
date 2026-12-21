"""Local-files provider: offline source support (user-provided files)."""

from __future__ import annotations

import asyncio

from datafactory.collect.fetcher import AsyncFetcher
from datafactory.config import NetworkConfig
from datafactory.discovery import get_provider, load_all_providers
from datafactory.discovery.base import DiscoveryContext


def _ctx(tmp_path, opts):
    load_all_providers()
    fetcher = AsyncFetcher(NetworkConfig(per_host_rps=1000))
    return DiscoveryContext(fetcher=fetcher, config=None, topic="python",
                            provider_options=opts), fetcher


def test_local_provider_reads_files(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Guide\n\n" + "Python content. " * 50)
    (docs / "b.py").write_text("x = 1\n" * 40)
    (docs / "skip.exe").write_text("binary")
    (docs / "excluded.md").write_text("nope")
    ctx, fetcher = _ctx(tmp_path, {
        "paths": [str(docs)],
        "exclude": ["excluded.md"],
        "license": "MIT",
    })
    provider = get_provider("local")

    async def go():
        try:
            return [item async for item in provider.discover(ctx)]
        finally:
            await fetcher.close()

    items = asyncio.run(go())
    names = {it.meta["path"].rsplit("/", 1)[-1] for it in items}
    assert names == {"a.md", "b.py"}
    assert all(it.provider == "local" for it in items)
    assert all(it.meta["license"] == "MIT" for it in items)


def test_local_provider_missing_path_is_safe(tmp_path):
    ctx, fetcher = _ctx(tmp_path, {"paths": [str(tmp_path / "nope")]})
    provider = get_provider("local")

    async def go():
        try:
            return [item async for item in provider.discover(ctx)]
        finally:
            await fetcher.close()

    assert asyncio.run(go()) == []
