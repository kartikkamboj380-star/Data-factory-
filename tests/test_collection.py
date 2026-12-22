"""Source selection: curated references first, license-checked repositories,
relevance by whole words, and README housekeeping kept out of teaching data."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from datafactory.agent.orchestrator import Orchestrator
from datafactory.agent.planner import build_plan
from datafactory.clean.quality_checks import CheckResult, check_relevance
from datafactory.collect.fetcher import FetchResult
from datafactory.config import Config
from datafactory.discovery import get_provider, load_all_providers
from datafactory.discovery.base import DiscoveryContext, SearchFailed
from datafactory.discovery.providers.github_provider import (
    API,
    GithubProvider,
    build_queries,
)
from datafactory.discovery.providers.gitlab_provider import GitlabProvider
from datafactory.discovery.reference_sources import matching_sources
from datafactory.export.dataset import provider_report
from datafactory.extract import extract_records_from_raw
from datafactory.extract.structuring import structure_records
from datafactory.records import Record
from datafactory.util import keyword_pattern


class FakeFetcher:
    def __init__(self, routes: dict[str, object]):
        self.routes = routes
        self.seen: list[str] = []

    async def fetch(self, url: str, **_kwargs) -> FetchResult:
        self.seen.append(url)
        body = self.routes.get(url)
        if body is None:
            return FetchResult(url=url, ok=False, status=404)
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        return FetchResult(url=url, ok=True, status=200, body=body)


def _discover(provider_name: str, ctx: DiscoveryContext) -> list:
    load_all_providers()

    async def go():
        return [item async for item in
                get_provider(provider_name).discover(ctx)]
    return asyncio.run(go())


@pytest.fixture(autouse=True)
def _github_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")


def test_reference_provider_reads_raw_files_without_a_token(monkeypatch):
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    fetcher = FakeFetcher({
        "https://raw.githubusercontent.com/o/docs/v1/README.md":
            b"# Guide\n\nA complete guide.\n",
        f"{API}/repos/o/docs/contents/FAQ.md?ref=v1": b"# FAQ\n\nAnswers.\n",
    })
    sources = [{"topics": ("demo",), "repo": "o/docs", "ref": "v1",
                "paths": ("README.md", "FAQ.md"), "license": "MIT"}]
    ctx = DiscoveryContext(fetcher=fetcher, config=Config(), topic="demo",
                           provider_options={"sources": sources})
    items = _discover("reference", ctx)
    assert [i.body[:6] for i in items] == [b"# Guid", b"# FAQ\n"]
    assert fetcher.seen.count(
        f"{API}/repos/o/docs/contents/README.md?ref=v1") == 0


def test_reference_provider_lists_filters_and_links_documents():
    listing = [{"type": "file", "name": name, "path": f"Doc/{name}",
                "size": size} for name, size in
               (("b.rst", 90), ("a.rst", 60), ("internals.rst", 50),
                ("huge.rst", 10**7), ("logo.png", 10))]
    listing.append({"type": "dir", "name": "img", "path": "Doc/img"})
    files = f"{API}/repos/o/docs/contents/Doc"
    fetcher = FakeFetcher({
        f"{files}?ref=v1": listing,
        f"{files}/a.rst?ref=v1":
            b".. _sec-a:\n\nAlpha topic\n===========\n\nBody text.\n",
        f"{files}/b.rst?ref=v1":
            b"Beta\n====\n\nSee :ref:`sec-a` for the details of this, which "
            b"explains how the two parts fit together in a larger program.\n",
    })
    sources = [{"topics": ("demo",), "repo": "o/docs", "ref": "v1",
                "paths": ("Doc",), "exclude": ("internals.rst",),
                "license": "PSF-2.0",
                "license_url": "https://example.org/license"}]
    ctx = DiscoveryContext(fetcher=fetcher, config=Config(),
                           topic="demo basics",
                           provider_options={"sources": sources})
    items = _discover("reference", ctx)
    assert [i.url.rsplit("/", 1)[1] for i in items] == ["a.rst", "b.rst"]
    assert len(fetcher.seen) == 3              # one listing, two documents
    assert items[1].meta["rst_labels"] == {"sec-a": '"Alpha topic"'}
    records = extract_records_from_raw(items[1])
    assert 'See "Alpha topic" for' in records[0].text
    assert records[0].license == "PSF-2.0"
    assert records[0].extraction["license_evidence"] == {
        "raw": "PSF-2.0", "url": "https://example.org/license",
        "source": "curated_source_list"}


def test_curated_files_are_taken_from_each_source_in_turn():
    fetcher = FakeFetcher({
        f"{API}/repos/o/{repo}/contents/{name}?ref=main": name.encode() * 30
        for repo, name in (("a", "1.md"), ("a", "2.md"), ("a", "3.md"),
                           ("b", "4.md"))})
    sources = [
        {"topics": ("demo",), "repo": "o/a", "license": "MIT",
         "paths": ("1.md", "2.md", "3.md")},
        {"topics": ("demo",), "repo": "o/b", "paths": ("4.md",),
         "license": "MIT"}]
    ctx = DiscoveryContext(fetcher=fetcher, config=Config(), topic="demo",
                           provider_options={"sources": sources})
    items = _discover("reference", ctx)
    assert [i.url.rsplit("/", 1)[1] for i in items] == [
        "1.md", "4.md", "2.md", "3.md"]
    assert _discover("reference_library", ctx) == []


def test_extended_sources_resolve_includes_in_batches():
    base = f"{API}/repos/o/book/contents"
    fetcher = FakeFetcher({
        f"{base}/one.md?ref=v2":
            b'# One\n\nThe program below compares two numbers and prints the '
            b'result of the test.\n\n<pre><code class="lang-python">'
            b'{% include "./programs/a.py" %}</code></pre>\n'
            b'{% include "../../secret.py" %}\n',
        f"{base}/programs/a.py?ref=v2": b"if 1 < 2:\n    print('<ok>')\n",
        f"{base}/two.md?ref=v2": b"# Two\n\n" + b"More text. " * 20,
    })
    sources = [{"extended": True, "topics": ("demo",), "repo": "o/book",
                "ref": "v2", "paths": ("one.md", "two.md"), "batch": 1,
                "license": "CC-BY-SA-4.0"}]
    ctx = DiscoveryContext(fetcher=fetcher, config=Config(), topic="demo",
                           provider_options={"sources": sources})
    assert _discover("reference", ctx) == []
    first, second = _discover("reference_library", ctx)
    [record] = extract_records_from_raw(first)
    assert "```python\nif 1 < 2:\n    print('<ok>')\n```" in record.text
    assert "include" not in record.text and "secret" not in record.text
    assert not any("secret" in url for url in fetcher.seen)
    assert record.license == "CC-BY-SA-4.0"
    assert second.url.endswith("/two.md")


def test_curated_sources_match_the_topic_or_language():
    assert matching_sources("Python programming")
    assert matching_sources("web scraping", language="python")
    assert not matching_sources("JavaScript programming")


@pytest.mark.parametrize("instruction, registry_tier", [
    ("Create a 5 MB Python programming dataset from beginner to advanced", 3),
    ("Create a 5 MB dataset about popular Python libraries", 1),
])
def test_registries_are_collected_last_unless_asked_for(instruction,
                                                        registry_tier):
    plan = build_plan(instruction, Config())
    tiers = {p.name: p.options["tier"] for p in plan.providers}
    assert tiers["reference"] == 0 and tiers["github"] == 1
    assert tiers["reference_library"] == 2     # long manuals fill the rest
    assert tiers["pypi"] == registry_tier


@pytest.mark.parametrize("include_unknown, expected", [
    (False, ["o/mit"]),
    (True, ["o/mit", "o/unlicensed", "o/noassertion"]),
])
def test_github_skips_repositories_it_could_not_export(monkeypatch,
                                                       include_unknown,
                                                       expected):
    repos = [{"full_name": "o/mit", "license": {"spdx_id": "MIT"}},
             {"full_name": "o/unlicensed", "license": None},
             {"full_name": "o/noassertion",
              "license": {"spdx_id": "NOASSERTION"}}]

    async def search(self, query, ctx, *args):
        return repos

    async def readmes(self, results, *args):
        for repo in results:
            yield repo["full_name"]

    monkeypatch.setattr(GithubProvider, "_search", search)
    monkeypatch.setattr(GithubProvider, "_readme_items", readmes)
    cfg = Config()
    cfg.export.include_unknown_license = include_unknown
    ctx = DiscoveryContext(fetcher=None, config=cfg,
                           topic="Python programming")
    assert _discover("github", ctx) == expected


def test_github_queries_are_qualified_by_language():
    queries = build_queries("Python programming from beginner to advanced")
    assert queries and all("python" in q for q in queries)
    assert any("language:python" in q for q in queries)
    assert build_queries("Python asyncio")[0].startswith(
        "asyncio language:python")
    assert "language:" not in build_queries("sourdough baking")[0]


def test_keywords_match_at_word_starts():
    assert keyword_pattern("function").search("two functions")
    assert not keyword_pattern("function").search("a malfunction")
    assert keyword_pattern("go").search("written in go.")
    assert not keyword_pattern("py").search("copy the file")
    res = CheckResult()
    check_relevance("A short text about copying files safely.",
                    ["py", "programming"], 0.3, res)
    assert not res.ok                      # "programming" alone is ignored


@pytest.mark.parametrize("exportable, stop", [(1_199, False), (1_200, True)])
def test_collection_stops_at_exportable_bytes(tmp_path, exportable, stop):
    job = SimpleNamespace(
        _budget_hit=False, counters_local={"exportable_bytes": exportable},
        state=SimpleNamespace(get_counter=lambda _name: 0,
                              log_event=lambda *_a: None),
        plan=SimpleNamespace(target_bytes=1_000), workdir=tmp_path,
        cfg=SimpleNamespace(max_raw_bytes=10**9,
                            collect=SimpleNamespace(max_records=10**6)),
        provider_stop=asyncio.Event())
    assert Orchestrator._check_budget(job) is stop
    assert job.provider_stop.is_set() is stop


README = """# fastthing

fastthing is a Python library for running calls concurrently, kept by
volunteers in their spare time.

## Installation

```bash
pip install fastthing
```

Requires Python 3.9 or newer on Linux, macOS or Windows.

## Usage

```python
from fastthing import run

def square(x):
    return x * x

print(run(square, range(10)))
```

## Why is this useful?

It runs independent calls concurrently, which shortens workloads that wait.

## How do retries work?

Each failed call is retried with an exponential delay, up to three times.
"""


@pytest.mark.parametrize("teaching, provider, kept", [
    (True, "github", {"Why is this useful?": False, "pip install": False,
                      "library for running": False, "def square": True,
                      "How do retries work?": True}),
    (True, "reference", {"Why is this useful?": True,
                         "library for running": True}),
    (False, "github", {"Why is this useful?": True, "pip install": True}),
])
def test_teaching_data_drops_readme_housekeeping(teaching, provider, kept):
    rec = Record(record_type="document", text=README, source_provider=provider,
                 source_url="https://github.com/o/fastthing",
                 content_type="markdown").finalize()
    out = "\n".join(c.text for c in structure_records(rec,
                                                      teaching=teaching))
    assert {snippet: snippet in out for snippet in kept} == kept


def test_provider_report_separates_success_from_contribution():
    report = provider_report(
        {"github": "ok:5", "docs": "ok:0", "web": "ok:3",
         "npm": "stopped_by_budget", "gitlab": "error:ConnectError"},
        Counter({"github": 4}))
    assert {name: r["status"] for name, r in report.items()} == {
        "github": "contributed", "docs": "no_data",
        "web": "nothing_exported", "npm": "stopped_by_budget",
        "gitlab": "error:ConnectError"}


async def test_a_failed_search_is_reported_as_a_failure():
    class Down:
        async def fetch(self, url, **kwargs):
            return SimpleNamespace(ok=False, status=0, error="ConnectError",
                                   body=b"")

    ctx = DiscoveryContext(fetcher=Down(), config=Config(), topic="python")
    with pytest.raises(SearchFailed, match="ConnectError"):
        async for _item in GitlabProvider().discover(ctx):
            pass


def test_reference_provider_resolves_rst_includes():
    base = f"{API}/repos/o/docs/contents"
    page = (b"Examples\n========\n\n"
            b"First, create the message object like this:\n\n"
            b".. literalinclude:: ../includes/msg.py\n"
            b"   :lines: 1-20\n\n"
            b"Some concluding prose explains the result in more detail "
            b"here for the reader.\n\n"
            b".. include:: frag.rst\n")
    fetcher = FakeFetcher({
        f"{base}/Doc/examples.rst?ref=v1": page,
        f"{base}/includes/msg.py?ref=v1":
            b"from email.message import EmailMessage\n\n"
            b"msg = EmailMessage()\n",
        f"{base}/Doc/frag.rst?ref=v1": b"Included fragment text.\n",
    })
    sources = [{"topics": ("demo",), "repo": "o/docs", "ref": "v1",
                "paths": ("Doc/examples.rst",), "license": "PSF-2.0"}]
    ctx = DiscoveryContext(fetcher=fetcher, config=Config(), topic="demo",
                           provider_options={"sources": sources})
    items = _discover("reference", ctx)
    assert len(items) == 1
    [record] = extract_records_from_raw(items[0])
    assert "msg = EmailMessage()" in record.text
    assert "literalinclude" not in record.text
    assert ":lines:" not in record.text
    assert "Included fragment text." in record.text
