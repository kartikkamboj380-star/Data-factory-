"""Provider tests for the v0.3 connectors, all against local fixture servers.

Covers: GitLab (search + README candidates + auth header), crates.io,
NuGet, Maven Central, and Hugging Face STREAMING rows (pagination cursors,
gated 401 handling, card fallback).  No external network is used.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from datafactory.collect.fetcher import AsyncFetcher
from datafactory.config import NetworkConfig
from datafactory.discovery import get_provider, load_all_providers
from datafactory.discovery.base import DiscoveryContext


class MockAPI(BaseHTTPRequestHandler):
    """One mock server implementing all fixture APIs (path-dispatched)."""

    def log_message(self, *a):  # silence test output
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server API)
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        # ---------------- GitLab API v4
        if path == "/api/v4/projects":
            if self.headers.get("PRIVATE-TOKEN") == "good-token":
                self._json([
                    {"id": 1, "path_with_namespace": "grp/proj",
                     "name": "proj", "description": "A Rust allocator test",
                     "default_branch": "main", "star_count": 12,
                     "visibility": "public"},
                ])
            else:
                self._json([], 200)
        elif path.startswith("/api/v4/projects/1/repository/files/"):
            name = path.rsplit("/", 1)[-1]
            if name == "README.md":
                content = base64.b64encode(
                    b"# GitLab Fixture\n\nThis project documents a Rust "
                    b"allocator with examples and tests for learning "
                    b"systems programming concepts.\n" * 5).decode()
                self._json({"content": content, "encoding": "base64"})
            else:
                self._json({"message": "404 File Not Found"}, 404)
        elif path.startswith("/api/v4/projects/"):
            self._json([], 200)

        # ---------------- crates.io
        elif path == "/api/v1/crates":
            self._json({"crates": [
                {"name": "alloc-fix", "description": "A custom allocator "
                 "implementation for learning Rust systems programming",
                 "repository": "https://example.org/alloc-fix",
                 "documentation": "https://docs.rs/alloc-fix",
                 "downloads": 1000},
                {"name": "no-desc", "description": ""},
            ]})
        elif path.startswith("/api/v1/crates/alloc-fix"):
            self._json({"crate": {"name": "alloc-fix"},
                        "versions": [{"license": "MIT OR Apache-2.0"}]})

        # ---------------- NuGet
        elif path == "/query":
            self._json({"data": [
                {"id": "RustLike.Collections",
                 "description": "High-performance immutable collections for "
                                ".NET with allocation benchmarks and usage "
                                "examples for production workloads.",
                 "summary": "Immutable collections",
                 "licenseExpression": "MIT",
                 "projectUrl": "https://example.org/nuget-fixture",
                 "totalDownloads": 5000, "version": "2.1.0"},
            ]})

        # ---------------- Maven Central
        elif path == "/solrsearch/select":
            self._json({"response": {"docs": [
                {"id": "org.example:core-lib",
                 "description": "Core library demonstrating JVM concurrency "
                                "patterns with documented examples and "
                                "comprehensive unit tests for learners.",
                 "groupId": "org.example", "artifactId": "core-lib",
                 "latestVersion": "1.4.2"},
            ]}})

        # ---------------- Hugging Face Hub + datasets-server
        elif path == "/api/datasets":
            self._json([
                {"id": "user/qa-fixture", "downloads": 500, "likes": 42,
                 "tags": ["license:mit", "task_categories:question-answering"]},
                {"id": "user/gated-fixture", "downloads": 10, "likes": 1,
                 "tags": ["license:cc-by-nc-4.0"]},
            ])
        elif path.startswith("/datasets/user/qa-fixture/raw/"):
            body = (b"# qa-fixture card\n\nA question-answering dataset "
                    b"fixture with license: mit and usage notes.\n")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path.startswith("/datasets/user/gated-fixture/raw/"):
            self._json({"error": "Access denied"}, 401)
        elif path == "/splits":
            ds = qs.get("dataset", [""])[0]
            if ds == "user/qa-fixture":
                self._json({"splits": [
                    {"config": "default", "split": "train"},
                    {"config": "default", "split": "validation"},
                ]})
            else:
                self._json({"error": "gated"}, 401)
        elif path == "/rows":
            ds = qs.get("dataset", [""])[0]
            offset = int(qs.get("offset", ["0"])[0])
            length = int(qs.get("length", ["100"])[0])
            if ds != "user/qa-fixture":
                self._json({"error": "gated dataset"}, 401)
                return
            total = 250
            rows = [{"row_idx": offset + i,
                     "row": {"question": f"What is fact {offset + i}?",
                             "answer": ("Fact " + str(offset + i)) * 6}}
                    for i in range(min(length, max(0, total - offset)))]
            self._json({"rows": rows})

        # ---------------- local rows for bounded-memory test
        elif path == "/bigrows":
            offset = int(qs.get("offset", ["0"])[0])
            length = int(qs.get("length", ["100"])[0])
            rows = [{"row_idx": offset + i,
                     "row": {"text": ("row content " + str(offset + i)) * 10}}
                    for i in range(min(length, 100))]
            self._json({"rows": rows})
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def api_base():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockAPI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _ctx(api_base, topic="Rust systems programming", **opts):
    load_all_providers()
    fetcher = AsyncFetcher(NetworkConfig(per_host_rps=1000, per_host_burst=50,
                                         max_retries=0, timeout_seconds=5,
                                         respect_robots=False))
    opts.setdefault("base_url", api_base)
    return (DiscoveryContext(fetcher=fetcher, config=None, topic=topic,
                             provider_options=opts), fetcher)


def _collect(provider_name, ctx):
    provider = get_provider(provider_name)

    async def go():
        try:
            return [item async for item in provider.discover(ctx)]
        finally:
            await ctx.fetcher.close()

    return asyncio.run(go())


# ----------------------------------------------------------------- GitLab
def test_gitlab_discovers_projects_and_readme(api_base, monkeypatch):
    monkeypatch.setenv("GITLAB_TOKEN", "good-token")
    ctx, _f = _ctx(api_base)
    items = _collect("gitlab", ctx)
    assert items, "gitlab provider must yield the fixture project README"
    item = items[0]
    assert item.provider == "gitlab"
    assert b"GitLab Fixture" in item.body
    assert item.meta["source_id"] == "grp/proj"


def test_gitlab_without_token_yields_public_only(api_base, monkeypatch):
    monkeypatch.delenv("GITLAB_TOKEN", raising=False)
    monkeypatch.delenv("GL_TOKEN", raising=False)
    ctx, _f = _ctx(api_base)
    items = _collect("gitlab", ctx)
    assert items == []      # mock returns [] for anonymous users


# -------------------------------------------------------------- ecosystems
def test_crates_io_provider(api_base):
    ctx, _f = _ctx(api_base)
    items = _collect("crates", ctx)
    assert len(items) == 1          # the no-description crate is skipped
    slim = json.loads(items[0].body)
    assert slim["name"] == "alloc-fix"
    assert "allocator" in slim["description"]
    assert slim["license"] == "MIT OR Apache-2.0"


def test_nuget_provider(api_base):
    ctx, _f = _ctx(api_base, topic="C# collections")
    items = _collect("nuget", ctx)
    assert len(items) == 1
    slim = json.loads(items[0].body)
    assert slim["name"] == "RustLike.Collections"
    assert slim["license"] == "MIT"


def test_maven_provider(api_base):
    ctx, _f = _ctx(api_base, topic="Java concurrency")
    items = _collect("maven", ctx)
    assert len(items) == 1
    slim = json.loads(items[0].body)
    assert slim["name"] == "org.example:core-lib"


# ---------------------------------------------------- Hugging Face streaming
def test_hf_streams_rows_incrementally(api_base):
    ctx, _f = _ctx(api_base, stream_rows=True, rows_per_dataset=120,
                   hub_base_url=api_base, splits_base_url=api_base,
                   rows_base_url=api_base)
    items = _collect("huggingface", ctx)
    assert items, "streaming rows must be produced"
    streamed = [it for it in items if it.meta.get("streamed")]
    assert streamed, "the open fixture dataset must stream rows"
    assert all(it.meta["source_id"] == "user/qa-fixture" for it in streamed)
    # pagination: 120 rows requested in 100-row pages => rows from page 2 too
    assert len(streamed) == 120
    texts = [json.loads(it.body)["text"] for it in streamed]
    assert all(len(t) > 20 for t in texts)
    # the gated dataset contributes only its card, never fake rows
    cards = [it for it in items if not it.meta.get("streamed")]
    assert all("gated-fixture" in it.meta["source_id"] for it in cards)


def test_hf_gated_dataset_falls_back_to_card(api_base, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ctx, _f = _ctx(api_base, stream_rows=True, rows_per_dataset=500,
                   hub_base_url=api_base, splits_base_url=api_base,
                   rows_base_url=api_base)
    items = _collect("huggingface", ctx)
    # gated dataset: no rows, but the card still came through (401 card body
    # fallback keeps metadata-only provenance)
    assert items
    streamed = [it for it in items if it.meta.get("streamed")]
    assert all(it.meta["source_id"] == "user/qa-fixture" for it in streamed)


def test_hf_streaming_respects_max_rows(api_base):
    ctx, _f = _ctx(api_base, stream_rows=True, rows_per_dataset=50,
                   hub_base_url=api_base, splits_base_url=api_base,
                   rows_base_url=api_base)
    items = _collect("huggingface", ctx)
    streamed = [it for it in items if it.meta.get("streamed")]
    assert len(streamed) == 50       # exactly the requested budget
