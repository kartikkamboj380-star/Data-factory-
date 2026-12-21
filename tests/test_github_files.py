"""GitHub actual source-file collection tests (spec §3, §10)."""

from __future__ import annotations

import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from datafactory.config import Config, NetworkConfig
from datafactory.discovery import DiscoveryContext
from datafactory.discovery.base import RawItem
from datafactory.discovery.providers.github_provider import (
    GithubProvider, ext_language, is_secret_path, iter_tarball_files,
    select_source_files)
from datafactory.extract import extract_records_from_raw
from datafactory.formats import convert_task_record, validate_task_record

CS_PROGRAM = """using System;

namespace Demo
{
    // A minimal C# program demonstrating classes and async entry points.
    public class Program
    {
        public static async Task<int> Main(string[] args)
        {
            var engine = new Engine();
            await engine.RunAsync(args);
            return 0;
        }
    }

    public class Engine
    {
        public async Task RunAsync(string[] args)
        {
            Console.WriteLine("starting {0} tasks", args.Length);
            await Task.Yield();
        }
    }
}
"""

CS_LIB = """using System.Collections.Generic;

namespace Demo
{
    // Simple generic stack implementation used by the demo engine.
    public class Stack<T>
    {
        private readonly List<T> _items = new List<T>();

        public void Push(T item) => _items.Add(item);

        public T Pop()
        {
            var last = _items[_items.Count - 1];
            _items.RemoveAt(_items.Count - 1);
            return last;
        }

        public int Count => _items.Count;
    }
}
"""


def _tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        add("cs-demo-main/src/Program.cs", CS_PROGRAM.encode())
        add("cs-demo-main/src/Stack.cs", CS_LIB.encode())
        add("cs-demo-main/README.md",
            b"# CS Demo\nA tiny C# demo repository with examples.\n")
        add("cs-demo-main/bin/App.dll", b"MZ\x00\x01binary")
        add("cs-demo-main/obj/gen.g.cs", b"// generated\n")
        add("cs-demo-main/node_modules/lib/index.js", b"module.exports=1;")
        add("cs-demo-main/.env", b"SECRET_KEY=abc")
        add("cs-demo-main/src/key.pem", b"-----BEGIN PRIVATE KEY-----")
        add("cs-demo-main/assets/logo.png",
            b"\x89PNG\x00\x00\x00binaryimage")
        add("cs-demo-main/src/App.min.js", b"var a=1;")
    return buf.getvalue()


REPO = {"full_name": "demo/cs-demo", "name": "cs-demo",
        "html_url": "https://github.com/demo/cs-demo",
        "description": "Tiny C# demo repository",
        "default_branch": "main",
        "stargazers_count": 42,
        "language": "C#",
        "license": {"spdx_id": "MIT"},
        "topics": ["csharp", "education"]}


class GHHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/search/repositories":
            q = parse_qs(parsed.query).get("q", [""])[0]
            if "unreachable" in q:
                return self._ok("application/json", b"{}")
            body = {"total_count": 1, "items": [REPO]}
            return self._ok("application/json", json.dumps(body).encode())
        if parsed.path == "/repos/demo/cs-demo/readme":
            return self._ok("text/markdown",
                            b"# CS Demo\nA tiny C# demo repository.\n")
        if parsed.path == "/demo/cs-demo/tar.gz/main":
            return self._ok("application/gzip", _tarball())
        self.send_response(404)
        self.end_headers()

    def _ok(self, ctype: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def gh_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), GHHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _ctx(endpoint: str, **opts) -> DiscoveryContext:
    cfg = Config()
    cfg.network = NetworkConfig(per_host_rps=1000, per_host_burst=100,
                                respect_robots=False, max_retries=1,
                                timeout_seconds=5)
    from datafactory.collect.fetcher import AsyncFetcher
    opts.setdefault("api_endpoint", endpoint)
    opts.setdefault("codeload_endpoint", endpoint)
    opts.setdefault("max_results", 1)
    return DiscoveryContext(fetcher=AsyncFetcher(cfg.network), config=cfg,
                            topic="csharp", dataset_type="programming",
                            provider_options=opts)


# -------------------------------------------------------------- pure logic
def test_select_source_files_rules():
    entries = [
        ("src/Program.cs", 1000),
        ("src/App.min.js", 10),
        ("bin/out.cs", 100),
        ("node_modules/x.cs", 100),
        (".env", 10),
        ("src/key.pem", 100),
        ("src/huge.cs", 10_000_000),
        ("src/empty.cs", 0),
        ("docs/guide.md", 500),
    ]
    out = select_source_files(entries, max_files=10)
    assert out == ["docs/guide.md", "src/Program.cs"]
    # max_files caps
    assert len(select_source_files(entries, max_files=1)) == 1


def test_is_secret_path():
    assert is_secret_path("repo/.env")
    assert is_secret_path("repo/config/.env.local")
    assert is_secret_path("keys/id_rsa")
    assert is_secret_path("certs/server.pem")
    assert not is_secret_path("src/Program.cs")
    assert not is_secret_path("src/envelope.cs")


def test_ext_language():
    assert ext_language("a/b/Program.cs") == "csharp"
    assert ext_language("main.py") == "python"
    assert ext_language("README.md") == "markdown"
    assert ext_language("x.bin") == ""


def test_iter_tarball_files_filters():
    files = iter_tarball_files(_tarball(), (".cs", ".md", ".js"),
                               {"bin", "obj", "node_modules"},
                               max_files=10, max_file_bytes=262_144)
    paths = [p for p, _ in files]
    assert "src/Program.cs" in paths
    assert "src/Stack.cs" in paths
    assert "README.md" in paths
    assert not any(p.startswith("bin/") or p.startswith("obj/")
                   or "node_modules" in p for p in paths)
    assert not any(p.endswith((".env", ".pem")) for p in paths)
    # binary png excluded (NUL bytes), min.js excluded
    assert not any(p.endswith((".png", ".min.js")) for p in paths)


def test_iter_tarball_files_caps_and_garbage():
    files = iter_tarball_files(_tarball(), (".cs", ".md"),
                               {"bin", "obj", "node_modules"},
                               max_files=1, max_file_bytes=262_144)
    assert len(files) == 1
    assert iter_tarball_files(b"not a tarball", (".cs",), set(),
                              5, 1000) == []


# ---------------------------------------------------------- provider (local)
def test_provider_collects_actual_cs_files(gh_server):
    ctx = _ctx(gh_server)
    provider = GithubProvider()

    async def run():
        return [i async for i in provider.discover(ctx)]

    import asyncio
    items = asyncio.run(run())
    kinds = [i.meta.get("kind") for i in items]
    assert "repo_readme" in kinds
    cs_items = [i for i in items if i.meta.get("kind") == "source_file"
                and i.meta.get("path", "").endswith(".cs")]
    assert len(cs_items) == 2, "actual .cs files must be collected"
    for it in cs_items:
        assert it.content_type == "code"
        assert it.meta["language"] == "csharp"
        assert it.meta["license"] == "MIT"
        assert "demo/cs-demo:" in it.meta["source_id"]
        assert it.meta["stars"] == 42
    # no build output / vendored / secrets leaked
    for it in items:
        path = str(it.meta.get("path", ""))
        assert "bin/" not in path and "obj/" not in path
        assert "node_modules" not in path
        assert not path.endswith((".env", ".pem", ".dll"))
    asyncio.run(ctx.fetcher.close())


def test_fetch_files_can_be_disabled(gh_server):
    ctx = _ctx(gh_server, fetch_files=False)
    provider = GithubProvider()

    async def run():
        return [i async for i in provider.discover(ctx)]

    import asyncio
    items = asyncio.run(run())
    assert items and all(i.meta.get("kind") == "repo_readme" for i in items)
    asyncio.run(ctx.fetcher.close())


# -------------------------------------------------- .cs file -> task record
def test_cs_file_becomes_code_task_record():
    from datafactory.discovery.providers.github_provider import (
        ext_language as _lang)
    path = "src/Program.cs"
    item = RawItem(
        url="https://github.com/demo/cs-demo/blob/main/src/Program.cs",
        provider="github", body=CS_PROGRAM.encode(),
        content_type="code",
        meta={"source_id": f"demo/cs-demo:{path}", "license": "MIT",
              "title": f"demo/cs-demo/{path}", "language": _lang(path),
              "path": path, "kind": "source_file", "stars": 42},
    )
    recs = extract_records_from_raw(item, topic="csharp")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.content_type == "code"
    assert rec.license == "MIT"

    task, fmt = convert_task_record(rec)
    assert fmt == "code"
    assert task["language"] == "csharp"
    assert "class Program" in task["code"]
    assert validate_task_record(task, fmt) == []
