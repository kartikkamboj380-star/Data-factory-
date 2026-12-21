"""Hugging Face actual-row collection tests (spec §3).

Runs against a local HF-shaped HTTP server — no external network.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from datafactory.config import Config, NetworkConfig
from datafactory.discovery import DiscoveryContext
from datafactory.discovery.providers.huggingface_provider import (
    HuggingFaceProvider, parse_rows, pick_row_files, row_to_text)
from datafactory.extract import extract_records_from_raw
from datafactory.formats import convert_task_record, validate_task_record

ANSWER = ("A closure is a function object that remembers access to its "
          "lexical scope even when the function is executed outside that "
          "scope. Inner functions in Python can close over surrounding "
          "variable names and keep them alive as long as the closure lives.")

TRAIN_JSONL = "\n".join(json.dumps({
    "question": "What is a closure in Python?",
    "answer": ANSWER,
}) for _ in range(3)) + "\n"
VAL_CSV = ("question,answer\n"
           + ",".join(['"What is a GIL?"', '"The global interpreter lock '
                     'ensures that only one thread executes Python byte '
                     'code at a time in CPython, simplifying C extensions."'])
           + "\n"
           + ",".join(['"Explain list comprehensions."',
                      '"List comprehensions provide a concise way to build '
                      'lists from existing iterables with readable syntax."'])
           + "\n")

INFO = {
    "id": "demo/alpaca-lite",
    "gated": False,
    "cardData": {"license": "apache-2.0"},
    "siblings": [{"rfilename": "README.md"},
                 {"rfilename": "data/train.jsonl"},
                 {"rfilename": "data/val.csv"},
                 {"rfilename": "LICENSE"}],
}
GATED_INFO = {
    "id": "demo/gated-set",
    "gated": True,
    "cardData": {"license": "cc-by-nc-4.0"},
    "siblings": [{"rfilename": "data/train.jsonl"}],
}

ROUTES: dict[str, tuple[str, bytes]] = {}


class HFHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/datasets":
            q = parse_qs(parsed.query).get("search", [""])[0]
            if "gated" in q:
                body = [GATED_INFO]
            else:
                body = [{"id": "demo/alpaca-lite",
                         "tags": ["license:apache-2.0"], "downloads": 7}]
            return self._ok("application/json",
                            json.dumps(body).encode())
        if path == "/api/datasets/demo/gated-set":
            return self._ok("application/json",
                            json.dumps(GATED_INFO).encode())
        if path == "/api/datasets/demo/alpaca-lite":
            return self._ok("application/json",
                            json.dumps(INFO).encode())
        if path == "/datasets/demo/alpaca-lite/raw/main/README.md":
            return self._ok("text/markdown",
                            b"# Alpaca Lite\nA small instruction dataset.")
        if path == "/datasets/demo/gated-set/raw/main/README.md":
            return self._ok("text/markdown", b"# Gated set")
        if path == "/datasets/demo/alpaca-lite/resolve/main/data/train.jsonl":
            return self._ok("application/jsonl", TRAIN_JSONL.encode())
        if path == "/datasets/demo/alpaca-lite/resolve/main/data/val.csv":
            return self._ok("text/csv", VAL_CSV.encode())
        if path == "/datasets/demo/gated-set/resolve/main/data/train.jsonl":
            return self._ok("application/jsonl", b"{}")
        self.send_response(404)
        self.end_headers()

    def _ok(self, ctype: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture(scope="module")
def hf_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), HFHandler)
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
    fetcher = AsyncFetcher(cfg.network)
    opts.setdefault("endpoint", endpoint)
    opts.setdefault("rows", True)
    return DiscoveryContext(fetcher=fetcher, config=cfg, topic="python",
                            dataset_type="programming",
                            provider_options=opts)


# ---------------------------------------------------------- unit parsers
def test_pick_row_files_filters_and_prioritizes():
    files = pick_row_files([{"rfilename": "README.md"},
                            {"rfilename": "LICENSE"},
                            {"rfilename": "notes.md"},
                            {"rfilename": "data/x.json"},
                            {"rfilename": "data/x.parquet"},
                            {"rfilename": "data/x.csv"}], max_files=3)
    assert files == ["data/x.parquet", "data/x.csv", "data/x.json"]
    assert pick_row_files([{"rfilename": "model.safetensors"}]) == []


def test_parse_rows_jsonl():
    rows = parse_rows("t.jsonl", TRAIN_JSONL.encode(), max_rows=2)
    assert len(rows) == 2
    assert rows[0]["question"].startswith("What is a closure")


def test_parse_rows_csv():
    rows = parse_rows("t.csv", VAL_CSV.encode(), max_rows=10)
    assert len(rows) == 2
    assert "question" in rows[0] and "answer" in rows[0]


def test_parse_rows_json_wrapped():
    payload = json.dumps({"data": [{"a": 1}, {"a": 2}, {"a": 3}]}).encode()
    rows = parse_rows("t.json", payload, max_rows=2)
    assert len(rows) == 2


def test_parse_rows_text_paragraphs():
    text = ("First paragraph about programming concepts that is long enough "
            "to pass the paragraph length filter easily.\n\n"
            "Second paragraph also long enough to be kept as its own row "
            "for the dataset export pipeline.\n\n"
            "tiny")
    rows = parse_rows("t.txt", text.encode(), max_rows=10)
    assert len(rows) == 2
    assert "text" in rows[0]


def test_parse_rows_bad_file_returns_empty():
    assert parse_rows("t.jsonl", b"not json at all", 10) == []
    assert parse_rows("t.json", b"\xff\xfe\x00", 10) == []


def test_row_to_text_qa_and_kv():
    text, q, title = row_to_text({"question": "What is X?", "answer": "Y."})
    assert q == "What is X?" and text == "Y." and title == "What is X?"
    text2, q2, _ = row_to_text({"col1": "alpha", "col2": 42})
    assert q2 == "" and "col1: alpha" in text2 and "col2: 42" in text2


# ------------------------------------------------------- provider (local)
def test_provider_fetches_actual_rows(hf_server):
    ctx = _ctx(hf_server)
    provider = HuggingFaceProvider()

    async def run():
        out = []
        async for item in provider.discover(ctx):
            out.append(item)
        return out

    import asyncio
    items = asyncio.run(run())
    cards = [i for i in items if i.meta.get("kind") == "dataset_card"]
    rows = [i for i in items if i.meta.get("kind") == "dataset_row"]
    assert cards, "dataset card must still be collected"
    assert len(rows) >= 4, f"actual rows must be collected, got {len(rows)}"

    # row provenance: dataset id, file, row index, row counts (spec §3)
    for r in rows[:2]:
        hf = r.meta["hf"]
        assert hf["dataset"] == "demo/alpaca-lite"
        assert hf["file"].endswith((".jsonl", ".csv"))
        assert isinstance(hf["row"], int)
        assert hf["row_counts"][hf["file"]] >= 1
        assert r.meta["license"] == "apache-2.0"
        assert len(r.body) >= 80
    qa_rows = [r for r in rows if r.content_type == "qa"]
    assert qa_rows, "question/answer rows must be marked qa"
    ctx.fetcher.tuner = None
    asyncio.run(ctx.fetcher.close())


def test_gated_dataset_rows_skipped(hf_server):
    ctx = _ctx(hf_server, query="gated")
    provider = HuggingFaceProvider()

    async def run():
        return [i async for i in provider.discover(ctx)]

    import asyncio
    items = asyncio.run(run())
    rows = [i for i in items if i.meta.get("kind") == "dataset_row"]
    assert rows == [], "gated dataset must not yield rows without credentials"
    ctx.fetcher.tuner = None
    asyncio.run(ctx.fetcher.close())


def test_rows_can_be_disabled(hf_server):
    ctx = _ctx(hf_server, rows=False)
    provider = HuggingFaceProvider()

    async def run():
        return [i async for i in provider.discover(ctx)]

    import asyncio
    items = asyncio.run(run())
    assert items and all(i.meta.get("kind") == "dataset_card"
                         for i in items)
    asyncio.run(ctx.fetcher.close())


# ------------------------------------------- row -> record -> task format
def test_row_item_extracts_to_qa_record():
    row_item = None
    provider = HuggingFaceProvider()
    ctx = _ctx("http://127.0.0.1:1")   # unreachable; we build item manually

    async def grab():
        async for item in provider.discover(ctx):
            return item
        return None

    # construct a row item directly (same shape the provider emits)
    from datafactory.discovery.base import RawItem
    text, question, title = row_to_text(
        {"question": "What is a closure?", "answer": ANSWER})
    row_item = RawItem(
        url="http://x/resolve/main/data/train.jsonl#row0",
        provider="huggingface", body=text.encode(),
        content_type="qa",
        meta={"source_id": "demo/alpaca-lite:data/train.jsonl:0",
              "license": "apache-2.0", "title": title, "question": question,
              "kind": "dataset_row",
              "hf": {"dataset": "demo/alpaca-lite", "file": "data/train.jsonl",
                     "row": 0, "file_rows": 3,
                     "row_counts": {"data/train.jsonl": 3}}},
    )
    recs = extract_records_from_raw(row_item, topic="python")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.content_type == "qa"
    assert rec.license == "apache-2.0"
    assert "demo/alpaca-lite" in rec.source_id
    # provider metadata survives into the record for the audit trail
    pm = rec.extraction.get("provider_meta") or {}
    assert "train.jsonl" in str(pm.get("source_id", "")) or "hf" in str(pm)

    task, fmt = convert_task_record(rec)
    assert fmt == "qa"
    assert "?" in task["question"]
    assert task["evidence_status"] in ("verified", "likely", "uncertain")
    assert validate_task_record(task, fmt) == []
    del ctx, grab
