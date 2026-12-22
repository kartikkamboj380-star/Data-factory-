"""Extraction tests: HTML main content, JSON APIs, plain text."""

from __future__ import annotations

import json

from datafactory.discovery.base import RawItem
from datafactory.extract import extract_main_content, extract_records_from_raw
from datafactory.extract.structured_extract import extract_json_ld

HTML = """<!doctype html><html><head><title>My Page</title>
<meta name="description" content="Page description here"></head>
<body>
<nav>Home | About | Contact | Login</nav>
<aside>Related links</aside>
<article><h1>Understanding Async IO</h1>
<p>Asynchronous I/O allows a program to start an operation and continue
doing other work while the operation completes, which is essential for
network servers that must handle many concurrent connections efficiently
without dedicating a thread to each one of them.</p>
<pre><code class="language-python">async def fetch_all(urls):
    return await asyncio.gather(*(fetch(u) for u in urls))</code></pre>
<p>Event loops schedule coroutines, and awaiting a future suspends the
current coroutine until the result becomes available to the loop.</p>
</article>
<footer>Copyright 2026</footer>
<script>var tracking = 1;</script>
</body></html>"""


def test_html_main_content():
    out = extract_main_content(HTML, url="http://x/p")
    assert "Asynchronous I/O" in out.text
    assert "async def fetch_all" in out.text          # code preserved
    assert "```python" in out.text
    assert "Home | About" not in out.text             # nav removed
    assert "Copyright 2026" not in out.text           # footer removed
    assert "var tracking" not in out.text             # script removed
    assert out.title in ("My Page", "Understanding Async IO")
    assert out.word_count > 30


def test_html_extraction_to_record():
    item = RawItem(url="http://x/p", provider="web",
                   body=HTML.encode(), content_type="text/html")
    recs = extract_records_from_raw(item, topic="async")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.id and rec.source_url == "http://x/p"
    assert rec.topic == "async"
    assert "Asynchronous I/O" in rec.text
    # whichever extractor ran must identify itself honestly
    assert rec.extraction.get("extractor") in ("readability-lite",
                                               "trafilatura")


def test_pypi_full_api_json():
    payload = {
        "info": {
            "name": "demo-pkg", "summary": "A demo package",
            "description": "# Demo\n\n" + "This package does things. " * 40,
            "description_content_type": "text/markdown",
            "license": "MIT", "keywords": "demo test",
            "home_page": "https://demo.example", "version": "1.0",
            "author": "tester", "requires_python": ">=3.9",
        }
    }
    item = RawItem(url="https://pypi.org/pypi/demo-pkg/json", provider="pypi",
                   body=json.dumps(payload).encode(),
                   content_type="application/json")
    recs = extract_records_from_raw(item, topic="demo")
    assert len(recs) == 1
    assert recs[0].title == "demo-pkg"
    assert recs[0].license == "MIT"
    assert "This package does things" in recs[0].text


def test_pypi_slim_json():
    payload = {
        "name": "slim-pkg", "summary": "Slim shape",
        "description": "Long description body. " * 30,
        "description_content_type": "text/plain",
        "license": "Apache-2.0", "keywords": ["a"], "versions": ["1.0"],
    }
    item = RawItem(url="https://pypi.org/pypi/slim-pkg/json", provider="pypi",
                   body=json.dumps(payload).encode(),
                   content_type="application/json")
    recs = extract_records_from_raw(item, topic="slim")
    assert len(recs) == 1
    assert recs[0].license == "Apache-2.0"


def test_npm_json():
    payload = {
        "name": "cool-lib", "description": "Cool library for JS",
        "readme": "# cool-lib\n\n" + "Install with npm and import it. " * 30,
        "keywords": ["cool"], "license": "MIT",
        "versions": ["1.0.0"], "links": {"homepage": "https://cool.dev"},
    }
    item = RawItem(url="https://registry.npmjs.org/cool-lib", provider="npm",
                   body=json.dumps(payload).encode(),
                   content_type="application/json")
    recs = extract_records_from_raw(item, topic="js")
    assert len(recs) == 1
    assert recs[0].title == "cool-lib"
    assert recs[0].license == "MIT"


def test_markdown_passthrough():
    md = "---\ntitle: x\n---\n# Heading\n\n" + "Some docs text here. " * 30
    item = RawItem(url="https://github.com/o/r", provider="github",
                   body=md.encode(), content_type="text/markdown")
    recs = extract_records_from_raw(item, topic="docs")
    assert len(recs) == 1
    assert recs[0].text.startswith("# Heading")  # front matter stripped


def test_empty_and_garbage():
    assert extract_records_from_raw(
        RawItem(url="http://a", provider="web", body=b"",
                content_type="text/html")) == []
    assert extract_records_from_raw(
        RawItem(url="http://a", provider="web", body=b"tiny",
                content_type="text/plain")) == []


def test_long_record_chunked_not_lost():
    from datafactory.extract.normalize import split_record
    from datafactory.records import Record
    big = ("Paragraph about programming topics with useful content. "
           * 30 + "\n\n") * 400
    rec = Record(text=big, source_url="http://x/1", title="Big").finalize()
    parts = split_record(rec, 50_000)
    assert len(parts) > 1
    assert all(len(p.text) <= 50_000 for p in parts)
    assert len({p.id for p in parts}) == len(parts)   # unique chunk ids
    assert "part 1/" in parts[0].title
    assert sum(len(p.text) for p in parts) >= len(big) * 0.99

    small = Record(text="short text", source_url="http://x/2").finalize()
    assert split_record(small, 1000) == [small]


def test_json_ld_extraction():
    html = """<html><head><script type="application/ld+json">
    {"@type": "Article", "headline": "T", "articleBody": "Some body text."}
    </script></head><body></body></html>"""
    objs = extract_json_ld(html)
    assert objs and objs[0]["headline"] == "T"
