"""Shared test fixtures: a local HTTP site (no external network needed)."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

SITE = {
    "/": ("text/html",
          """<!doctype html><html><head><title>Example Docs Home</title></head>
          <body><nav>Home | Docs</nav>
          <h1>Example Documentation</h1>
          <p>Welcome to the example documentation site covering Python
          programming topics with guides and tutorials for learners.</p>
          <a href="/guide.html">Complete Python Guide</a>
          <a href="/tutorial.html">Python Tutorial</a>
          <a href="/private/secret.html">Private area</a>
          </body></html>"""),
    "/robots.txt": ("text/plain",
                    "User-agent: *\nAllow: /\nSitemap: "
                    "http://127.0.0.1:{port}/sitemap.xml\n"),
    "/sitemap.xml": ("application/xml",
                     '<?xml version="1.0" encoding="UTF-8"?>\n'
                     '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                     "  <url><loc>http://127.0.0.1:{port}/guide.html</loc></url>\n"
                     "  <url><loc>http://127.0.0.1:{port}/tutorial.html</loc></url>\n"
                     "</urlset>\n"),
    "/guide.html": ("text/html",
                    """<!doctype html><html><head><title>Complete Python Guide</title>
                    <meta name="description" content="A complete guide to Python programming."></head>
                    <body><nav>Home | Docs | Blog</nav>
                    <article><h1>The Complete Python Guide</h1>
                    <p>Python is an interpreted, high-level programming language created by Guido van Rossum.
                    It emphasizes code readability with significant indentation and supports multiple
                    programming paradigms including procedural, object-oriented and functional styles.</p>
                    <p>List comprehensions provide a concise way to build lists from existing iterables.
                    For example you can square every number in a range with a single expression that
                    replaces a conventional for loop with appends.</p>
                    <pre><code class="language-python">squares = [n * n for n in range(10)]</code></pre>
                    <p>Dictionaries map keys to values and provide average constant time lookups.
                    They are implemented as hash tables and are one of the most used data structures
                    in real Python programs written by developers around the world today.</p>
                    </article><footer>Copyright 2026 Example Site</footer></body></html>"""),
    "/tutorial.html": ("text/html",
                       """<!doctype html><html><head><title>Python Tutorial</title></head>
                       <body><header>Site header</header>
                       <main><h1>Python Tutorial for Beginners</h1>
                       <p>This tutorial teaches Python programming basics from variables and data types
                       through functions, classes and modules. Each chapter includes runnable examples
                       that you can copy into your own editor and execute immediately on any machine.</p>
                       <p>Functions in Python are defined with the def keyword and can accept positional
                       and keyword arguments. They return None unless an explicit return statement is
                       present, and they are first class objects you can pass around freely.</p>
                       <p>Classes bundle state and behavior together. Python classes support inheritance,
                       multiple method resolution order and descriptors which power properties used
                       extensively throughout the standard library of Python itself.</p>
                       </main></body></html>"""),
    "/private/secret.html": ("text/html",
                             "<html><body><p>should be disallowed</p></body></html>"),
}


class _Handler(BaseHTTPRequestHandler):
    port = 0

    def do_GET(self):  # noqa: N802
        if self.path in SITE:
            ctype, body_t = SITE[self.path]
            body = body_t.format(port=self.port).encode()
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture(scope="session")
def local_site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    _Handler.port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
