#!/usr/bin/env python3
"""Same-sample benchmark: run the DATA FACTORY pipeline on a local fixture.

Usage (from the repo root):

    python3 benchmarks/bench_run.py --pages 400 --out /tmp/bench-new.json

To benchmark an OLDER snapshot of the code on the identical workload:

    git archive 6c276cd | tar -x -C /tmp/df-old
    PYTHONPATH=/tmp/df-old python3 benchmarks/bench_run.py \
        --pages 400 --out /tmp/bench-old.json

The fixture site is generated deterministically (seeded), served over a
local HTTP thread, and crawled with identical settings both times, so the
only variable is the pipeline version.  All reported numbers are measured
in this process — nothing is estimated.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import resource
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VOCAB = """
algorithm argument array async await boolean boundary buffer cache
callback channel chunk class closure compiler comprehension concurrency
constant constructor coroutine debugger decorator delegate dictionary
dispatch enclosure exception executor expression extension factory
framework function generator generic grammar immutable implementation
inheritance instance interface interpreter iterator lambda library
literal memory metadata method middleware modular namespace network
notification object operator optimizer overload parameter parser
pattern pipeline pointer polymorphism predicate procedure promise
protocol proxy query recursion reference reflection registry scope
serializer signature socket statement stream template thread token
transaction tuple variable virtual wrapper
context default element feature filter function generic handler
header index input iterator join key length list loop module name
output package patch plugin pointer prefix process property queue
range record render request response result route runtime sample
schema script segment server session setting source stack statement
test thread title value vector
""".split()


def _word_pool() -> list[str]:
    """Large deterministic pseudo-lexicon so every page has a DISTINCT
    token set (near-dup threshold must not collapse the workload)."""
    base = list(dict.fromkeys(VOCAB))
    pool: list[str] = list(base)
    suffixes = ("ing", "ed", "er", "ers", "s", "able", "ion", "ly",
                "ness", "ment", "al", "ic")
    pool.extend(w + s for w in base for s in suffixes)
    pool.extend(a + b for a in base[:80] for b in base[80:160])
    return list(dict.fromkeys(pool))


_SHARED: list[str] = []
_POOL: list[str] = []


def make_site(pages: int) -> dict[str, tuple[str, bytes]]:
    """Deterministic educational-looking pages with unique content."""
    global _SHARED, _POOL
    _POOL = _word_pool()
    _SHARED = _POOL[:80]           # common core, identical across pages
    site: dict[str, tuple[str, bytes]] = {}
    links = "".join(
        f'<a href="/p/{i}.html">Lesson {i}</a>\n' for i in range(pages))
    site["/"] = ("text/html",
                 ("<!doctype html><html><head><title>Py Academy</title></head>"
                  "<body><nav>Py Academy | Lessons</nav><h1>Python Academy"
                  "</h1><p>Welcome to the Python Academy lesson index for "
                  "students learning programming concepts step by step."
                  f"</p>{links}</body></html>").encode())
    for i in range(pages):
        rng = random.Random(1000 + i)
        unique = rng.sample(_POOL, min(260, len(_POOL)))
        words = _SHARED + unique
        paras = []
        for p in range(6):
            chunk = [words[(p * 70 + j) % len(words)] for j in range(70)]
            # topic keyword + per-page unique token (distinct token sets)
            chunk[0] = "python"
            chunk[1] = f"lessonnumber{i}"
            paras.append(
                "<h2>Section %d of lesson %d</h2>\n<p>%s.</p>"
                % (p + 1, i, " ".join(chunk)))
        html = (
            f"<!doctype html><html><head><title>Lesson {i}</title></head>"
            f"<body><nav>Home | Lessons | About</nav>"
            f"<article><h1>Python Lesson {i}</h1>"
            + "\n".join(paras)
            + "<pre><code>def solve(x):\n    return x * %d\n</code></pre>"
              "<ul><li>practice exercise %d</li><li>quiz question %d</li>"
              "</ul></article>"
              "<footer>Copyright 2026 Py Academy</footer></body></html>"
            % (i + 1, i, i)
        ).encode()
        site[f"/p/{i}.html"] = ("text/html", html)
    return site


class Handler(BaseHTTPRequestHandler):
    site: dict[str, tuple[str, bytes]] = {}
    latency_ms: float = 0.0

    def do_GET(self):  # noqa: N802
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)   # simulated network RTT
        path = self.path.split("?", 1)[0]
        entry = self.site.get(path)
        if entry is None:
            self.send_response(404)
            self.end_headers()
            return
        ctype, body = entry
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=400)
    ap.add_argument("--latency-ms", type=float, default=0.0,
                    help="simulated per-request network latency")
    ap.add_argument("--out", default="bench-results.json")
    ap.add_argument("--workdir", default="/tmp/df-bench-workdir")
    args = ap.parse_args()

    import datafactory
    print(f"datafactory module: {datafactory.__file__}", file=sys.stderr)

    site = make_site(args.pages)
    Handler.site = site
    Handler.latency_ms = args.latency_ms
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    from datafactory.agent.orchestrator import Orchestrator
    from datafactory.config import Config

    cfg = Config()
    cfg.workdir = args.workdir
    cfg.target_size = "500 MB"          # budget never hit: fixture-bound
    cfg.log_level = "WARNING"
    cfg.network.per_host_rps = 1000.0
    cfg.network.per_host_burst = 100
    cfg.network.respect_robots = True
    cfg.network.max_retries = 1
    cfg.network.timeout_seconds = 10
    cfg.crawl.concurrency = 16
    cfg.crawl.max_depth = 1
    cfg.crawl.max_pages_total = args.pages + 5
    cfg.crawl.max_pages_per_host = args.pages + 10   # single-host fixture
    cfg.crawl.fetch_sitemaps = False
    cfg.monitor.progress_interval_seconds = 3600
    cfg.monitor.write_jsonl_log = False
    cfg.export.formats = ["jsonl"]
    cfg.export.hf_compatible = False
    cfg.providers = ["web"]
    cfg.provider_options = {
        "web": {"seed_urls": [f"{base}/"], "use_search": False,
                "max_pages": args.pages + 5, "max_depth": 1},
    }

    import shutil
    shutil.rmtree(args.workdir, ignore_errors=True)

    orch = Orchestrator(cfg, "Create a Python programming dataset")
    wall0 = time.monotonic()
    result = asyncio.run(orch.run())
    wall = time.monotonic() - wall0
    asyncio.run(orch.close())
    server.shutdown()

    wd = Path(args.workdir)
    metrics = {
        "module": str(Path(datafactory.__file__).resolve()),
        "wall_seconds": round(wall, 2),
        "records_exported": result.get("records_exported", 0),
        "exported_bytes": result.get("exported_bytes", 0),
        "raw_bytes": dir_bytes(wd / "stages" / "raw"),
        "extracted_bytes": dir_bytes(wd / "stages" / "extracted"),
        "cleaned_bytes": dir_bytes(wd / "stages" / "cleaned"),
        "export_bytes": dir_bytes(wd / "export"),
        "records_per_sec": round(result.get("records_exported", 0) / wall, 2),
        "mb_per_sec_raw": round(dir_bytes(wd / "stages" / "raw")
                                / 1e6 / wall, 3),
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "status": result.get("status"),
        "pages_served": args.pages + 1,
        "latency_ms": args.latency_ms,
        "tuner_decisions": ((result.get("performance") or {}).get("tuner")
                            or {}).get("decision_count"),
    }
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
