"""Repeatable local benchmark — measures the engine, never the network.

Builds a deterministic synthetic corpus (markdown tutorials with code blocks,
QA pages, deliberately duplicated/contaminated/gibberish decoys), then runs
the real extraction -> cleaning -> verification -> export pipeline and
reports per-stage wall time, records/sec, MB/sec, accepted VERIFIED/sec and
storage.  No network access, no LLM, no GPU — reproducible on any machine.

Profiles: ``standard`` (balanced policy), ``fast`` (cheaper early filters),
``strict`` (same pipeline, strict export gate).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .clean import CleanPipeline
from .config import QualityConfig
from .discovery.base import RawItem
from .extract import extract_records_from_raw
from .quality import Verifier, admission_check, policy_from_config
from .records import Record
from .schemas import validate_record
from .storage.chunkstore import DedupIndex, StageWriter

PROFILES = ("standard", "fast", "strict")


# ------------------------------------------------------------ corpus maker
def _tutorial(i: int, lang: str = "python") -> str:
    topics = [
        ("reverse a linked list", """```python
class Node:
    def __init__(self, value):
        self.value = value
        self.next = None

def reverse_list(head):
    prev = None
    current = head
    while current:
        nxt = current.next
        current.next = prev
        prev = current
        current = nxt
    return prev
```"""),
        ("binary search", """```python
def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
```"""),
        ("fibonacci with memoization", """```python
from functools import lru_cache

@lru_cache(maxsize=None)
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)
```"""),
    ][i % 3]
    title, code = topics
    extras = (
        f"Variant {i} notes: for input sizes above 10**{i % 9} elements the "
        f"constant factors start to dominate, so measuring on your workload "
        f"matters more than asymptotic analysis alone. Iteration {i} also "
        f"covers the edge case where the input container is empty or holds a "
        f"single element, and how the algorithm behaves with duplicate keys "
        f"or negative indices in practice."
    )
    return (
        f"# Python Tutorial {i}: How to {title}\n\n"
        f"This tutorial explains how to {title} in {lang} with a complete, "
        f"runnable example. The approach works for beginners and shows every "
        f"step of the algorithm with plain reasoning before the code block.\n\n"
        f"{code}\n\n"
        f"The function above handles the common edge cases and runs in the "
        f"documented complexity. You can paste it into an interpreter and "
        f"verify the outputs on your own machine for practice.\n\n"
        f"{extras}\n"
    )


def _qa_doc(i: int) -> str:
    variant = (f"Follow-up note {i}: applications of this concept appear in "
               f"areas {i} such as caching, scheduling and data pipelines, "
               f"and the trade-offs differ based on memory versus latency "
               f"requirements in production systems today.")
    qs = [
        ("What is a Python dictionary used for?",
         "A dictionary maps keys to values and provides average constant-time "
         "lookups. It is implemented as a hash table and is one of the most "
         "used data structures in Python programs."),
        ("How does garbage collection work in Java?",
         "Java's garbage collector reclaims memory of objects that are no "
         "longer reachable. The JVM tracks references and periodically "
         "compacts the heap to reduce fragmentation."),
        ("What is the difference between let and var in JavaScript?",
         "let is block-scoped and not hoisted to the top of the block, while "
         "var is function-scoped and hoisted. let therefore avoids a class "
         "of bugs caused by accidental reuse of a variable name."),
    ][i % 3]
    return (f"## {qs[0]}\n\n{qs[1]}\n\n{variant}\n")


def _dataset_card(i: int) -> str:
    return (
        "# Dataset card for example-corpus-42\n\nThis dataset card describes "
        "the dataset created by our team. license: cc-by-4.0\n"
        "task_categories: text-generation\nsize_categories: 10K<n<100K\n"
        "Use the datasets library: load_dataset('example-corpus-42') and "
        "split into train split and validation split for evaluation.\n"
        "How to use this dataset: pip install datasets then run the loader "
        "snippet. Citation needed for the benchmark results.\n")


def _gibberish(i: int) -> str:
    import random
    rng = random.Random(i)
    words = ["xq7", "zz!", "q1", "#wq", "!!!", "0x2f"]
    return " ".join(rng.choice(words) for _ in range(200))


def build_corpus(n_docs: int = 400) -> list[RawItem]:
    """Deterministic synthetic raw corpus (about 1.5 KB per document)."""
    items: list[RawItem] = []
    for i in range(n_docs):
        kind = i % 7
        if kind in (0, 1, 2, 3):
            body, ctype = _tutorial(i), "text/markdown"
            url = f"http://fixture.local/tutorials/{i}"
        elif kind == 4:
            body, ctype = _qa_doc(i), "text/markdown"
            url = f"http://fixture.local/qa/{i}"
        elif kind == 5:
            body, ctype = _dataset_card(i), "text/markdown"
            url = f"http://fixture.local/hf/dataset-{i}"
        else:
            body, ctype = _gibberish(i), "text/plain"
            url = f"http://fixture.local/spam/{i}"
        # half the corpus is API-shaped (primary source, license known ->
        # VERIFIED under strict), half is open-web (LIKELY without
        # corroboration) so every quality profile exercises its real gate
        if kind in (0, 1, 2, 3):
            provider, source_id = "pypi", f"pkg-{i}"
        else:
            provider, source_id = "web", f"doc-{i}"
        items.append(RawItem(url=url, provider=provider, body=body.encode(),
                             content_type=ctype,
                             meta={"source_id": source_id,
                                   "status": 200,
                                   "license": "MIT" if kind != 5 else "",
                                   "title": f"Fixture doc {i}"}))
    return items


# ------------------------------------------------------------------ runner
def run_benchmark(profile: str = "standard",
                  out: Path | None = None,
                  n_docs: int = 400) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown benchmark profile {profile!r}")
    started = time.monotonic()
    workdir = Path(tempfile.mkdtemp(prefix="df-bench-"))
    timings: dict[str, float] = {}
    counts: dict[str, int] = {}
    try:
        corpus = build_corpus(n_docs)
        counts["corpus_docs"] = len(corpus)
        corpus_bytes = sum(len(it.body) for it in corpus)
        counts["corpus_bytes"] = corpus_bytes

        # ---- extract
        t0 = time.monotonic()
        extracted: list[Record] = []
        for item in corpus:
            extracted.extend(extract_records_from_raw(item, "python"))
        timings["extract"] = time.monotonic() - t0
        counts["extracted_records"] = len(extracted)

        # ---- clean
        qcfg = QualityConfig()
        if profile == "fast":
            qcfg.enable_contradiction_check = False
            qcfg.minhash_num_perm = 32
            qcfg.minhash_bands = 8
        t0 = time.monotonic()
        pipeline = CleanPipeline(qcfg, DedupIndex(workdir / "dedup.sqlite"),
                                 topic_keywords=["python"],
                                 min_relevance=0.0)
        cleaned: list[Record] = []
        rejected = 0
        parents_kept = 0
        for i in range(0, len(extracted), 100):
            result = pipeline.process(extracted[i:i + 100])
            cleaned.extend(result.kept)
            rejected += len(result.rejected)
            parents_kept += result.stats.get("kept", 0)
        timings["clean"] = time.monotonic() - t0
        counts["cleaned_records"] = len(cleaned)      # typed children
        counts["clean_parents_kept"] = parents_kept   # consumed parents
        counts["clean_rejected"] = rejected
        # invariant (parents): extracted == parents_kept + rejected
        assert (parents_kept + rejected) == len(extracted)

        # ---- verify
        t0 = time.monotonic()
        verifier = Verifier(qcfg, workdir / "verify.sqlite")
        verifier.index_facts(cleaned)
        for rec in cleaned:
            verifier.verify_one(rec)
        timings["verify"] = time.monotonic() - t0
        summary = verifier.summary.to_dict()
        counts["verified"] = summary["verified"]
        counts["likely"] = summary["likely"]
        counts["uncertain"] = summary["uncertain"]
        counts["invalid"] = summary["invalid"]
        verifier.close()

        # ---- export (policy gate + schema validation)
        t0 = time.monotonic()
        policy = policy_from_config(
            "strict" if profile == "strict" else "balanced")
        exported: list[Record] = []
        quarantined = 0
        for rec in cleaned:
            ok, _reasons = admission_check(rec, policy)
            if ok and not validate_record(rec):
                exported.append(rec)
            else:
                quarantined += 1
        export_dir = workdir / "export"
        export_dir.mkdir(exist_ok=True)
        shard = StageWriter(export_dir, 64 * 1024 * 1024)
        for rec in exported:
            shard.write_record(rec)
        shard.close()
        timings["export"] = time.monotonic() - t0
        counts["exported_records"] = len(exported)
        counts["quarantined"] = quarantined

        total_bytes = sum(p.stat().st_size for p in export_dir.rglob("*")
                          if p.is_file())
        counts["export_bytes"] = total_bytes
        wall = time.monotonic() - started
        result = {
            "profile": profile,
            "wall_seconds": round(wall, 3),
            "stage_seconds": {k: round(v, 4) for k, v in timings.items()},
            "counts": counts,
            "throughput": {
                "docs_per_second": round(len(corpus) / max(wall, 1e-9), 1),
                "extracted_per_second": round(
                    counts["extracted_records"] / max(timings["extract"], 1e-9),
                    1),
                "cleaned_per_second": round(
                    counts["extracted_records"] / max(timings["clean"], 1e-9),
                    1),
                "verified_per_second": round(
                    counts["cleaned_records"] / max(timings["verify"], 1e-9),
                    1),
                "mb_per_second_raw": round(
                    (corpus_bytes / 1e6) / max(wall, 1e-9), 2),
                "verified_accepted_per_second": round(
                    counts["exported_records"] / max(wall, 1e-9), 1),
            },
            "quality": summary,
            "hardware": _hardware(),
        }
        if out:
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                           encoding="utf-8")
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _hardware() -> dict[str, Any]:
    import os
    import platform
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }
    try:
        import resource
        info["peak_rss_mb"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:  # pragma: no cover
        pass
    return info
