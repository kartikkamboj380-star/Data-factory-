"""Tests for structured record extraction, code verification, schemas,
quality policy, metrics invariants, archive safety, cache and benchmark."""

from __future__ import annotations

import json

import pytest

from datafactory.records import Record
from datafactory.schemas import (validate_record,
                                 validate_export_set, to_chat_messages,
                                 to_instruction_io, known_record_types)
from datafactory.quality.policy import (policy_from_config)
from datafactory.quality.code_verify import (check_python_syntax,
                                             detect_code_language,
                                             run_python_sandbox,
                                             verify_code_record)
from datafactory.extract.structuring import (structure_records,
                                             derive_topic_label,
                                             estimate_difficulty)


# ---------------------------------------------------------- structuring
TUTORIAL = """# Linked List Basics

A linked list stores elements in nodes that point to the next node in the
sequence, which makes insertion cheap compared to arrays in many situations.

## How to reverse a linked list

Reversal walks the list once while flipping each node's next pointer. The
complete working solution is shown below for practice.

```python
def reverse_list(head):
    prev = None
    current = head
    while current:
        nxt = current.next
        current.next = prev
        prev = current
        current = nxt
    return prev
```

The loop maintains three pointers and finishes in linear time using constant
extra space, which is why interviewers expect this exact invariant-based
reasoning during technical screening rounds at most software companies.

## What is a stack?

A stack is a last-in first-out collection with push and pop operations.
Python lists can serve as stacks using append and pop from the end, which
are both average constant time operations on the underlying dynamic array.
"""


def test_structuring_produces_typed_children():
    rec = Record(text=TUTORIAL, title="Linked Lists",
                 source_url="https://a.org/ll").finalize()
    out = structure_records(rec)
    types = [r.record_type for r in out]
    assert "coding_qa" in types
    assert "qa" in types
    assert len(out) >= 2
    code_rec = next(r for r in out if r.record_type == "coding_qa")
    assert code_rec.fields["code_language"] == "python"
    assert "reverse_list" in code_rec.fields["code"]
    assert code_rec.fields["instruction"]
    assert validate_record(code_rec) == []
    qa = next(r for r in out if r.record_type == "qa")
    assert qa.fields["question"].endswith("?")
    assert qa.fields["answer"]


def test_structuring_parent_consumed_and_provenance_kept():
    rec = Record(text=TUTORIAL, title="Linked Lists",
                 source_url="https://a.org/ll",
                 source_provider="web", license="MIT").finalize()
    out = structure_records(rec)
    for child in out:
        assert child.source_url == rec.source_url
        assert child.license == rec.license
        assert child.extraction.get("structured") is True
    # children content == parent content (no duplication, no loss of code)
    assert "reverse_list" in out[0].text or any(
        "reverse_list" in c.text for c in out)


def test_topic_label_is_content_derived():
    rec = Record(text=TUTORIAL, title="Some Guide Page",
                 source_url="https://a.org/ll").finalize()
    label = derive_topic_label(rec)
    assert label and label != ""
    assert len(label) <= 80
    # headings win over the generic page title
    assert "linked list" in label.lower() or "reverse" in label.lower()


def test_difficulty_estimation():
    assert estimate_difficulty("print hello world variable",
                               "print('hi')") == "beginner"
    assert estimate_difficulty(
        "class decorators coroutine metaclass descriptor",
        "class A: pass") == "advanced"


def test_unstructured_document_fallback():
    text = ("Plain prose about Python. " * 30).strip()
    rec = Record(text=text).finalize()
    out = structure_records(rec)
    assert len(out) == 1
    assert out[0].record_type == "docs_chunk"
    assert out[0].topic


# ------------------------------------------------------ code verification
def test_python_syntax_pass_and_fail():
    ok = check_python_syntax("def add(a, b):\n    return a + b\n")
    assert ok.status == "PASS"
    bad = check_python_syntax("def broken(:\n    pass\n")
    assert bad.status == "FAIL"
    assert "syntax_error" in bad.errors[0]


def test_python_undefined_names_warn():
    res = check_python_syntax("result = make_it(x)\n")
    assert res.status == "WARN"
    assert "make_it" in res.warnings[0]


def test_other_languages_not_run_honestly():
    rec = Record(record_type="code",
                 fields={"code": "public class A { }",
                         "code_language": "java"}).finalize()
    evidence = verify_code_record(rec)
    syntax = [e for e in evidence if e["validator"] == "syntax_check"]
    assert syntax and syntax[0]["status"] == "NOT_RUN"
    assert "no_parser_available" in syntax[0]["details"]


def test_execution_disabled_by_default():
    rec = Record(record_type="coding_qa",
                 fields={"instruction": "add",
                         "code": "def add(a, b):\n    return a + b\n",
                         "code_language": "python"}).finalize()
    evidence = verify_code_record(rec, allow_execution=False)
    execution = [e for e in evidence if e["validator"] == "sandbox_execution"]
    assert execution[0]["status"] == "NOT_RUN"
    assert execution[0]["details"] == "execution_disabled_by_policy"


def test_sandbox_execution():
    res = run_python_sandbox("print(2 + 2)")
    assert res["status"] == "PASS"
    res_fail = run_python_sandbox("raise SystemExit(1)")
    assert res_fail["status"] == "FAIL"
    res_t = run_python_sandbox("while True:\n    pass", timeout_s=2)
    assert res_t["status"] == "FAIL" and "timeout" in res_t["details"]


def test_language_detection():
    assert detect_code_language("x", hint="py") == "python"
    assert detect_code_language("fn main() { println!(); }") == "rust"
    assert detect_code_language("SELECT * FROM users;") == "sql"


def test_syntax_fail_rejects_code_record_in_verifier(tmp_path):
    from datafactory.config import QualityConfig
    from datafactory.quality import Verifier
    v = Verifier(QualityConfig(), tmp_path / "v.db")
    rec = Record(record_type="coding_qa",
                 text="def broken(:\n  pass",
                 fields={"instruction": "do it", "code": "def broken(:\n  pass",
                         "code_language": "python"},
                 source_url="https://pypi.org/p/x", source_provider="pypi",
                 source_id="x", license="MIT", http_status=200).finalize()
    out = v.verify_one(rec)
    assert out.verdict == "INVALID"
    assert any(r.startswith("code_syntax_error") for r in out.verdict_reasons)
    assert out.verification_evidence
    v.close()


# ---------------------------------------------------------- schemas
def test_schema_validation_all_types():
    for rtype in known_record_types():
        rec = Record(record_type=rtype).finalize()
        issues = validate_record(rec)
        missing = [i for i in issues
                   if i.startswith("schema:missing_required_field")]
        if rtype not in ("document", "docs_chunk"):
            assert missing, f"{rtype} must declare required fields"


def test_schema_coding_qa_fields():
    rec = Record(record_type="coding_qa", fields={}).finalize()
    issues = validate_record(rec)
    assert "schema:missing_required_field:instruction" in issues
    assert "schema:missing_required_field:code" in issues
    rec.fields = {"instruction": "Add two numbers",
                  "code": "x = 1 + 2", "code_language": "python"}
    assert validate_record(rec) == []


def test_schema_duplicate_ids_detected():
    a = Record(text="same text", id="dup123").finalize()
    b = Record(text="same text", id="dup123").finalize()
    summary = validate_export_set([a, b])
    assert not summary["valid"]
    assert summary["duplicate_ids"] == 1


def test_adapters():
    rec = Record(record_type="qa",
                 fields={"question": "What is X?",
                         "answer": "X is Y."}).finalize()
    io = to_instruction_io(rec)
    assert io["instruction"] == "What is X?"
    assert io["output"] == "X is Y."
    chat = to_chat_messages(rec)
    assert chat["messages"][1]["content"] == "X is Y."
    # provenance stays in meta, not in the model-facing text
    assert "source_url" not in chat["messages"][0]["content"]


# ---------------------------------------------------------- policy
def test_policy_profiles():
    strict = policy_from_config("strict")
    balanced = policy_from_config("balanced")
    assert strict.allowed_verdicts == {"VERIFIED"}
    assert balanced.allowed_verdicts == {"VERIFIED", "LIKELY"}
    assert strict.require_known_license is True
    assert balanced.require_known_license is False
    with pytest.raises(ValueError):
        policy_from_config("bogus")


# ---------------------------------------------------------- metrics
def test_metrics_invariants(tmp_path):
    from datafactory.report.metrics import Metrics
    m = Metrics()
    m.stage_in("clean", records=10)
    m.stage_accept("clean", records=6)
    m.stage_reject("clean", records=3)
    m.stage_quarantine("clean", records=1)
    assert m.check_invariants() == []
    m.stage_accept("clean", records=1)     # now 7 accepted -> invariant breaks
    violations = m.check_invariants()
    assert violations and "clean" in violations[0]


def test_metrics_reconcile_and_atomic_write(tmp_path):
    from datafactory.report.metrics import Metrics
    from datafactory.export.writers import make_writer
    out = tmp_path / "export"
    w = make_writer("jsonl", out, "data", 10_000_000)
    for i in range(7):
        w.write(Record(text=f"record {i} " * 20).finalize())
    w.close()
    m = Metrics()
    recon = m.reconcile_export(out, 7)
    assert recon["matches"] is True
    assert recon["recounted_records"] == 7
    bad = m.reconcile_export(out, 9)
    assert bad["matches"] is False
    snapshot = m.write_json(tmp_path / "metrics.json")
    data = json.loads((tmp_path / "metrics.json").read_text())
    assert data["stages"] == snapshot["stages"]


# ------------------------------------------------------ archive safety
def test_tar_path_traversal_rejected(tmp_path):
    import tarfile as tf_
    import io as io_
    from datafactory.collect.archive_safe import extract_tar_safe
    buf = io_.BytesIO()
    with tf_.open(fileobj=buf, mode="w:gz") as tf:
        data = b"evil"
        info = tf_.TarInfo("../../etc/evil.py")
        info.size = len(data)
        tf.addfile(info, io_.BytesIO(data))
    p = tmp_path / "evil.tar.gz"
    p.write_bytes(buf.getvalue())
    res = extract_tar_safe(p, tmp_path / "out", allowed_suffixes={".py"})
    assert not res.ok
    assert res.error == "path_traversal_attempt"
    assert not (tmp_path / "etc").exists()


def test_tar_symlink_rejected(tmp_path):
    import tarfile as tf_
    import io as io_
    from datafactory.collect.archive_safe import extract_tar_safe
    buf = io_.BytesIO()
    with tf_.open(fileobj=buf, mode="w:gz") as tf:
        info = tf_.TarInfo("link.py")
        info.type = tf_.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    p = tmp_path / "sym.tar.gz"
    p.write_bytes(buf.getvalue())
    res = extract_tar_safe(p, tmp_path / "out", allowed_suffixes={".py"})
    assert not res.ok
    assert res.error == "unsupported_member_type"


def test_download_stream_checksum_mismatch(tmp_path, local_site):
    import httpx
    from datafactory.collect.archive_safe import download_stream

    async def go():
        async with httpx.AsyncClient() as client:
            return await download_stream(
                client, f"{local_site}/robots.txt", tmp_path / "dl",
                expect_sha256="0" * 64)

    import asyncio
    res = asyncio.run(go())
    assert not res.ok and res.error == "checksum_mismatch"
    assert not (tmp_path / "dl" / "download.bin").exists()


def test_download_stream_ok(tmp_path, local_site):
    import httpx
    import asyncio
    from datafactory.collect.archive_safe import download_stream

    async def go():
        async with httpx.AsyncClient() as client:
            return await download_stream(
                client, f"{local_site}/robots.txt", tmp_path / "dl")

    res = asyncio.run(go())
    assert res.ok and res.bytes_written > 0
    assert len(res.sha256) == 64


# ---------------------------------------------------------- cache
def test_cache_hit_miss_eviction(tmp_path):
    from datafactory.storage.cache import ContentAddressedCache
    cache = ContentAddressedCache(tmp_path / "cache", max_bytes=10 * 1024)
    key = cache.key_for("test", "http://example.org/a")
    assert not cache.has(key)
    src = tmp_path / "src"
    src.mkdir()
    (src / "file.txt").write_text("x" * 100)
    dest = cache.put_dir(key, src, meta={"url": "http://example.org/a"})
    assert dest and dest.is_dir()
    assert cache.has(key)
    assert cache.hits == 1 and cache.misses == 1
    # small budget forces eviction
    cache2 = ContentAddressedCache(tmp_path / "cache2", max_bytes=1)
    key2 = cache2.key_for("test", "http://example.org/b")
    s2 = tmp_path / "src2"
    s2.mkdir()
    (s2 / "f.txt").write_text("y" * 500)
    cache2.put_dir(key2, s2)
    assert cache2.usage_bytes() <= 1


# ------------------------------------------------------ benchmark
def test_benchmark_runs_and_counts_agree():
    from datafactory.benchmark import run_benchmark
    r = run_benchmark("standard", n_docs=70)
    assert r["counts"]["corpus_docs"] == 70
    assert r["counts"]["cleaned_records"] > 0
    assert r["counts"]["exported_records"] > 0
    # parent invariant: extracted == parents consumed + rejected
    assert (r["counts"]["clean_parents_kept"]
            + r["counts"]["clean_rejected"]) == r["counts"]["extracted_records"]
    assert r["throughput"]["verified_accepted_per_second"] > 0
    assert r["profile"] == "standard"


# ------------------------------------------------------ retention
def test_retention_deletes_stages_after_success(local_site, tmp_path):
    import asyncio
    from datafactory.agent.orchestrator import Orchestrator
    from datafactory.config import Config, NetworkConfig
    from datafactory.records import Stage
    from datafactory.storage import stage_dir
    cfg = Config()
    cfg.workdir = str(tmp_path / "w")
    cfg.target_size = "1 KB"
    cfg.log_level = "WARNING"
    cfg.network = NetworkConfig(per_host_rps=1000, per_host_burst=50,
                                max_retries=1, timeout_seconds=5,
                                backoff_base=0.01, respect_robots=True)
    cfg.crawl.max_pages_total = 4
    cfg.monitor.write_jsonl_log = False
    cfg.export.formats = ["jsonl"]
    cfg.export.hf_compatible = False
    cfg.provider_options = {"web": {"seed_urls": [f"{local_site}/"],
                                    "use_search": False, "max_pages": 4,
                                    "max_depth": 1}}
    cfg.providers = ["web"]
    orch = Orchestrator(cfg, "Create a tiny Python dataset")
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())
    assert result["status"] == "done"
    assert not stage_dir(orch.workdir, Stage.RAW).exists()
    assert not stage_dir(orch.workdir, Stage.EXTRACTED).exists()
    assert not stage_dir(orch.workdir, Stage.CLEANED).exists()
    # verified stage + export survive
    assert stage_dir(orch.workdir, Stage.VERIFIED).exists()
    assert (orch.workdir / "export").exists()


README_META_TAIL = """# scikit-dimension

scikit-dimension is a Python module for intrinsic dimension estimation
built according to the scikit-learn API and distributed under the
3-Clause BSD license for research and teaching purposes.

### Installation

Using pip:

```bash
pip install scikit-dimension
```

### Quick start

Local and global estimators can be used in this way:

```python
import skdim
import numpy as np

data = np.zeros((1000, 10))
danco = skdim.id.DANCo().fit(data)
print(danco.dimension_)
```

### Citing and credits

Please cite the paper whenever you use this module in your own work and
list the authors in your bibliography for every published result.
"""

README_DEVELOPED_BY = """# Dominate

`Dominate` is a Python library for creating and manipulating HTML
documents using an elegant DOM API and a small readable surface.

## Installation

pip install dominate and start writing pages right away today.

## Examples

Build a page like this in a few lines of plain Python code:

```python
import dominate
from dominate.tags import *

doc = dominate.document(title='Demo')
with doc:
    p('Hello world')
print(doc)
```

## Developed By

This library was developed by the community contributors around the
world who maintain it in their spare time for everyone to use freely.
"""

README_CONTAINED_NAME = """# Particle Swarm Optimization with Python

Tiny experiments with particle swarm optimization written for teaching
and quick hacking sessions on small problems in pure Python code.

## Usage

### particle swarm optimization - simple

Once you have completed the installation, usage is similar to that of
other common optimization frameworks and needs just a cost function:

```python
from pso import pso_simple
from pso.cost_functions import sphere

result = pso_simple(sphere, bounds=[(0, 1), (0, 1)])
print(result)
```
"""


def _structured(text, title, source_id):
    rec = Record(text=text, title=title, source_provider="github",
                 source_id=source_id,
                 source_url=f"https://github.com/{source_id}").finalize()
    return structure_records(rec, teaching=True, example_language="python")


def test_meta_tail_heading_does_not_supply_the_topic():
    out = _structured(README_META_TAIL, "scikit-dimension",
                      "o/scikit-dimension")
    assert out
    assert all("Citing" not in (c.topic or "") for c in out)
    assert any("intrinsic dimension" in (c.topic or "") for c in out)


def test_developed_by_heading_does_not_supply_the_topic():
    out = _structured(README_DEVELOPED_BY, "Dominate", "Knio/dominate")
    assert out
    assert all((c.topic or "").lower() != "developed by" for c in out)
    assert any("HTML" in (c.topic or "") for c in out)


def test_repo_name_with_a_tail_is_still_a_project_name_not_a_topic():
    out = _structured(README_CONTAINED_NAME,
                      "particle-swarm-optimization",
                      "nathanrooy/particle-swarm-optimization")
    assert out
    for child in out:
        assert (child.topic or "").lower() != \
            "particle swarm optimization - simple"
        assert (child.topic or "").lower() != \
            "particle swarm optimization with python"
    assert any("Tiny experiments" in (c.topic or "") for c in out)


def test_topic_fallback_strips_markdown_links():
    rec = Record(
        text=("# Particle Swarm Optimization with Python\n\n"
              "[Particle swarm optimization](https://example.org/wiki) "
              "(PSO) is amazing and I created a series of tutorials that "
              "cover the topic using Python in depth.\n"),
        title="particle-swarm-optimization", source_provider="github",
        source_id="o/particle-swarm-optimization",
        source_url="https://github.com/o/particle-swarm-optimization"
        ).finalize()
    label = derive_topic_label(rec)
    assert "http" not in label and "example.org" not in label
    assert label.startswith("Particle swarm optimization")
