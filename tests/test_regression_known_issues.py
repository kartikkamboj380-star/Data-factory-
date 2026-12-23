"""Regression tests for every known issue from the original engine run.

Each test maps 1:1 to a defect observed in the historical 10 MB Python run
(see README "Regression guarantees"):
  R1  Hugging Face dataset-card text leaked into the final dataset
  R2  Two near-duplicate linked-list reversal examples survived export
  R3  instruction/thought_process/code/explanation embedded in one blob
  R4  topic repeated the whole user prompt instead of a topic label
  R5  GitHub provider EOFError on truncated archives
  R6  report totals disagreed with each other and with the files
  R7  non-VERIFIED records entered VERIFIED exports (strict-mode leak)
  R8  license-unknown records marked VERIFIED
"""

from __future__ import annotations

import asyncio
import json

from datafactory.agent.orchestrator import Orchestrator
from datafactory.clean import CleanPipeline
from datafactory.config import Config, NetworkConfig, QualityConfig
from datafactory.quality import Verifier, admission_check, policy_from_config
from datafactory.records import Record
from datafactory.schemas import validate_record
from datafactory.storage import DedupIndex


def _rec(text: str, **kw) -> Record:
    return Record(text=text, **kw).finalize()


def _pipeline(tmp_path, keywords=None) -> CleanPipeline:
    return CleanPipeline(QualityConfig(), DedupIndex(tmp_path / "d.db"),
                         topic_keywords=keywords or [], min_relevance=0.0)


# ------------------------------------------------ R1: dataset-card leak
DATASET_CARD = (
    "# Dataset card for legacy-python-corpus\n\nThis dataset card for the "
    "legacy-python-corpus describes how the dataset was created and curated "
    "by our team. license: cc-by-4.0\ntask_categories: text-generation\n"
    "size_categories: 10K<n<100K\nUse the datasets library and "
    "load_dataset('legacy-python-corpus'). The train split has 8000 rows and "
    "the validation split has 1000. How to use this dataset: pip install "
    "datasets. Citation needed for benchmark results.\n"
)


def test_r1_dataset_card_contamination_rejected(tmp_path):
    """Hugging Face dataset-card text must never reach the export."""
    p = _pipeline(tmp_path)
    out = p.process([_rec(DATASET_CARD, source_url="https://hf.co/d/x")])
    assert not out.kept, "dataset card must be rejected"
    reasons = [r for rec, rs in out.rejected for r in rs]
    assert "dataset_card_contamination" in reasons


def test_r1_genuine_readme_with_license_mention_kept(tmp_path):
    """A real tutorial that mentions licenses/datasets is NOT a card."""
    text = (
        "# Getting Started With Python\n\n"
        "Python is an interpreted high-level programming language. This "
        "guide walks through installing Python on Linux, creating virtual "
        "environments and writing your first module. We cover functions, "
        "classes, error handling and the standard library with worked "
        "examples throughout the tutorial.\n\n"
        "```python\ndef greet(name):\n    return f'Hello, {name}!'\n```\n\n"
        "The project is released under an MIT license and the example code "
        "is in the repository for anyone learning Python programming today."
    )
    p = _pipeline(tmp_path)
    out = p.process([_rec(text, source_url="https://docs.example.org/x")])
    assert len(out.kept) == 1, "genuine README must not be rejected"


# ------------------------------------- R2: near-duplicate code examples
def _linked_list_doc(variant: int) -> str:
    base = (
        "# Reverse a singly linked list\n\n"
        "This tutorial shows how to reverse a singly linked list in Python "
        "step by step. We walk through the pointer movements with plain "
        "reasoning before showing the complete code solution below.\n\n"
        "```python\nclass Node:\n    def __init__(self, value):\n"
        "        self.value = value\n        self.next = None\n\n"
        "def reverse_list(head):\n    prev = None\n    current = head\n"
        "    while current:\n        nxt = current.next\n"
        "        current.next = prev\n        prev = current\n"
        f"        current = nxt\n    return prev{'  # v%d' % variant}\n```\n\n"
        "After the loop finishes, prev is the new head of the reversed list. "
        "The algorithm runs in linear time and uses constant extra space, "
        "which makes it the standard interview solution for this problem."
    )
    if variant == 2:
        # a *near* duplicate: trivial wording churn, same task/code
        base = base.replace("step by step", "in clear steps")
        base = base.replace("plain reasoning", "simple reasoning")
    return base


def test_r2_near_duplicate_linked_list_pair_caught(tmp_path):
    """The classic leak: two near-duplicate reversal examples both exported."""
    p = _pipeline(tmp_path)
    out = p.process([
        _rec(_linked_list_doc(1), source_url="https://a.org/tut",
             source_provider="web", source_host="a.org"),
        _rec(_linked_list_doc(2), source_url="https://b.org/tut",
             source_provider="web", source_host="b.org"),
    ])
    coding = [r for r in out.kept if r.record_type == "coding_qa"]
    assert len(coding) == 1, \
        "only one linked-list reversal example may survive export"
    reject_reasons = [r for rec, rs in out.rejected for r in rs]
    assert any(r.startswith("duplicate") for r in reject_reasons), \
        "the near-duplicate document must be rejected"


def test_r2_different_valid_solutions_kept(tmp_path):
    """Different correct algorithms for the same task are NOT duplicates."""
    iterative = _linked_list_doc(1)
    recursive = (
        "# Reverse a singly linked list recursively\n\n"
        "This tutorial reverses a singly linked list with recursion instead "
        "of iteration. The recursive approach uses the call stack rather "
        "than an explicit loop, which reads naturally from the definition.\n\n"
        "```python\nclass Node:\n    def __init__(self, value):\n"
        "        self.value = value\n        self.next = None\n\n"
        "def reverse_list(head):\n    if head is None or head.next is None:\n"
        "        return head\n    rest = reverse_list(head.next)\n"
        "    head.next.next = head\n    head.next = None\n    return rest\n```\n\n"
        "The recursive version runs in linear time but uses stack space "
        "proportional to the list length, unlike the iterative approach."
    )
    p = _pipeline(tmp_path)
    out = p.process([
        _rec(iterative, source_url="https://a.org/iter"),
        _rec(recursive, source_url="https://b.org/rec"),
    ])
    coding = [r for r in out.kept if r.record_type == "coding_qa"]
    assert len(coding) == 2, "alternative algorithms must both be kept"


# ------------------------------------------ R3/R4: structure + topic label
def test_r3_structured_fields_not_one_blob(tmp_path):
    p = _pipeline(tmp_path)
    out = p.process([_rec(_linked_list_doc(1), source_url="https://a.org/t")])
    assert out.kept, "tutorial should be kept"
    coding = [r for r in out.kept if r.record_type == "coding_qa"]
    assert coding, "code block must produce a typed coding_qa record"
    rec = coding[0]
    assert rec.fields["code"].startswith("class Node")
    assert "instruction" in rec.fields
    assert "reverse a singly linked list" in rec.fields["instruction"].lower()
    # the model-facing answer is structured, not one giant content string
    assert validate_record(rec) == []


def test_r4_topic_label_not_the_user_prompt(tmp_path):
    p = _pipeline(tmp_path, keywords=["python"])
    out = p.process([_rec(_linked_list_doc(1), source_url="https://a.org/t")])
    for rec in out.kept:
        assert "create a 10 gb python dataset" not in rec.topic.lower()
        assert len(rec.topic) <= 80
        assert rec.topic  # a real label exists


# ------------------------------------------------- R5: truncated archives
def test_r5_truncated_gzip_reported_not_raised(tmp_path):
    import gzip as _gzip

    from datafactory.collect.archive_safe import extract_tar_safe, validate_gzip_stream
    payload = json.dumps({"ok": True, "pad": "x" * 5000}).encode()
    blob = _gzip.compress(payload)
    truncated = tmp_path / "t.tar.gz"
    truncated.write_bytes(blob[:len(blob) // 2])
    ok, err = validate_gzip_stream(truncated)
    assert not ok and err.startswith("truncated_archive")
    res = extract_tar_safe(truncated, tmp_path / "out")
    assert not res.ok
    assert "invalid" in res.error or "truncated" in res.error


def test_r5_github_provider_falls_back_on_truncated_archive(tmp_path):
    """Truncated tarball -> clean fallback, no EOFError crash (local server)."""
    import http.server
    import io as _io
    import tarfile as _tarfile
    import threading

    payload = _io.BytesIO()
    with _tarfile.open(fileobj=payload, mode="w:gz") as tf:
        data = b"def f():\n    return 1\n"
        info = _tarfile.TarInfo("repo/pkg/mod.py")
        info.size = len(data)
        tf.addfile(info, _io.BytesIO(data))
    blob = payload.getvalue()
    truncated_blob = blob[:len(blob) // 3]

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/trunc"):
                body = truncated_blob
            elif self.path.startswith("/api/repos/x/readme"):
                body = b"# Fallback README content\n" * 20
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # silence
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        from datafactory.collect.fetcher import AsyncFetcher
        from datafactory.discovery.base import DiscoveryContext
        from datafactory.discovery.providers.github_provider import GithubProvider

        async def scenario():
            cfg = NetworkConfig(per_host_rps=1000, per_host_burst=50,
                                max_retries=0, timeout_seconds=5,
                                respect_robots=False)
            fetcher = AsyncFetcher(cfg)
            ctx = DiscoveryContext(fetcher=fetcher, config=None,
                                   topic="python")
            provider = GithubProvider()
            repo = {"full_name": "x/y", "default_branch": "main",
                    "name": "y", "description": "test",
                    "license": {"spdx_id": "MIT"}, "stargazers_count": 1,
                    "topics": []}
            # truncated archive -> no items, NO exception, no raw EOFError
            items = await provider._repo_archive_items(repo, ctx)
            await fetcher.close()
            return items

        items = asyncio.run(scenario())
        assert items == []
    finally:
        srv.shutdown()


def test_r5_download_stream_rejects_truncated(tmp_path):
    """download_stream never leaves partial files behind."""
    import gzip as _gzip
    import http.server
    import threading

    import httpx

    from datafactory.collect.archive_safe import download_stream
    blob = _gzip.compress(b"payload" * 2000)

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            # serve only half the gzip, then close (simulates EOFError source)
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob) // 2))
            self.end_headers()
            self.wfile.write(blob[:len(blob) // 2])
            self.wfile.flush()
            self.connection.close()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/x.tar.gz"
    try:
        async def go():
            async with httpx.AsyncClient(timeout=5) as client:
                return await download_stream(client, url, tmp_path / "dl")

        res = asyncio.run(go())
        assert not res.ok
        assert res.error.startswith("truncated_archive")
        assert not (tmp_path / "dl" / "download.bin").exists()
        assert not (tmp_path / "dl" / ".download.part").exists()
    finally:
        srv.shutdown()


# --------------------------------------------- R6: counters reconcile
def _cfg(workdir: str, target: str = "50 MB", **kw) -> Config:
    cfg = Config()
    cfg.workdir = workdir
    cfg.target_size = target
    cfg.log_level = "WARNING"
    cfg.network = NetworkConfig(per_host_rps=1000, per_host_burst=50,
                                max_retries=1, timeout_seconds=5,
                                backoff_base=0.01, respect_robots=True)
    cfg.crawl.concurrency = 4
    cfg.crawl.max_pages_total = 6
    cfg.monitor.progress_interval_seconds = 3600
    cfg.monitor.write_jsonl_log = False
    cfg.export.formats = ["jsonl"]
    cfg.export.hf_compatible = False
    # the local test site declares no license (excluded by default)
    cfg.export.include_unknown_license = True
    cfg.retention.keep_raw = True
    cfg.retention.keep_intermediate = True
    cfg.provider_options = {
        "web": {"seed_urls": [f"{kw['site']}/"], "use_search": False,
                "max_pages": 6, "max_depth": 1},
    }
    cfg.providers = ["web"]
    return cfg


def test_r6_report_counters_reconcile_with_files(local_site, tmp_path):
    """Ledger count == writer count == recount of actual export files."""
    cfg = _cfg(str(tmp_path / "w"), site=local_site)
    orch = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())

    assert result["status"] == "done"
    exported = result["records_exported"]
    export_dir = orch.workdir / "export" / result["dataset_name"]

    # independent recount of the files
    recount = 0
    for line in (export_dir / "data-00000.jsonl").read_text().splitlines():
        if line.strip():
            json.loads(line)
            recount += 1
    assert recount == exported, "file recount must equal the ledger count"

    reconciliation = orch.metrics.to_dict()["reconciliation"]
    assert reconciliation["matches"] is True
    assert reconciliation["recounted_records"] == exported

    manifest = json.loads((export_dir / "manifest.json").read_text())
    assert manifest["records"]["exported"] == exported
    assert manifest["records"]["exported_ledger"] == exported
    assert manifest["extra"]["metrics"]["invariants_ok"] is True

    # metrics.json written atomically and includes stage ledgers
    metrics = json.loads((export_dir / "metrics.json").read_text())
    assert "export" in metrics["stages"]
    assert metrics["stages"]["export"]["accepted"] == exported


# ------------------------------------------ R7: strict-mode VERIFIED only
def test_r7_strict_policy_admission():
    policy = policy_from_config("strict")
    verified = Record(text="x" * 250, verdict="VERIFIED",
                      license="MIT").finalize()
    likely = Record(text="x" * 250, verdict="LIKELY").finalize()
    uncertain = Record(text="x" * 250, verdict="UNCERTAIN").finalize()
    not_run = Record(text="x" * 250, verdict="NOT_RUN").finalize()
    invalid = Record(text="x" * 250, verdict="INVALID").finalize()
    ok, _ = admission_check(verified, policy)
    assert ok
    for rec in (likely, uncertain, not_run, invalid):
        ok, reasons = admission_check(rec, policy)
        assert not ok
        assert any(r.startswith("verdict_not_allowed") for r in reasons)


def test_r7_strict_e2e_exports_only_verified(local_site, tmp_path):
    """Seed the verified stage with mixed verdicts; strict must export only
    VERIFIED records and quarantine the rest with reasons."""
    from datafactory.records import Stage
    from datafactory.storage import StageWriter, stage_dir
    cfg = _cfg(str(tmp_path / "wstrict"), site=local_site)
    cfg.quality_profile = "strict"
    orch = Orchestrator(cfg, "Create a Python programming dataset")
    orch.plan = orch.plan or __import__(
        "datafactory.agent.planner", fromlist=["build_plan"]
    ).build_plan("Create a Python programming dataset", cfg)
    good = Record(text="Python lists are ordered collections. " * 8,
                  source_url="https://pypi.org/pypi/demo-json",
                  source_provider="pypi", source_id="demo",
                  license="MIT", http_status=200,
                  verdict="VERIFIED").finalize()
    likely = Record(text="Likely record with strong but incomplete evidence "
                         "for the strict gate test. " * 4,
                    source_url="https://a.org/x", source_provider="web",
                    verdict="LIKELY").finalize()
    uncertain = Record(text="Uncertain record with conflicting claims. " * 4,
                       source_url="https://b.org/y", source_provider="web",
                       verdict="UNCERTAIN").finalize()
    notrun = Record(text="Code record whose validator could not run. " * 4,
                    source_url="https://c.org/z", source_provider="web",
                    verdict="NOT_RUN").finalize()
    try:
        verified_dir = stage_dir(orch.workdir, Stage.VERIFIED)
        writer = StageWriter(verified_dir, 64 * 1024 * 1024)
        for rec in (good, likely, uncertain, notrun):
            writer.write_record(rec)
        writer.close()
        result = asyncio.run(orch._export_phase())
    finally:
        asyncio.run(orch.close())

    assert result["records_exported"] == 1
    assert result["records_quarantined"] == 3
    export_dir = orch.workdir / "export" / result["dataset_name"]
    for line in (export_dir / "source-00000.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        srow = json.loads(line)
        assert srow["verdict"] == "VERIFIED", \
            "strict export must contain VERIFIED records only"
    # dataset rows carry no verdict at all (clean contract)
    for line in (export_dir / "data-00000.jsonl").read_text().splitlines():
        rec = json.loads(line)
        assert "verdict" not in rec
    m = json.loads((export_dir / "manifest.json").read_text())
    assert m["extra"]["quality_policy"]["name"] == "strict"
    assert m["extra"]["quality_policy"]["allowed_verdicts"] == ["VERIFIED"]
    reasons = m["extra"]["quarantine_reasons"]
    assert any("LIKELY" in k for k in reasons), \
        "quarantine reasons must be recorded per verdict"


# ------------------------------------------- R8: license-unknown handling
def test_r8_license_unknown_not_verified(tmp_path):
    v = Verifier(QualityConfig(), tmp_path / "v.db")
    rec = _rec("text " * 60, source_url="https://pypi.org/pypi/x/json",
               source_provider="pypi", source_id="x", license="",
               http_status=200)
    out = v.verify_one(rec)
    assert out.verdict == "LIKELY", "license-unknown primary source must be " \
        "LIKELY (quarantined by strict exports), never VERIFIED"
    v.close()


def test_r8_strict_requires_known_license():
    policy = policy_from_config("strict")
    rec = Record(text="x " * 60, verdict="VERIFIED", license="").finalize()
    ok, reasons = admission_check(rec, policy)
    assert not ok and "license_unknown" in reasons
    rec2 = Record(text="x " * 60, verdict="VERIFIED",
                  license="MIT").finalize()
    ok2, _ = admission_check(rec2, policy)
    assert ok2


# ------------------------------------------------------ secrets redaction
def test_secrets_redacted_before_export(tmp_path):
    from datafactory.quality.code_verify import scan_and_redact_secrets
    text = ("db password = 'hunter2-secret-value-1234' and the token is "
            "ghp_" + "a" * 40)
    redacted, count = scan_and_redact_secrets(text)
    assert count >= 1
    assert "ghp_" + "a" * 40 not in redacted
    assert "hunter2-secret-value-1234" not in redacted

    p = _pipeline(tmp_path)
    out = p.process([_rec("Some plain text about Python lists and tuples. "
                          * 6 + text)])
    kept = [r for r in out.kept if "REDACTED" in r.text]
    assert kept, "kept records must have secrets redacted"
    assert not any("ghp_" + "a" * 40 in r.text for r in out.kept)
