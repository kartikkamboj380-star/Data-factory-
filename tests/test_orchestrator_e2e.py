"""End-to-end orchestrator test using only the local fixture site.

Covers: full pipeline (collect -> extract -> clean -> verify -> export),
budget stop, and idempotent resume (no duplicate records on re-run).
"""

from __future__ import annotations

import asyncio
import json

from datafactory.agent.orchestrator import Orchestrator
from datafactory.config import Config, NetworkConfig
from datafactory.records import Stage
from datafactory.storage import JobState, stage_record_count


def _cfg(workdir: str, target: str = "50 MB") -> Config:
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
    cfg.export.hf_compatible = True
    # the local test site declares no license (excluded by default)
    cfg.export.include_unknown_license = True
    # these tests inspect every stage; keep intermediates after export
    cfg.retention.keep_raw = True
    cfg.retention.keep_intermediate = True
    return cfg


def test_full_pipeline_local(local_site, tmp_path):
    cfg = _cfg(str(tmp_path / "w1"))
    cfg.provider_options = {
        "web": {"seed_urls": [f"{local_site}/"], "use_search": False,
                "max_pages": 6, "max_depth": 1},
    }
    cfg.providers = ["web"]

    orch = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())

    assert result["status"] == "done"
    assert result["records_exported"] > 0
    assert result["exported_bytes"] > 0

    # stages populated
    w = orch.workdir
    assert stage_record_count(w, Stage.RAW) > 0
    assert stage_record_count(w, Stage.EXTRACTED) > 0
    assert stage_record_count(w, Stage.CLEANED) > 0
    assert stage_record_count(w, Stage.VERIFIED) > 0

    # export artifacts
    export_dir = w / "export" / result["dataset_name"]
    manifest = json.loads((export_dir / "manifest.json").read_text())
    assert manifest["records"]["exported"] == result["records_exported"]
    assert manifest["file_checksums_sha256"]
    assert (export_dir / "hf" / "README.md").exists()
    assert (export_dir / "hf" / "dataset_info.json").exists()

    # every dataset row is CLEAN; provenance + verdict live in source.jsonl
    lines = (export_dir / "data-00000.jsonl").read_text().splitlines()
    assert lines
    for line in lines:
        rec = json.loads(line)
        assert rec["id"]
        assert "source_url" not in rec and "verdict" not in rec
        assert "source" not in rec and "quality" not in rec
        assert rec["origin"] in ("collected", "synthetic")
    src_lines = (export_dir / "source-00000.jsonl").read_text().splitlines()
    assert len(src_lines) == len(lines)
    dataset_ids = {json.loads(line)["id"] for line in lines}
    source_ids = set()
    for line in src_lines:
        srow = json.loads(line)
        assert srow["verdict"] in ("VERIFIED", "LIKELY", "UNCERTAIN",
                                   "INVALID", "NOT_RUN")
        assert srow["sources"], "externally sourced records carry provenance"
        assert srow["sources"][0]["url"].startswith("http")
        source_ids.add(srow["id"])
    assert dataset_ids == source_ids, "dataset/source ids must reconcile"

    # verification summary present
    ver = manifest["quality"]["verification"]
    assert ver["total"] == result["records_exported"]
    assert (ver["verified"] + ver["likely"] + ver["uncertain"]
            + ver["invalid"] + ver["not_run"]) == ver["total"]

    # phase recorded as done
    st = JobState(w / "job.sqlite")
    assert st.get_phase() == "done"
    st.close()


def test_budget_stop_reaches_target(local_site, tmp_path):
    cfg = _cfg(str(tmp_path / "w2"), target="1 KB")
    cfg.provider_options = {
        "web": {"seed_urls": [f"{local_site}/"], "use_search": False,
                "max_pages": 6, "max_depth": 1},
    }
    cfg.providers = ["web"]
    orch = Orchestrator(cfg, "Create a tiny Python dataset")
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())
    assert result["status"] == "done"
    # cleaned stage should have met the 1KB budget (or provider exhausted)
    cleaned = stage_record_count(orch.workdir, Stage.CLEANED)
    assert cleaned > 0


def test_resume_is_idempotent(local_site, tmp_path):
    cfg = _cfg(str(tmp_path / "w3"))
    cfg.provider_options = {
        "web": {"seed_urls": [f"{local_site}/"], "use_search": False,
                "max_pages": 6, "max_depth": 1},
    }
    cfg.providers = ["web"]

    orch1 = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        r1 = asyncio.run(orch1.run())
    finally:
        asyncio.run(orch1.close())
    cleaned_before = stage_record_count(orch1.workdir, Stage.CLEANED)

    # --- second run on the same workdir (resume / idempotent re-run)
    orch2 = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        r2 = asyncio.run(orch2.run())
    finally:
        asyncio.run(orch2.close())
    cleaned_after = stage_record_count(orch2.workdir, Stage.CLEANED)

    assert r1["records_exported"] == r2["records_exported"]
    assert cleaned_after == cleaned_before, "resume must not duplicate records"

    # no duplicate ids in export
    export_dir = orch2.workdir / "export" / r2["dataset_name"]
    lines = (export_dir / "data-00000.jsonl").read_text().splitlines()
    ids = [json.loads(line)["id"] for line in lines if line.strip()]
    assert len(ids) == len(set(ids))


def test_instruction_size_parsed_in_plan(tmp_path):
    from datafactory.agent.planner import build_plan
    cfg = _cfg(str(tmp_path))
    plan = build_plan("Create a 10 GB C# programming dataset", cfg)
    assert plan.target_bytes == 10_000_000_000
    assert plan.language == "c#"
    assert plan.dataset_type == "programming"
