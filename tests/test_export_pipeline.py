"""The final export: licenses, adapters, atomicity, target size, splits."""

from __future__ import annotations

import asyncio
import json

import pytest

from datafactory.agent import orchestrator as orch_module
from datafactory.agent.orchestrator import Orchestrator
from datafactory.agent.planner import build_plan
from datafactory.config import Config
from datafactory.export.splits import group_key, split_for
from datafactory.records import Record, Stage
from datafactory.storage import StageWriter, stage_dir


def _rec(n: int, *, repo: str = "o/tool", license: str = "MIT",
         size: int = 8, **kw) -> Record:
    text = f"Record {n} of {repo}. " + " ".join(
        f"Python detail {n}-{i} explains one more thing." for i in range(size))
    fields = {"text": text, "source_url": f"https://github.com/{repo}",
              "source_provider": "github", "source_id": repo,
              "license": license, "verdict": "LIKELY",
              "record_type": "docs_chunk",
              "fields": {"section": "", "body": text},
              "collected_at": "2026-12-22T00:00:00Z"}
    fields.update(kw)
    return Record(**fields).finalize()


def _qa(n: int) -> Record:
    fields = {"question": f"How does feature {n} of Python work?",
              "answer": f"Feature {n} works by doing exactly what it says."}
    return _rec(n, record_type="qa", fields=fields,
                text=f"Q: {fields['question']}\n\nA: {fields['answer']}")


def _export(tmp_path, records, target: int = 10_000_000,
            configure=None) -> tuple[dict, Orchestrator]:
    cfg = Config()
    cfg.workdir = str(tmp_path / "w")
    if configure:
        configure(cfg)
    plan = build_plan("Create a Python programming dataset", cfg)
    plan.target_bytes, plan.target_size = target, f"{target} B"
    orch = Orchestrator(cfg, "Create a Python programming dataset", plan=plan)
    try:
        stage = stage_dir(orch.workdir, Stage.VERIFIED)
        if not stage.exists():
            writer = StageWriter(stage, 64 << 20)
            for rec in records:
                writer.write_record(rec)
            writer.close()
        result = asyncio.run(orch._export_phase())
    finally:
        asyncio.run(orch.close())
    return result, orch


def _rows(result: dict) -> list[dict]:
    path = f"{result['export_dir']}/data-00000.jsonl"
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _source_rows(result: dict) -> list[dict]:
    """The provenance sidecar (source-00000.jsonl), keyed by record id."""
    path = f"{result['export_dir']}/source-00000.jsonl"
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _load(result: dict, name: str) -> dict:
    with open(f"{result['export_dir']}/{name}", encoding="utf-8") as fh:
        return json.load(fh)


def test_unknown_license_is_quarantined_by_default(tmp_path):
    records = [_rec(1), _rec(2, license=""), _rec(3, license="")]
    result, _ = _export(tmp_path, records)
    # dataset rows carry no license at all; the sidecar declares MIT only
    assert all("license" not in r for r in _rows(result))
    assert [s["license"] for s in _source_rows(result)] == ["MIT"]
    assert "--include-unknown-license" in result["license_note"]
    report = _load(result, "quarantine_report.json")
    unknown = report["export"]["license_unknown"]
    assert unknown["count"] == 2
    assert unknown["samples"][0]["source_url"]


def test_unknown_license_can_be_kept_but_is_flagged(tmp_path):
    def allow(cfg):
        cfg.export.include_unknown_license = True

    result, _ = _export(tmp_path, [_rec(1), _rec(2, license="")],
                        configure=allow)
    flags = {s["license"]: s["trust"]["license"]["redistributable"]
             for s in _source_rows(result)}
    assert flags == {"MIT": True, "": False}


@pytest.mark.parametrize("adapter,key", [("chat", "messages"),
                                         ("instruction_io", "instruction")])
def test_adapter_output_has_one_schema(tmp_path, adapter, key):
    def configure(cfg):
        cfg.export.adapter_format = adapter

    result, _ = _export(tmp_path, [_qa(1), _rec(2), _qa(3)],
                        configure=configure)
    rows = _rows(result)
    assert len(rows) == 2
    assert all(key in row and "record_type" not in row for row in rows)
    report = _load(result, "quarantine_report.json")
    assert report["export"]["adapter_incompatible:docs_chunk"]["count"] == 1


def test_failed_export_keeps_the_previous_one(tmp_path, monkeypatch):
    _result, orch = _export(tmp_path, [_rec(1), _rec(2)])
    before = (orch.workdir / "export").rglob("*.json*")
    before = {p: p.read_bytes() for p in before}

    def crash(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(orch_module, "export_dataset", crash)
    with pytest.raises(OSError):
        _export(tmp_path, [])
    assert {p: p.read_bytes()
            for p in (orch.workdir / "export").rglob("*.json*")} == before


def test_an_oversized_record_does_not_count_as_reaching_the_target(tmp_path):
    result, _ = _export(tmp_path, [_rec(1), _rec(2, size=2000)],
                        target=20_000)
    assert result["records_exported"] == 1
    assert result["budget_skipped_records"] == 1
    assert result["target_reached"] is False
    shortfall = _load(result, "manifest.json")["extra"]["shortfall"]
    assert shortfall["target_met"] is False
    assert "records_larger_than_remaining_budget" in shortfall["reasons"]


def test_budget_is_shared_between_projects(tmp_path):
    records = [_rec(i, repo="big/project") for i in range(40)]
    records += [_rec(i, repo=f"small/p{i}") for i in range(5)]
    result, _ = _export(tmp_path, records, target=24_000)
    exported = [s["sources"][0]["repository_or_dataset"]
                for s in _source_rows(result)]
    assert {f"small/p{i}" for i in range(5)} <= set(exported)
    assert result["budget_skipped_records"] > 0
    size = sum(p.stat().st_size for p in
               (tmp_path / "w" / "export").glob("*/data-*.jsonl"))
    assert size <= 24_000


def test_splits_group_projects_and_are_deterministic(tmp_path):
    # a repository and its same-named package must not straddle splits
    repo = _rec(1, repo="acme/My_Tool")
    package = _rec(2, source_id="my-tool",
                   source_url="https://pypi.org/pypi/my-tool/json")
    assert group_key(repo) == group_key(package)
    # curated references are split per document, not per repository
    pages = [_rec(i, repo="python/cpython", source_provider="reference",
                  source_url=f"https://github.com/python/cpython/{doc}")
             for i, doc in enumerate(("a.rst", "a.rst", "b.rst"))]
    keys = [group_key(r) for r in pages]
    assert keys[0] == keys[1] != keys[2]

    def configure(cfg):
        cfg.export.split_ratios = [0.5, 0.25, 0.25]

    records = [_rec(i, repo=f"o/r{i % 20}") for i in range(100)]
    result, _ = _export(tmp_path, records, configure=configure)
    assert set(result["splits"]) == {"train", "validation", "test"}
    assert sum(result["splits"].values()) == result["records_exported"]
    where: dict[str, set[str]] = {}
    repo_of_id = {r.id: r.source_id for r in records}
    for split in result["splits"]:
        path = f"{result['export_dir']}/hf/data/{split}-00000.jsonl"
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                repo = repo_of_id[json.loads(line)["id"]]
                where.setdefault(repo, set()).add(split)
    assert all(len(splits) == 1 for splits in where.values())
    assert [split_for(r, [0.5, 0.25, 0.25]) for r in records] == [
        next(iter(where[r.source_id])) for r in records]


def test_resume_after_retention_keeps_the_dataset(tmp_path):
    """v0.4.0 replaced a finished export with an empty one on ``resume``."""
    source = tmp_path / "src"
    source.mkdir()
    for i, topic in enumerate(["lists", "sets", "queues"]):
        body = " ".join(
            f"Sentence {j} about {topic} explains detail {topic}{j} of the "
            f"Python feature with its own example number {i * 100 + j}."
            for j in range(8))
        (source / f"{i}.md").write_text(
            f"# Working with {topic} in Python\n\n{body}\n", encoding="utf-8")

    def run() -> dict:
        cfg = Config()
        cfg.workdir = str(tmp_path / "w")
        cfg.providers = ["local"]
        cfg.provider_options = {"local": {"paths": [str(source)],
                                          "license": "MIT"}}
        orch = Orchestrator(cfg, "Create a Python programming dataset")
        try:
            return asyncio.run(orch.run())
        finally:
            asyncio.run(orch.close())

    first = run()
    ids = sorted(r["id"] for r in _rows(first))
    assert len(ids) == 3
    assert not (tmp_path / "w" / "stages" / "cleaned").exists()
    again = run()
    assert sorted(r["id"] for r in _rows(again)) == ids

    # new input after a finished job is added to what was already there
    (source / "9.md").write_text(
        "# Decorators in Python\n\nA decorator is a callable that takes a "
        "function and returns a replacement for it. The at sign above a "
        "definition is shorthand for calling the decorator and rebinding the "
        "name. Because the wrapper usually hides the original metadata, "
        "functools.wraps copies the name and docstring back. Typical uses "
        "include logging, caching results and checking permissions before "
        "a view runs.\n", encoding="utf-8")
    third = run()
    assert set(ids) < {r["id"] for r in _rows(third)}
