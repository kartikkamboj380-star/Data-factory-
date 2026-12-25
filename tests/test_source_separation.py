"""The v0.6 dataset/source separation contract (mission §2).

The exported training dataset and the provenance data MUST be separate:

* ``data-*.jsonl`` carries clean training rows only — no source URLs,
  provider metadata, retrieval logs, license blocks or quality evidence;
* ``source-*.jsonl`` maps every dataset record id to its provenance;
* every accepted record is traceable, no orphans, counts reconcile;
* CSV/Parquet keep stable ids so they join back to the sidecar;
* the tests below mechanically prove leakage cannot happen.
"""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path

import pytest

from datafactory.agent.orchestrator import Orchestrator
from datafactory.agent.planner import build_plan
from datafactory.config import Config
from datafactory.export.writers import export_records
from datafactory.records import Record
from datafactory.schemas import (DATASET_FIELDS, dataset_view, source_view,
                                 validate_dataset_row)

try:
    import pyarrow.parquet as pq  # noqa: F401
    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False


def _rec(i: int, **kw) -> Record:
    text = f"Record {i} explains detail {i} of the Python feature. " \
        + "more content words " * 10
    fields = {"text": text, "source_url": f"https://github.com/o/r{i}",
              "source_provider": "github", "source_id": f"o/r{i}",
              "license": "MIT", "verdict": "LIKELY",
              "record_type": "docs_chunk",
              "fields": {"section": "", "body": text},
              "collected_at": "2026-12-22T00:00:00Z"}
    fields.update(kw)
    return Record(**fields).finalize()


# ------------------------------------------------------------- unit: views
def test_dataset_view_has_no_provenance():
    rec = _rec(1)
    view = dataset_view(rec)
    forbidden = ("source_url", "source_provider", "source_host", "source_id",
                 "source", "license", "verdict", "quality", "trust",
                 "collected_at", "extraction", "http_status", "duplicate_of",
                 "verification_evidence", "verdict_reasons",
                 "quality_scores")
    for key in forbidden:
        assert key not in view, f"provenance field {key!r} in dataset row"
    assert set(DATASET_FIELDS) == set(view)


def test_source_view_maps_every_provenance_field():
    rec = _rec(2, verdict="VERIFIED")
    s = source_view(rec)
    assert s["id"] == rec.id
    src = s["sources"][0]
    assert src["provider"] == "github"
    assert src["url"] == "https://github.com/o/r2"
    assert src["license"] == "MIT"
    assert src["retrieved_at"] == "2026-12-22T00:00:00Z"
    assert s["verdict"] == "VERIFIED"
    assert s["license_status"] == "declared"
    assert s["synthetic"] is False


def test_unknown_license_is_never_fabricated():
    rec = _rec(3, license="")
    s = source_view(rec)
    assert s["license_status"] == "unknown"
    assert s["sources"][0]["license"] == ""
    assert s["sources"][0]["license_family"] == "unknown"


def test_synthetic_records_are_marked():
    rec = _rec(4, origin="synthetic", source_url="", source_provider="",
               source_id="")
    s = source_view(rec)
    assert s["synthetic"] is True
    assert s["origin"] == "synthetic"
    assert s["sources"] == []          # not represented as externally sourced
    d = dataset_view(rec)
    assert d["origin"] == "synthetic"  # visible in the dataset file itself


def test_corroboration_urls_become_secondary_sources():
    rec = _rec(5)
    rec.verification_evidence.append({
        "validator": "corroboration", "status": "PASS",
        "urls": ["https://mirror.example.org/same-doc"]})
    s = source_view(rec)
    roles = [x["role"] for x in s["sources"]]
    assert roles == ["primary", "corroboration"]


def test_validate_dataset_row_rejects_leaked_rows():
    rec = _rec(6)
    row = dataset_view(rec)
    assert validate_dataset_row(row) == []
    row["license"] = "MIT"
    issues = validate_dataset_row(row)
    assert any("provenance_leak" in i for i in issues)
    del row["license"]
    del row["id"]
    assert any("missing_id" in i for i in validate_dataset_row(row))


# ------------------------------------------------------- writer-level tests
def test_export_writes_clean_rows_and_matching_sidecar(tmp_path):
    recs = [_rec(i) for i in range(6)]
    out = export_records(iter(recs), tmp_path, ["jsonl"], 1_000_000)
    dataset_ids = []
    for line in (tmp_path / "data-00000.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert validate_dataset_row(row) == []
        dataset_ids.append(row["id"])
    sidecar = [json.loads(line) for line in
               (tmp_path / "source-00000.jsonl").read_text().splitlines()]
    assert [s["id"] for s in sidecar] == dataset_ids
    assert out["files"]["source"][0]["records"] == 6


def test_csv_keeps_stable_ids_to_join_back(tmp_path):
    recs = [_rec(i) for i in range(4)]
    export_records(iter(recs), tmp_path, ["csv"], 1_000_000)
    with open(tmp_path / "data-00000.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sidecar_ids = {json.loads(line)["id"] for line in
                   (tmp_path / "source-00000.jsonl").read_text().splitlines()}
    assert {r["id"] for r in rows} == sidecar_ids
    assert "source_url" not in rows[0] and "license" not in rows[0]


@pytest.mark.skipif(not HAS_PARQUET, reason="pyarrow not installed")
def test_parquet_keeps_stable_ids_to_join_back(tmp_path):
    recs = [_rec(i) for i in range(4)]
    export_records(iter(recs), tmp_path, ["parquet"], 1_000_000)
    table = pq.read_table(tmp_path / "data-00000.parquet")
    ids = set(table.column("id").to_pylist())
    sidecar_ids = {json.loads(line)["id"] for line in
                   (tmp_path / "source-00000.jsonl").read_text().splitlines()}
    assert ids == sidecar_ids
    assert "source_url" not in table.column_names


# ------------------------------------------------- end-to-end (local files)
def _run_export(tmp_path: Path) -> dict:
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    for i in range(3):
        body = " ".join(
            f"Sentence {j} about topic{i} explains detail {i}-{j} of the "
            "Python feature with its own example and an extra clause."
            for j in range(8))
        (source / f"{i}.md").write_text(
            f"# Python topic {i}\n\n{body}\n", encoding="utf-8")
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


def test_e2e_export_layout_and_reconciliation(tmp_path):
    result = _run_export(tmp_path)
    assert result["records_exported"] > 0
    export_dir = Path(result["export_dir"])
    # the §2 layout files exist
    for name in ("splits.json", "README.md", "manifest.json"):
        assert (export_dir / name).exists(), f"missing {name}"
    assert list(export_dir.glob("data-*.jsonl"))
    assert list(export_dir.glob("source-*.jsonl"))

    dataset_rows = [json.loads(line) for line in
                    sorted(export_dir.glob("data-*.jsonl"))[0]
                    .read_text().splitlines()]
    source_rows = [json.loads(line) for line in
                   sorted(export_dir.glob("source-*.jsonl"))[0]
                   .read_text().splitlines()]
    # 1. every dataset row is clean
    for row in dataset_rows:
        assert validate_dataset_row(row) == []
    # 2. ids reconcile one-to-one
    d_ids = [r["id"] for r in dataset_rows]
    s_ids = [r["id"] for r in source_rows]
    assert len(d_ids) == len(set(d_ids)), "dataset ids must be unique"
    assert set(d_ids) == set(s_ids)
    # 3. manifest provenance block reconciles the same files
    manifest = json.loads((export_dir / "manifest.json").read_text())
    prov = manifest["provenance"]
    assert prov["dataset_records"] == len(dataset_rows)
    assert prov["source_records"] == len(source_rows)
    assert prov["separation_ok"] is True
    assert prov["missing_provenance_count"] == 0
    assert prov["orphan_source_count"] == 0
    # 4. checksums cover both files
    assert manifest["source_checksums_sha256"]
    assert manifest["file_checksums_sha256"]


def test_e2e_splits_json_and_dataset_card(tmp_path):
    result = _run_export(tmp_path)
    export_dir = Path(result["export_dir"])
    splits = json.loads((export_dir / "splits.json").read_text())
    total = sum(splits["counts"].values())
    assert total == result["records_exported"]
    listed = sum(len(v) for v in splits["record_ids"].values())
    assert listed == total
    card = (export_dir / "README.md").read_text()
    assert "source.jsonl" in card
    assert "clean training rows" in card


def test_e2e_quarantine_rows_carry_reason_codes(tmp_path):
    result = _run_export(tmp_path)
    export_dir = Path(result["export_dir"])
    qpath = export_dir / "quarantine.jsonl"
    if not qpath.exists():
        pytest.skip("no records were quarantined in this run")
    for line in qpath.read_text().splitlines():
        row = json.loads(line)
        assert row["id"]
        assert row["reason_codes"], "every quarantine row needs reasons"


# ----------------------------------------------- validate/inspect awareness
def test_validate_cl_files_and_inspect_reconciliation(tmp_path, capsys):
    """`datafactory validate` understands both file kinds; `inspect` reports
    provenance_ok for a v0.6 export directory."""
    import json as _json

    from datafactory.cli import cmd_validate
    from datafactory.report.inspect import inspect_export

    result = _run_export(tmp_path)
    export_dir = Path(result["export_dir"])
    data_file = sorted(export_dir.glob("data-*.jsonl"))[0]

    args = type("A", (), {"input": str(data_file), "strict": True})()
    assert cmd_validate(args) == 0
    summary = _json.loads(capsys.readouterr().out.split("\nvalidation")[0]
                          .rsplit("validation complete", 1)[0])
    assert summary["file_kind"] == "dataset"
    assert summary["valid"] is True

    src_file = sorted(export_dir.glob("source-*.jsonl"))[0]
    args2 = type("A", (), {"input": str(src_file), "strict": True})()
    assert cmd_validate(args2) == 0
    summary2 = _json.loads(capsys.readouterr().out.split("\nvalidation")[0]
                           .rsplit("validation complete", 1)[0])
    assert summary2["file_kind"] == "source"

    inspected = inspect_export(export_dir)
    assert inspected["records"] == result["records_exported"]
    assert inspected["schema_valid"] is True
    assert inspected["provenance_ok"] is True


def test_validate_flags_leaked_legacy_rows(tmp_path, capsys):
    """A dataset-kind row that carries provenance must fail strict."""
    import json as _json

    from datafactory.cli import cmd_validate
    rec = _rec(9)
    from datafactory.schemas import dataset_view
    row = dataset_view(rec)
    row["license"] = "MIT"                    # leak!
    f = tmp_path / "leaky.jsonl"
    f.write_text(json.dumps(row) + "\n", encoding="utf-8")
    args = type("A", (), {"input": str(f), "strict": True})()
    assert cmd_validate(args) == 1            # strict: FAILED
    out = capsys.readouterr().out
    assert "provenance_leak" in out
