"""Export layer tests: writers, manifest, HF layout."""

from __future__ import annotations

import csv
import json

import pytest

from datafactory.export.hf import write_hf_layout
from datafactory.export.manifest import build_manifest, write_manifest
from datafactory.export.writers import HAS_PARQUET, export_records
from datafactory.records import Record


def _records(n=30):
    out = []
    for i in range(n):
        r = Record(text=f"doc {i}. " + "content words " * 40,
                   title=f"T{i}", source_url=f"http://x/{i}",
                   source_provider="web", license="CC-BY-1.0",
                   collected_at="2026-12-21T00:00:00Z",
                   verdict="VERIFIED" if i % 2 else "UNCERTAIN")
        out.append(r.finalize())
    return out


@pytest.mark.parametrize("fmt", ["jsonl", "json", "csv", "txt"])
def test_writer_roundtrip(tmp_path, fmt):
    out = export_records(iter(_records(25)), tmp_path, [fmt], 5000)
    assert out["records"] == 25
    files = out["files"][fmt]
    assert files and all(f["records"] > 0 for f in files)
    if fmt == "jsonl":
        total = 0
        for f in files:
            with open(f["path"]) as fh:
                total += sum(1 for line in fh if line.strip())
        assert total == 25
    elif fmt == "json":
        total = 0
        for f in files:
            total += len(json.load(open(f["path"])))
        assert total == 25
    elif fmt == "csv":
        with open(files[0]["path"]) as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == files[0]["records"]
        # clean task view (spec §4/§6): content fields, no provenance
        assert "content" in rows[0]
        assert "source_url" not in rows[0]


@pytest.mark.skipif(not HAS_PARQUET, reason="pyarrow not installed")
def test_parquet_writer(tmp_path):
    out = export_records(iter(_records(20)), tmp_path, ["parquet"], 100_000)
    import pyarrow.parquet as pq
    total = 0
    for f in out["files"]["parquet"]:
        total += pq.read_table(f["path"]).num_rows
    assert total == 20


def test_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        export_records(iter(_records(1)), tmp_path, ["xml"], 1000)


def test_manifest_and_hf(tmp_path):
    out = export_records(iter(_records(10)), tmp_path, ["jsonl"], 10_000_000)
    manifest = build_manifest(
        dataset_name="demo", topic="demo topic", dataset_type="qa",
        target_size="1 MB",
        stage_stats={"raw": {"bytes": 100, "records": 10},
                     "extracted": {"bytes": 90, "records": 10},
                     "cleaned": {"bytes": 80, "records": 10},
                     "verified": {"bytes": 80, "records": 10},
                     "target_bytes": 1_000_000},
        record_counts={},
        verification={"verified": 5, "uncertain": 5, "invalid": 0},
        cleaning_stats={"rejected": 3},
        sources={"web": 10},
        export_files=out["files"],
        licenses={"CC-BY-1.0": 10},
    )
    path = write_manifest(manifest, tmp_path)
    loaded = json.loads(path.read_text())
    assert loaded["dataset_name"] == "demo"
    assert loaded["actual_sizes"]["exported_bytes"] > 0
    assert loaded["file_checksums_sha256"]
    assert loaded["records"]["target_reached"] is False  # 10 records < 1MB
    assert loaded["licenses"] == {"CC-BY-1.0": 10}

    hf = write_hf_layout(tmp_path / "hf", manifest,
                         {"jsonl": [f["path"] for f in out["files"]["jsonl"]]})
    readme = (hf / "README.md").read_text()
    assert "---" in readme and "dataset_name: demo" in readme
    info = json.loads((hf / "dataset_info.json").read_text())
    assert info["splits"]["train"]["num_examples"] == 10
    splits = json.loads((hf / "splits.json").read_text())
    assert "train" in splits
