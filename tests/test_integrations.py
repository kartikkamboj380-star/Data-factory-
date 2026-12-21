"""Optional-integration tests: DataTrove adapter + DuckDB analytics.

These skip cleanly when the extras are absent — CPU-only installs must work
without them (the core pipeline never imports these modules).
"""

from __future__ import annotations

import json

import pytest

from datafactory.integrations import (IntegrationUnavailable,
                                      datatrove_available,
                                      datatrove_read_jsonl,
                                      duckdb_available,
                                      duckdb_quality_report)


@pytest.fixture(scope="module")
def export_jsonl(tmp_path_factory):
    d = tmp_path_factory.mktemp("export")
    path = d / "data-00000.jsonl"
    recs = [
        {"id": "a", "record_type": "qa", "text": "first record text",
         "license": "MIT", "source": {"provider": "web", "url": "u"},
         "quality": {"status": "VERIFIED"}},
        {"id": "b", "record_type": "code", "text": "second record text",
         "license": "", "source": {"provider": "github", "url": "v"},
         "quality": {"status": "LIKELY"}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs))
    return path


def test_duckdb_quality_report(export_jsonl):
    if not duckdb_available():
        pytest.skip("duckdb extra not installed")
    rep = duckdb_quality_report([export_jsonl])
    assert rep["files"] == 1
    assert rep["rows"] == 2
    assert rep["by_quality_status"] == {"VERIFIED": 1, "LIKELY": 1}
    assert rep["by_provider"] == {"web": 1, "github": 1}
    assert rep["by_license"] == {"MIT": 1}


def test_duckdb_empty_input():
    if not duckdb_available():
        pytest.skip("duckdb extra not installed")
    rep = duckdb_quality_report(["/nonexistent/file.jsonl"])
    assert rep == {"files": 0, "rows": 0}


def test_datatrove_reader_roundtrip(export_jsonl):
    if not datatrove_available():
        pytest.skip("datatrove extra not installed")
    docs = list(datatrove_read_jsonl(export_jsonl, max_docs=5))
    assert len(docs) == 2
    assert docs[0]["data"]["text"] == "first record text"
    assert docs[0]["document_id"]


def test_missing_extras_raise_honest_error(export_jsonl, monkeypatch):
    # simulate absence of the extras by hiding the modules
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name.startswith(("datatrove", "duckdb")):
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(IntegrationUnavailable):
        list(datatrove_read_jsonl(export_jsonl))
    with pytest.raises(IntegrationUnavailable):
        duckdb_quality_report([export_jsonl])
