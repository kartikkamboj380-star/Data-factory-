"""Curriculum coverage rules, difficulty honesty, ledger/inspect contract."""
from __future__ import annotations

import json

import pytest

from datafactory.curriculum import (ADVANCED, BEGINNER, BY_NAME, CURRICULUM,
                                   ast_constructs, build_coverage,
                                   concept_evidence, difficulty_from_concepts)
from datafactory.export.writers import SourceJsonlWriter  # noqa: F401
from datafactory.records import Record
from datafactory.report.inspect import inspect_export
from datafactory.report.ledger import build_ledger, reconcile, summarize
from datafactory.schemas import dataset_view, source_view


def _rec(title, text, code="", difficulty="", record_type="document"):
    return {"topic": "Python programming", "record_type": record_type,
            "difficulty": difficulty, "title": title, "text": text,
            "code": code}


# ------------------------------------------------------------ coverage rules
def test_title_mention_alone_is_not_coverage():
    """Mission: never mark covered because a word appears in a title."""
    rec = _rec("Metaclasses deep dive",
               "We print hello with print() and store a list of numbers.")
    ev = concept_evidence(rec)
    meta = ev.get("metaclasses")
    assert meta is not None and meta["title_only"] and not meta["substantive"]


def test_print_example_is_not_advanced():
    level, conf, reasons = difficulty_from_concepts(
        _rec("First program", "Use print() to show text. print is a function.",
             code="print('hi')"))
    assert level != ADVANCED, reasons


def test_asyncio_construct_is_not_beginner():
    code = ("import asyncio\nasync def main():\n"
            "    await asyncio.gather(asyncio.sleep(1))\n"
            "asyncio.run(main())")
    rec = _rec("Async demo",
               "async def functions are coroutines; await suspends them. "
               "asyncio runs an event loop and create_task schedules work.",
               code=code, record_type="code")
    level, conf, reasons = difficulty_from_concepts(rec)
    assert level == ADVANCED, reasons
    assert conf >= 0.7


def test_metaclass_and_protocol_content_is_not_beginner():
    rec = _rec("Advanced typing",
               "A Protocol declares structural typing; a TypeVar provides "
               "generics and overload refines the signature for mypy.",
               difficulty="advanced")
    level, _conf, reasons = difficulty_from_concepts(rec)
    assert level == ADVANCED, reasons


def test_ast_construct_detection():
    assert "AsyncFunctionDef" in ast_constructs("async def f():\n    pass")
    assert "ListComp" in ast_constructs("x = [i for i in range(3)]")
    assert ast_constructs("def broken(:") == set()   # unparseable, no crash


def test_coverage_matrix_reports_gaps_honestly():
    cov = build_coverage([
        _rec("Variables", "Assignment binds a name; a variable holds a value."),
    ])
    assert cov["levels"][BEGINNER]["covered_concepts"] >= 1
    assert cov["levels"][ADVANCED]["coverage_pct"] == 0
    gaps = {g["concept"] for g in cov["gaps"]}
    assert "metaclasses" in gaps and "async and await" in gaps
    for gap in cov["gaps"]:
        assert gap["reason"] in ("no_substantive_evidence",
                                 "title_only_mentions")
    assert all(c.level in (BEGINNER, "intermediate", ADVANCED)
               for c in CURRICULUM)
    assert BY_NAME["async and await"].level == ADVANCED


def test_difficulty_unknown_when_mixed():
    rec = _rec("Mixed",
               "A list comprehension builds a list, then print shows it. "
               "Also uses a metaclass with __init_subclass__ and a descriptor "
               "implementing __get__ and __set_name__.")
    level, conf, reasons = difficulty_from_concepts(rec)
    assert level in ("intermediate", "advanced", "")
    assert isinstance(conf, float)


# ------------------------------------------------------------ ledger contract
@pytest.fixture()
def export_dir(tmp_path):
    """The exact nested shape from the reported Kaggle run."""
    recs = [
        Record(id="r1", text="Python decorators explained." * 6,
               record_type="coding_qa", topic="Python programming",
               difficulty="advanced", language="en", verdict="LIKELY",
               source_provider="reference",
               source_url="https://docs.python.org/3/howto/descriptor.html",
               source_id="docs.python.org",
               license="Python-Software-Foundation-2.0", content_bytes=400,
               http_status=200, collected_at="2026-12-20T10:00:00+00:00"),
        Record(id="r2", text="asyncio coroutines and await." * 6,
               record_type="document", topic="Python programming",
               difficulty="intermediate", language="en", verdict="VERIFIED",
               source_provider="github",
               source_url="https://github.com/python/cpython",
               source_id="python/cpython", license="PSF-2.0",
               content_bytes=500, http_status=200,
               collected_at="2026-12-20T10:02:00+00:00"),
    ]
    with open(tmp_path / "data-00000.jsonl", "w", encoding="utf-8") as d, \
            open(tmp_path / "source-00000.jsonl", "w", encoding="utf-8") as s:
        for r in recs:
            d.write(json.dumps(dataset_view(r)) + "\n")
            s.write(json.dumps(source_view(r)) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"dataset_name": "t", "records": 2}))
    return tmp_path


def test_clean_rows_carry_no_provenance(export_dir):
    row = json.loads((export_dir / "data-00000.jsonl")
                     .read_text(encoding="utf-8").splitlines()[0])
    for key in ("source_url", "license", "source_provider", "verdict"):
        assert key not in row


def test_inspect_recovers_verdict_license_provider(export_dir):
    """Regression for the reported PENDING / unknown provider / unknown
    license discrepancy: inspect must join the provenance sidecar."""
    res = inspect_export(export_dir)
    assert res["verdicts"] == {"LIKELY": 1, "VERIFIED": 1}
    assert res["providers"] == {"reference": 1, "github": 1}
    assert "PSF-2.0" in res["licenses"]
    assert res["ledger_ok"] is True
    assert "ledger" in res["verdict_source"]


def test_ledger_reconciles_one_to_one(export_dir):
    ledger = build_ledger(export_dir)
    rec = reconcile(ledger)
    assert rec["ok"], rec["problems"]
    assert rec["counts"]["dataset_rows"] == 2
    assert rec["counts"]["source_rows"] == 2
    assert summarize(ledger)["corroborated_records"] == 0


def test_orphan_source_is_reported(export_dir):
    with open(export_dir / "source-00000.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "ghost", "verdict": "LIKELY",
                             "sources": [{"provider": "web", "role": "primary",
                                          "url": "https://x.example/"}]})
                 + "\n")
    rec = reconcile(build_ledger(export_dir))
    assert not rec["ok"]
    assert rec["problems"]["orphan_source_count"] == 1


def test_missing_provenance_is_reported(export_dir):
    (export_dir / "source-00000.jsonl").write_text("", encoding="utf-8")
    rec = reconcile(build_ledger(export_dir))
    assert not rec["ok"]
    assert rec["problems"]["missing_provenance_count"] == 2
    # inspect must surface unresolved verdicts rather than invent PENDING
    res = inspect_export(export_dir)
    assert res["ledger_ok"] is False
    assert res["verdicts"].get("absent") == 2


def test_quarantine_reasons_join_the_ledger(export_dir):
    with open(export_dir / "quarantine.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "q1", "reason_codes": ["low_quality",
                                                          "unknown_license"]})
                 + "\n")
    stats = summarize(build_ledger(export_dir))
    assert stats["quarantine_reasons"]["low_quality"] == 1
    assert stats["quarantine_reasons"]["unknown_license"] == 1
