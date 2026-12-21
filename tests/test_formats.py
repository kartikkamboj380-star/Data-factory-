"""Structured task formats + provenance separation tests (spec §4, §6)."""

from __future__ import annotations

import pytest

from datafactory.formats import (TASK_COLUMNS, TASK_SCHEMAS, clean_view,
                                 content_hash, convert_task_record,
                                 provenance_view, resolve_task_format,
                                 to_task_record, validate_task_record)
from datafactory.records import Record


def _rec(**kw) -> Record:
    defaults = dict(text="A paragraph of real educational content about "
                         "programming concepts with enough words to pass "
                         "every minimum length check in the pipeline.",
                    title="Intro", source_url="https://docs.a.org/x",
                    source_provider="docs", license="CC-BY-4.0",
                    verdict="VERIFIED")
    defaults.update(kw)
    return Record(**defaults).finalize()


# ---------------------------------------------------------------- schemas
def test_schemas_match_spec_examples():
    assert set(TASK_SCHEMAS) == {"instruction", "qa", "code", "docs"}
    assert "instruction" in TASK_SCHEMAS["instruction"]
    assert "evidence_status" in TASK_SCHEMAS["qa"]
    assert "expected_answer" in TASK_SCHEMAS["code"]
    assert "section" in TASK_SCHEMAS["docs"]
    # stable union columns for csv/parquet
    assert TASK_COLUMNS[0] == "id"
    assert len(TASK_COLUMNS) == len(set(TASK_COLUMNS))


def test_resolve_task_format_auto_and_explicit():
    assert resolve_task_format(_rec(content_type="qa")) == "qa"
    assert resolve_task_format(_rec(content_type="code")) == "code"
    assert resolve_task_format(_rec(content_type="markdown")) == "docs"
    assert resolve_task_format(_rec(), fmt="instruction") == "instruction"
    with pytest.raises(ValueError):
        resolve_task_format(_rec(), fmt="summarize")


def test_docs_conversion():
    d = to_task_record(_rec(content_type="markdown", topic="python"))
    assert set(d) == set(TASK_SCHEMAS["docs"]) | {"id"}
    assert d["content"].startswith("A paragraph")
    assert d["topic"] == "python"
    assert validate_task_record(d, "docs") == []


def test_qa_conversion_requires_real_question():
    # genuine question signal -> qa schema
    q = _rec(content_type="qa", title="What is a closure in Python?")
    d, fmt = convert_task_record(q)
    assert fmt == "qa"
    assert d["question"].endswith("?")
    assert d["evidence_status"] == "verified"
    assert validate_task_record(d, "qa") == []

    # no question signal -> honest fallback to docs (no fabrication)
    fake = _rec(content_type="qa", title="Notes about lists")
    d2, fmt2 = convert_task_record(fake)
    assert fmt2 == "docs"
    assert "question" not in d2


def test_code_conversion():
    c = _rec(content_type="code",
             text="def add(a, b):\n    return a + b\n")
    c.extraction = {"language": "python", "task": "explain"}
    d, fmt = convert_task_record(c)
    assert fmt == "code"
    assert d["language"] == "python"
    assert d["task"] == "explain"
    assert "def add" in d["code"]
    assert validate_task_record(d, "code") == []


def test_instruction_conversion():
    d, fmt = convert_task_record(_rec(title="Learn lists"),
                                 fmt="instruction")
    assert fmt == "instruction"
    assert d["instruction"] == "Learn lists"
    assert d["output"]
    assert validate_task_record(d, "instruction") == []


def test_validation_catches_empty_required():
    d = {"id": "x", "title": "", "section": "", "content": "   ",
         "topic": "", "language": "en"}
    errs = validate_task_record(d, "docs")
    assert "empty_required:content" in errs
    errs2 = validate_task_record({"id": "x"}, "qa")
    assert any(e.startswith("missing_field") for e in errs2)
    assert validate_task_record({}, "nope")[0].startswith("unknown_format")


def test_evidence_status_mapping():
    for verdict, status in (("VERIFIED", "verified"), ("LIKELY", "likely"),
                            ("UNCERTAIN", "uncertain")):
        d, fmt = convert_task_record(
            _rec(content_type="qa", title="Q?"), )
        # force verdict then reconvert
        r = _rec(content_type="qa", title="Q?", verdict=verdict)
        d2, _ = convert_task_record(r)
        assert d2["evidence_status"] == status
        del d, fmt


# ------------------------------------------------------------ provenance
def test_provenance_view_has_audit_fields():
    r = _rec()
    p = provenance_view(r)
    for key in ("source_url", "source_provider", "license", "collected_at",
                "content_hash", "verdict", "quality_scores", "origin",
                "retrieved_via"):
        assert key in p
    assert p["content_hash"] == content_hash(r.text)
    assert len(p["content_hash"]) == 64


def test_clean_view_hides_provenance_by_default():
    r = _rec()
    d = clean_view(r)
    for leak in ("source_url", "source_provider", "collected_at", "verdict",
                 "license", "content_hash"):
        assert leak not in d, f"{leak} leaked into model-facing text"
    assert d["id"] == r.id          # join key retained


def test_clean_view_inline_legacy_mode():
    r = _rec()
    d = clean_view(r, inline_provenance=True)
    assert d["source_url"] == r.source_url   # legacy merged layout
    assert d["verdict"] == "VERIFIED"
    assert d["content"]                      # task fields still present
    assert "content_hash" not in d           # sidecar-only field


def test_two_views_join_on_id():
    r = _rec()
    clean = clean_view(r)
    prov = provenance_view(r)
    assert clean["id"] == prov["id"]
    assert prov["source_url"] in ("https://docs.a.org/x",)
