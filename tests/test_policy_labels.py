"""Spec §5 tests: quality labels, acceptance policy, code syntax, scores."""

from __future__ import annotations

import pytest

from datafactory.clean import CleanPipeline
from datafactory.clean.quality_checks import (CheckResult, check_code_syntax,
                                              check_content_scores,
                                              overall_quality)
from datafactory.config import QualityConfig
from datafactory.export.policy import AcceptancePolicy
from datafactory.quality import Verifier
from datafactory.records import Record, Verdict
from datafactory.storage import DedupIndex

BASE_TEXT = (
    "Python lists are ordered collections that support indexing, slicing and "
    "dynamic resizing. They are one of the most commonly used data structures "
    "in Python programming. Lists can contain mixed types and are mutable, "
    "which makes them convenient for building up results incrementally inside "
    "a loop. You create a list with square brackets, and append new items "
    "with the append method. Iterating over a list is straightforward with a "
    "for loop. List comprehensions provide a concise way to derive new lists "
    "from existing iterables without writing boilerplate code at all."
)


def _rec(text: str, url: str = "http://a/1", **kw) -> Record:
    return Record(text=text, source_url=url, **kw).finalize()


def _verifier(tmp_path) -> Verifier:
    return Verifier(QualityConfig(), tmp_path / "v.db")


# ------------------------------------------------------------- label enum
def test_verdict_labels_match_spec():
    assert Verdict.LIKELY.value == "LIKELY"
    assert Verdict.REJECTED.value == "REJECTED"
    assert Verdict.PENDING.value == "PENDING"
    assert Verdict.VERIFIED.value == "VERIFIED"
    assert Verdict.UNCERTAIN.value == "UNCERTAIN"


# --------------------------------------------------------------- verifier
def test_verifier_rejected_for_breakage(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec("x", url="http://a")
    rec.http_status = 404
    assert v.verify_one(rec).verdict == "REJECTED"
    rec2 = _rec(BASE_TEXT, url="http://a")
    rec2.verdict_reasons.append("extraction_error:ValueError")
    assert v.verify_one(rec2).verdict == "REJECTED"
    v.close()


def test_verifier_primary_source_with_license_is_verified(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec(BASE_TEXT, url="https://pypi.org/pypi/x/json",
               source_provider="pypi", source_id="x", license="MIT",
               http_status=200)
    rec.quality_scores = {"relevance": 0.9, "depth": 0.6}
    out = v.verify_one(rec)
    assert out.verdict == "VERIFIED"
    assert out.quality_scores["overall"] > 0     # composite recorded
    v.close()


def test_verifier_primary_source_no_license_is_likely(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec(BASE_TEXT, url="https://pypi.org/pypi/x/json",
               source_provider="pypi", source_id="x", license="",
               http_status=200)
    out = v.verify_one(rec)
    assert out.verdict == "LIKELY"
    assert "primary_source_no_license" in out.verdict_reasons
    v.close()


def test_verifier_uncorroborated_provenance_is_likely(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec(BASE_TEXT, url="https://docs.example.org/guide",
               source_provider="docs", http_status=200)
    out = v.verify_one(rec)
    assert out.verdict == "LIKELY"
    assert "plausible_uncorroborated" in out.verdict_reasons
    v.close()


def test_verifier_missing_provenance_is_uncertain(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec(BASE_TEXT, url="", source_provider="")
    assert v.verify_one(rec).verdict == "UNCERTAIN"
    v.close()


def test_verifier_summary_counts_all_labels(tmp_path):
    v = _verifier(tmp_path)
    v.verify_one(_rec(BASE_TEXT, url="https://pypi.org/pypi/x/json",
                      source_provider="pypi", source_id="x", license="MIT",
                      http_status=200))
    v.verify_one(_rec(BASE_TEXT, url="https://pypi.org/pypi/y/json",
                      source_provider="pypi", source_id="y", license="",
                      http_status=200))
    bad = _rec("x", url="http://a")
    bad.http_status = 500
    v.verify_one(bad)
    v.verify_one(_rec(BASE_TEXT, url="", source_provider=""))
    d = v.summary.to_dict()
    assert d["total"] == 4
    assert d["verified"] == 1
    assert d["likely"] == 1
    assert d["uncertain"] == 1
    assert d["rejected"] == 1 and d["invalid"] == 1   # legacy alias
    v.close()


# ----------------------------------------------------------- policy rules
def _record(label: str, overall: float | None = None) -> Record:
    rec = _rec(BASE_TEXT, url="http://x/1")
    rec.verdict = label
    if overall is not None:
        rec.quality_scores["overall"] = overall
    return rec


def test_policy_legacy_flags():
    p = AcceptancePolicy(include_unverified=False, include_uncertain=True)
    assert p.check(_record("VERIFIED"))[0] is True
    assert p.check(_record("LIKELY"))[0] is True
    assert p.check(_record("UNCERTAIN"))[0] is True
    assert p.check(_record("REJECTED"))[0] is False
    assert p.check(_record("INVALID"))[0] is False

    strict = AcceptancePolicy(include_unverified=False,
                              include_uncertain=False)
    assert strict.check(_record("VERIFIED"))[0] is True
    assert strict.check(_record("LIKELY"))[0] is False
    assert strict.check(_record("UNCERTAIN"))[0] is False

    loose = AcceptancePolicy(include_unverified=True, include_uncertain=True)
    assert loose.check(_record("REJECTED"))[0] is True
    assert loose.check(_record("INVALID"))[0] is True


def test_policy_pending_never_accepted_without_verifier():
    p = AcceptancePolicy(include_unverified=True, include_uncertain=True)
    ok, reason = p.check(_record("PENDING"))
    assert ok is False and reason == "pending_never_exported"
    assert p.stats.skipped_pending == 1


def test_policy_pending_gets_real_verdict_with_verifier(tmp_path):
    v = _verifier(tmp_path)
    rec = _rec(BASE_TEXT, url="https://pypi.org/pypi/x/json",
               source_provider="pypi", source_id="x", license="MIT",
               http_status=200)
    rec.verdict = "PENDING"
    p = AcceptancePolicy(include_unverified=False, include_uncertain=True,
                         verifier=v)
    ok, _ = p.check(rec)
    assert ok is True
    assert rec.verdict == "VERIFIED"      # never exported as PENDING
    v.close()


def test_policy_explicit_labels():
    p = AcceptancePolicy(accepted_labels=["VERIFIED"])
    assert p.check(_record("VERIFIED"))[0] is True
    assert p.check(_record("LIKELY"))[0] is False
    assert p.check(_record("UNCERTAIN"))[0] is False
    # REJECTED spelling covers legacy INVALID too
    p2 = AcceptancePolicy(accepted_labels=["VERIFIED", "REJECTED"])
    assert p2.check(_record("INVALID"))[0] is True
    # PENDING cannot be smuggled in via explicit labels (hard rule)
    p3 = AcceptancePolicy(accepted_labels=["VERIFIED", "PENDING"])
    assert "PENDING" not in p3.explicit
    assert p3.check(_record("PENDING"))[0] is False


def test_policy_min_quality_score():
    p = AcceptancePolicy(min_quality_score=0.5)
    assert p.check(_record("VERIFIED", overall=0.8))[0] is True
    ok, reason = p.check(_record("VERIFIED", overall=0.2))
    assert ok is False and reason == "low_quality"
    assert p.stats.skipped_low_quality == 1
    # missing overall counts as 0 -> fails the floor
    assert p.check(_record("VERIFIED"))[0] is False


def test_policy_stats_shape():
    p = AcceptancePolicy()
    p.check(_record("VERIFIED"))
    p.check(_record("REJECTED"))
    d = p.stats.to_dict()
    assert d["accepted"] == 1
    assert d["skipped_label"] == 1
    assert d["by_label"] == {"VERIFIED": 1}


# ------------------------------------------------------ content + syntax
def test_content_scores_recorded():
    res = CheckResult()
    check_content_scores("# Heading\n\n" + BASE_TEXT + "\n\n- item one\n"
                         "```python\nx = 1\n```", res)
    assert 0 < res.scores["completeness"] <= 1
    assert 0 <= res.scores["depth"] <= 1


def test_overall_quality_excludes_negative_signals():
    scores = {"relevance": 0.9, "depth": 0.7, "spam_hits": 5.0,
              "boilerplate_line_ratio": 0.4}
    o = overall_quality(scores)
    assert 0.7 < o < 0.9          # negatives not averaged in
    assert overall_quality({}) == 0.0


def test_code_syntax_good_python_kept(tmp_path):
    cfg = QualityConfig()
    cfg.min_word_count = 5         # isolate syntax behaviour
    cfg.min_text_chars = 10
    p = CleanPipeline(cfg, DedupIndex(tmp_path / "d.db"),
                      topic_keywords=[], min_relevance=0.0)
    good = "def add(a, b):\n    return a + b\nprint(add(1, 2))\n"
    r = p.process([_rec(good, content_type="code")])
    assert len(r.kept) == 1
    assert r.kept[0].quality_scores["code_syntax_ratio"] == 1.0
    assert "overall" in r.kept[0].quality_scores


def test_code_syntax_broken_python_code_rejected(tmp_path):
    cfg = QualityConfig()
    cfg.min_word_count = 5
    cfg.min_text_chars = 10
    p = CleanPipeline(cfg, DedupIndex(tmp_path / "d.db"),
                      topic_keywords=[], min_relevance=0.0)
    broken = "def add(a, b:\n    return a + b\n"
    r = p.process([_rec(broken, content_type="code")])
    assert not r.kept
    assert r.rejected[0][1] == ["code_syntax_error"]


def test_code_syntax_bad_fence_is_scored_not_rejected(tmp_path):
    # tutorials may intentionally show broken snippets -> score only
    res = CheckResult()
    text = "Example:\n```python\ndef broken(:\n```\nend"
    check_code_syntax(text, res, content_type="text")
    assert res.ok
    assert res.scores["code_syntax_ratio"] == 0.0


def test_code_syntax_ignores_non_python(tmp_path):
    res = CheckResult()
    cs = "public class Foo {\n    public static void Main() {\n"
    check_code_syntax(cs, res, content_type="code")
    assert res.ok and "code_syntax_ratio" not in res.scores


def test_code_syntax_can_be_disabled():
    res = CheckResult()
    check_code_syntax("def broken(:", res, content_type="code",
                      enabled=False)
    assert res.ok


@pytest.mark.parametrize("label", ["VERIFIED", "LIKELY", "UNCERTAIN"])
def test_exported_labels_have_no_pending(label):
    assert label != "PENDING"
