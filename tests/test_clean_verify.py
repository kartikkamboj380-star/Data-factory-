"""Cleaning + verification engine tests."""

from __future__ import annotations

from datafactory.clean import CleanPipeline
from datafactory.clean.quality_checks import (CheckResult, check_boilerplate,
                                              check_contradiction,
                                              check_encoding, check_spam,
                                              check_structure)
from datafactory.config import QualityConfig
from datafactory.quality import Verifier
from datafactory.records import Record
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


def _pipeline(tmp_path, keywords=None, min_rel=0.0):
    return CleanPipeline(QualityConfig(),
                         DedupIndex(tmp_path / "d.db"),
                         topic_keywords=keywords or [],
                         min_relevance=min_rel)


# ------------------------------------------------------------------ dedup
def test_exact_duplicate_rejected(tmp_path):
    p = _pipeline(tmp_path)
    r1 = p.process([_rec(BASE_TEXT)])
    assert len(r1.kept) == 1
    r2 = p.process([_rec(BASE_TEXT, url="http://b/2")])
    assert not r2.kept
    assert r2.rejected[0][1] == ["duplicate_exact"]


def test_near_duplicate_rejected(tmp_path):
    p = _pipeline(tmp_path)
    p.process([_rec(BASE_TEXT)])
    near = BASE_TEXT.replace("boilerplate code", "repetitive code")
    r = p.process([_rec(near, url="http://b/2")])
    assert not r.kept
    assert r.rejected[0][1] == ["duplicate_near"]


def test_distinct_text_kept(tmp_path):
    p = _pipeline(tmp_path)
    p.process([_rec(BASE_TEXT)])
    other = (
        "Rust ownership rules ensure memory safety without a garbage "
        "collector. Each value has a single owner, and when the owner goes "
        "out of scope the value is dropped. Borrowing lets other parts of "
        "code read or mutate data under strict compile-time checks. This "
        "prevents dangling pointers, data races and use-after-free bugs at "
        "build time. The borrow checker is the most distinctive feature of "
        "the Rust language itself. Many developers find it challenging at "
        "first but appreciate it later on. " * 2)
    r = p.process([_rec(other, url="http://c/3")])
    assert len(r.kept) == 1


# ------------------------------------------------------------- checks
def test_encoding_check():
    res = CheckResult()
    check_encoding("ok text " * 50, res)
    assert res.ok
    res2 = CheckResult()
    check_encoding("bad�text " * 50, res2)
    assert not res2.ok and "encoding_corruption" in res2.reasons


def test_structure_checks():
    res = CheckResult()
    check_structure("too short", 200, 40, 100_000, res)
    assert "too_short" in res.reasons

    res2 = CheckResult()
    gibberish = "xq7#zz!! " * 100
    check_structure(gibberish, 200, 40, 100_000, res2)
    assert not res2.ok


def test_boilerplate_check():
    text = "\n".join(["Skip to content", "Menu", "Home", "Privacy policy",
                      "Terms of service"] * 10 + [BASE_TEXT])
    res = CheckResult()
    check_boilerplate(text, 0.55, res)
    assert not res.ok


def test_spam_check():
    spam = ("Buy now! Limited time offer! Act now to earn $500 guaranteed "
            "income! ") * 20
    res = CheckResult()
    check_spam(spam, res)
    assert not res.ok


def test_relevance_and_language():
    from datafactory.clean.quality_checks import check_relevance
    res = CheckResult()
    check_relevance(BASE_TEXT, ["python", "list"], 0.03, res)
    assert res.ok and res.scores["relevance"] > 0.03

    res2 = CheckResult()
    check_relevance("completely unrelated gardening text", ["python"], 0.03,
                    res2)
    assert not res2.ok


def test_contradiction_detection():
    res = CheckResult()
    text = BASE_TEXT + (" The maximum packet size is 5 bytes according to "
                        "the specification. The maximum packet size is 7 "
                        "bytes according to the specification. ") * 3
    check_contradiction(text, res)
    assert res.scores.get("contradiction") == 1.0

    res2 = CheckResult()
    check_contradiction(BASE_TEXT, res2)
    assert res2.scores.get("contradiction") == 0.0


def test_contradiction_keeps_record(tmp_path):
    p = _pipeline(tmp_path)
    text = BASE_TEXT + (" The default port is 8080 for the local server. "
                        "The default port is 9090 for the local server. ") * 3
    r = p.process([_rec(text)])
    assert r.kept, "contradiction must not drop the record"
    assert r.kept[0].checks.get("contradiction") is True


# ----------------------------------------------------------- verifier
def test_verdicts(tmp_path):
    v = Verifier(QualityConfig(), tmp_path / "v.db")

    # complete primary source with license -> LIKELY (v0.4 semantics:
    # provenance is NOT verification; only independent evidence verifies)
    rec = _rec(BASE_TEXT, url="https://pypi.org/pypi/x/json",
               source_provider="pypi", source_id="x", license="MIT",
               http_status=200)
    out = v.verify_one(rec)
    assert out.verdict == "LIKELY"
    assert "primary_source_complete_provenance" in out.verdict_reasons

    # missing provenance -> UNCERTAIN
    rec2 = _rec(BASE_TEXT, url="", source_provider="")
    out2 = v.verify_one(rec2)
    assert out2.verdict == "UNCERTAIN"

    # demonstrably broken -> INVALID
    rec3 = _rec("x", url="http://a")
    rec3.http_status = 404
    out3 = v.verify_one(rec3)
    assert out3.verdict == "INVALID"

    # extraction error marker -> INVALID
    rec4 = _rec(BASE_TEXT, url="http://a")
    rec4.verdict_reasons.append("extraction_error:ValueError")
    out4 = v.verify_one(rec4)
    assert out4.verdict == "INVALID"
    v.close()


def test_cross_source_corroboration(tmp_path):
    v = Verifier(QualityConfig(), tmp_path / "v.db")
    fact = ("The GIL in CPython is a mutex that protects access to Python "
            "objects, ensuring that only one thread executes Python byte "
            "code at a time in the standard implementation.")
    # two independently written pages asserting the same fact sentence
    other = ("Threads in this runtime are scheduled by the operating system "
             "and 2 of them rarely execute at once. Multiprocessing is one "
             "way around that limit for programs that are bound by the CPU.")
    a = _rec(BASE_TEXT + " " + fact, url="https://site-a.org/x",
             source_provider="web", http_status=200)
    b = _rec(other + " " + fact,
             url="https://site-b.org/y", source_provider="web",
             http_status=200)
    v.index_facts([a, b])
    a2 = _rec(BASE_TEXT + " " + fact, url="https://site-a.org/x",
              source_provider="web", http_status=200)
    out2 = v.verify_one(a2)
    assert out2.verdict == "VERIFIED"
    assert any("corroborated_by" in r for r in out2.verdict_reasons)
    assert v.summary.corroborated >= 1
    v.close()


def test_mirrors_and_shared_boilerplate_are_not_corroboration(tmp_path):
    """v0.4.0 marked a README published on both GitHub and PyPI VERIFIED."""
    v = Verifier(QualityConfig(), tmp_path / "v.db")
    boiler = ("This project is licensed under the MIT License, see the "
              "LICENSE file for details about what is allowed.")
    github = _rec(BASE_TEXT + " " + boiler, url="https://github.com/o/tool",
                  source_provider="github", source_id="o/tool",
                  http_status=200)
    # same project on the registry
    pypi = _rec(BASE_TEXT + " " + boiler, url="https://pypi.org/pypi/tool",
                source_provider="pypi", source_id="tool", http_status=200)
    # an unrelated page copying the text verbatim
    copy = _rec(BASE_TEXT, url="https://copies.example.net/tool",
                source_provider="web", http_status=200)
    unrelated = _rec("Sorting is stable in this language. " + boiler,
                     url="https://other.example.com/z",
                     source_provider="web", http_status=200)
    v.index_facts([github, pypi, copy, unrelated])
    assert v.corroborated_hosts(github) == set()
    assert v.verify_one(github).verdict == "LIKELY"
    v.close()
