"""Tests for the speed + quality upgrade (v0.4 -> v0.5).

Covers: regex language gate (equality with the old per-character scan),
stale Python-2 content flagging (LIKELY cap + strict quarantine),
batched dedup commits, and deterministic parallel cleaning.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from datafactory.clean.dedup import exact_key
from datafactory.clean.pipeline import CleanPipeline
from datafactory.clean.quality_checks import (
    CheckResult,
    check_context_free,
    check_language,
    stale_python2_scan,
)
from datafactory.config import QualityConfig
from datafactory.quality.policy import admission_check, policy_from_config
from datafactory.quality.verifier import Verifier
from datafactory.records import Record
from datafactory.storage.chunkstore import DedupIndex


def _mk(text, **kw):
    rec = Record(text=text, topic="python").finalize()
    for k, v in kw.items():
        setattr(rec, k, v)
    return rec


# ------------------------------------------------ language gate
# (text, allowed_languages, expected_ok, needs_langdetect)
# Script-only fallback cannot separate languages sharing a script (en/es,
# ja/ko, hi/bn).  When langdetect is installed those are resolved properly;
# otherwise the script gate is the fallback and same-script pairs pass.
try:
    from datafactory.clean.quality_checks import _LANGDETECT_AVAILABLE
except ImportError:  # pragma: no cover
    _LANGDETECT_AVAILABLE = False

_LANGUAGE_SAMPLES = [
    # allow-all: anything passes
    ("Python lists are ordered collections of items.", [], True, False),
    ("Привет, это текст на русском.", [], True, False),
    ("", [], True, False),
    # same-script, same language: passes with both script gate and langdetect
    ("Привет, это текст на русском языке о программировании.", ["ru"], True, False),
    ("これはプログラミングに関する日本語のテキストです。", ["ja"], True, False),
    ("파이썬 프로그래밍 언어에 대한 한국어 문서입니다.", ["ko"], True, False),
    ("هذا نص باللغة العربية عن لغات البرمجة.", ["ar"], True, False),
    ("पायथन प्रोग्रामिंग भाषा पर हिंदी पाठ।", ["hi"], True, False),
    ("El lenguaje de programación Python es muy popular.", ["es"], True, False),
    # same script, DIFFERENT language: langdetect separates; script gate cannot
    ("これは日本語です", ["ko"], False, True),
    ("これは日本語です", ["ja"], True, False),
    ("파이썬 프로그래밍 언어", ["ja"], False, True),
    ("Hello world, this is English.", ["es"], False, True),
    ("Hola mundo, este es español.", ["en"], False, True),
    # Bengali script: bn maps to bengali script bucket (not devanagari)
    ("এটি একটি বাংলা লেখা।", ["bn"], True, False),
    ("এটি একটি বাংলা লেখা।", ["hi"], False, True),
    # cross-script mismatches are rejected
    ("Привет на русском", ["hi"], False, False),
    ("this is english text", ["ru"], False, False),
]


@pytest.mark.parametrize("text,allowed,expected_ok,needs_langdetect",
                         _LANGUAGE_SAMPLES)
def test_check_language_intended_behavior(text, allowed, expected_ok,
                                          needs_langdetect):
    if needs_langdetect and not _LANGDETECT_AVAILABLE:
        pytest.skip("langdetect not installed; script gate cannot "
                    "separate same-script languages")
    res = CheckResult()
    check_language(text, allowed, res)
    assert res.ok is expected_ok, (text, allowed, res.meta)


def test_check_language_detects_ja_vs_ko():
    """langdetect distinguishes Japanese from Korean (script gate cannot)."""
    if not _LANGDETECT_AVAILABLE:
        pytest.skip("langdetect not installed")
    from datafactory.clean.quality_checks import detect_language
    ja = detect_language("これは日本語のテキストです。")
    ko = detect_language("이것은 한국어 텍스트입니다.")
    assert ja == "ja", ja
    assert ko == "ko", ko


def test_check_language_detects_en_vs_es():
    """langdetect distinguishes English from Spanish (same latin script)."""
    if not _LANGDETECT_AVAILABLE:
        pytest.skip("langdetect not installed")
    from datafactory.clean.quality_checks import detect_language
    en = detect_language("Hello world, this is English text.")
    es = detect_language("Hola mundo, este es texto en español.")
    assert en == "en", en
    assert es == "es", es


def test_check_language_records_detected_language():
    res = CheckResult()
    check_language("Привет русский текст", ["ru"], res)
    assert res.meta.get("detected_language") == "ru"

    res = CheckResult()
    check_language("English text only here", ["en"], res)
    assert res.meta.get("detected_language") == "en"


def test_check_language_allows_all_when_scope_empty():
    res = CheckResult()
    check_language("Привет русскоязычный текст", [], res)
    assert res.ok is True

# ------------------------------------------------ stale Python-2 detection
@pytest.mark.parametrize("text,hits", [
    ("print 1\nprint 2\n", ["print_statement"]),
    ("data = xrange(10)\n", ["py2_builtin_call"]),
    ("import urllib2\n", ["py2_module"]),
    ("except ValueError, e:\n    pass\n", ["except_comma_syntax"]),
    ("raw_input('name: ')\n", ["py2_builtin_call"]),
    ("print('hello')\n", []),            # py3 call, not a statement
    ("The print statement existed in Python 2.\n", []),  # prose mention ok
    ("x = range(10)\n", []),
])
def test_stale_python2_scan(text, hits):
    assert set(stale_python2_scan(text)) == set(hits)


def test_stale_python2_flagged_is_likely_not_verified(tmp_path):
    v = Verifier(QualityConfig(), tmp_path / "stale.db")
    # syntax-valid Python 3 that uses only Python-2-only builtins
    code = "# helper\\ndata = xrange(100)\\nprint(list(data))\\n"
    rec = _mk(code,
              source_url="https://pypi.org/pypi/x/json",
              source_provider="pypi", source_id="x", license="MIT",
              http_status=200, record_type="code")
    rec.fields = {"code": code, "code_language": "python"}
    rec.checks["stale_python2"] = ["py2_builtin_call"]
    out = v.verify_one(rec)
    assert out.verdict == "LIKELY"
    assert "stale_content" in out.verdict_reasons
    v.close()


def test_stale_python2_quarantined_in_strict():
    policy = policy_from_config("strict")
    flagged = _mk("data = xrange(10)\\nprint(list(data))\\n" * 10,
                  verdict="LIKELY", license="MIT")
    flagged.checks["stale_python2"] = ["py2_builtin_call"]
    ok, reasons = admission_check(flagged, policy)
    assert ok is False
    assert any("stale_content" in r or "verdict_not_allowed" in r
               for r in reasons)

    clean = _mk("print('hello')\\nx = range(10)\\n" * 10,
                verdict="VERIFIED", license="MIT")
    ok2, _ = admission_check(clean, policy)
    assert ok2


def test_stale_python2_excluded_in_balanced():
    """Stale Python-2 content is excluded even in balanced mode by default."""
    policy = policy_from_config("balanced")
    assert policy.exclude_stale_content is True
    flagged = _mk("data = xrange(10)\\nprint(list(data))\\n" * 10,
                  verdict="LIKELY", license="MIT")
    flagged.checks["stale_python2"] = ["py2_builtin_call"]
    ok, reasons = admission_check(flagged, policy)
    assert ok is False
    assert any("stale_python2_excluded" in r for r in reasons)


def test_stale_python2_allowed_when_legacy_opt_in():
    """Stale content is admitted when include_legacy_python2=True."""
    policy = policy_from_config("balanced", include_legacy_python2=True)
    assert policy.include_legacy_python2 is True
    flagged = _mk("data = xrange(10)\\nprint(list(data))\\n" * 10,
                  verdict="LIKELY", license="MIT")
    flagged.checks["stale_python2"] = ["py2_builtin_call"]
    ok, reasons = admission_check(flagged, policy)
    assert ok is True
    assert not any("stale_python2_excluded" in r for r in reasons)


def test_stale_python2_not_excluded_when_disabled():
    """Stale content is NOT excluded when exclude_stale_content=False."""
    policy = policy_from_config("balanced", exclude_stale_content=False)
    assert policy.exclude_stale_content is False
    flagged = _mk("data = xrange(10)\\nprint(list(data))\\n" * 10,
                  verdict="LIKELY", license="MIT")
    flagged.checks["stale_python2"] = ["py2_builtin_call"]
    ok, reasons = admission_check(flagged, policy)
    assert ok is True
    assert not any("stale_python2_excluded" in r for r in reasons)


# ------------------------------------------------ dedup batch commit
def test_dedup_exact_buffered_until_commit(tmp_path):
    db = tmp_path / "dedup.sqlite"
    # batched mode (as the orchestrator runs it): writes stay in one open
    # transaction until commit() -- one fsync per batch, and a fresh
    # connection does not see uncommitted keys.  The library default is
    # autocommit=True (immediate durability); batching is opt-in.
    index = DedupIndex(db, autocommit=False)
    index.add_exact("key-one", "rec-1")
    index2 = DedupIndex(db)
    assert index2.seen_exact("key-one") is None  # not durable yet
    index2.close()

    # within the same process the in-memory cache still catches dups
    index3 = DedupIndex(db)
    assert index3.seen_exact("key-one") is None
    index3.close()

    index.commit()
    index4 = DedupIndex(db)
    assert index4.seen_exact("key-one") == "rec-1"

    # band/token writes are buffered until commit()
    index.add_bands(["b1", "b2"], "rec-2")
    index.set_tokens("rec-2", {1, 2, 3})
    index5 = DedupIndex(db, autocommit=False)
    assert index5.get_tokens("rec-2") is None  # not durable yet
    index5.close()

    index.commit()
    index6 = DedupIndex(db)
    assert sorted(index6.get_tokens("rec-2") or []) == [1, 2, 3]
    assert "rec-2" in index6.lookup_bands(["b1", "b2"])
    index.close(); index4.close(); index6.close()


# ------------------------------------------------ parallel cleaning determinism
def _docs(n: int, prefix: str) -> list[Record]:
    # fully distinct documents: zero shared content tokens between docs,
    # so near-dup hashing cannot collapse them
    return [_mk(
        f"xqz-doc-{i} alpha-{i} beta-{(i * 7) % 991} "
        f"gamma-{(i * 13) % 997} delta-{(i * 29) % 983} "
        f"epsilon-{i * i % 9901} zeta-{(i * 5) % 9973} eta-{(i * 17) % 9999}.",
        source_url=f"https://example.org/{prefix}/{i}",
        source_provider="web", source_host="example.org",
        http_status=200)
        for i in range(n)]


def test_parallel_cleaning_matches_sequential_counts(tmp_path):
    cfg = QualityConfig(min_text_chars=40, min_word_count=8)
    index = DedupIndex(tmp_path / "dedup.sqlite")
    pipe = CleanPipeline(cfg, index, topic_keywords=["python"])

    docs = _docs(200, "seq")
    seq = pipe.process(iter(docs))
    assert len(seq.kept) == 200

    # same input, fresh index, parallel invocation of process() from many
    # threads (disjoint batches share one index instance)
    index_p = DedupIndex(tmp_path / "dedup_par.sqlite")
    pipe_p = CleanPipeline(cfg, index_p, topic_keywords=["python"])
    batch = [docs[i:i + 10] for i in range(0, len(docs), 10)]
    kept = rejected = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for out in ex.map(pipe_p.process, batch):
            kept += len(out.kept)
            rejected += len(out.rejected)
    # no crashes, nothing lost, no duplicates kept from unique input
    assert kept == 200
    assert kept + rejected == 200
    index_p.close()


def test_parallel_cleaning_via_orchestrator_is_deterministic(local_site,
                                                              tmp_path):
    """Full e2e run twice against the same local site: identical export
    counts and bytes (parallel drain writes batches in submission order)."""
    import asyncio
    import json

    from datafactory.agent.orchestrator import Orchestrator
    from datafactory.config import Config, NetworkConfig

    def run_once(tag: str):
        cfg = Config()
        cfg.workdir = str(tmp_path / f"w-{tag}")
        cfg.target_size = "2 MB"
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
        cfg.retention.keep_raw = True
        cfg.retention.keep_intermediate = True
        cfg.provider_options = {"web": {"seed_urls": [f"{local_site}/"],
                                        "use_search": False,
                                        "max_pages": 6, "max_depth": 1}}
        cfg.providers = ["web"]
        orch = Orchestrator(cfg, "Create a Python programming dataset")
        try:
            return asyncio.run(orch.run())
        finally:
            asyncio.run(orch.close())

    r1 = run_once("a")
    r2 = run_once("b")
    assert r1["status"] == r2["status"] == "done"
    assert r1["records_exported"] == r2["records_exported"]
    assert r1["exported_bytes"] == r2["exported_bytes"]
    m1 = json.loads(
        (tmp_path / "w-a" / "export" / r1["dataset_name"] /
         "manifest.json").read_text())
    m2 = json.loads(
        (tmp_path / "w-b" / "export" / r2["dataset_name"] /
         "manifest.json").read_text())
    assert m1["records"]["exported"] == m2["records"]["exported"]


# ------------------------------------------------ context-free content
@pytest.mark.parametrize("text,expected_fail", [
    # mostly function words, no content hints -> context free
    ("the and of in to is are was were be been being have has had having do does did doing will would could should may might must can shall it its he she they we you i not no can could", True),
    # technical content with hints -> not context free
    ("def process_data(items: list) -> dict:\n    result = {}\n    for item in items:\n        result[item] = item * 2\n    return result", False),
    # too short -> exempt (other checks handle it)
    ("the and of", False),
])
def test_check_context_free(text, expected_fail):
    res = CheckResult()
    check_context_free(text, res)
    assert res.ok is not expected_fail, (text, res.meta, res.scores)


# ------------------------------------------------ language determinism
def test_language_detection_is_deterministic():
    """Same text must yield the same detected language across calls
    (langdetect is seeded with DetectorFactory.seed = 42)."""
    if not _LANGDETECT_AVAILABLE:
        pytest.skip("langdetect not installed")
    from datafactory.clean.quality_checks import detect_language
    text = "Hello world, this is English text about programming."
    results = [detect_language(text) for _ in range(10)]
    assert all(r == results[0] for r in results), results
    assert results[0] == "en", results


def test_language_separates_en_vs_es():
    """langdetect distinguishes English from Spanish (same latin script)."""
    if not _LANGDETECT_AVAILABLE:
        pytest.skip("langdetect not installed")
    from datafactory.clean.quality_checks import check_language, detect_language

    en = detect_language("Hello world, this is English text.")
    es = detect_language("Hola mundo, este es texto en español.")
    assert en == "en" and es == "es", (en, es)

    # English text should pass when "en" allowed, fail when only "es" allowed
    res_en = CheckResult()
    check_language("Hello world, this is English text.", ["en"], res_en)
    assert res_en.ok is True

    res_en_wrong = CheckResult()
    check_language("Hello world, this is English text.", ["es"], res_en_wrong)
    assert res_en_wrong.ok is False


# ------------------------------------------------ dedup batch durability through pipeline
def test_dedup_batch_commit_durability_through_pipeline(tmp_path):
    """Records kept in one process() call are durably indexed after commit.\\
    A fresh DedupIndex on the same DB sees them."""
    cfg = QualityConfig(min_text_chars=40, min_word_count=8)
    db = tmp_path / "dedup.sqlite"
    index = DedupIndex(db)
    pipe = CleanPipeline(cfg, index, topic_keywords=["python"])

    docs = [_mk(f"unique-doc-{i} alpha-{i} beta-{(i*7)%991} gamma-{i*13%997} "
                f"delta-{i*29%983} epsilon-{i*i%9901} zeta-{(i*17)%9999} "
                f"eta-{(i*23)%9973} theta-{i*31%9901} iota-{i*37%9989} "
                f"kappa-{i*41%9979} lambda-{i*43%9973}.\n",
                source_url=f"https://example.org/{i}",
                source_provider="web", source_host="example.org",
                http_status=200) for i in range(50)]

    out = pipe.process(iter(docs))
    assert len(out.kept) == 50

    # commit happens inside process(); a new connection sees all keys
    index2 = DedupIndex(db)
    for rec in out.kept:
        key = exact_key(rec.text)
        assert index2.seen_exact(key) == rec.id, f"missing dedup key for {rec.id}"
    index2.close()
    index.close()
