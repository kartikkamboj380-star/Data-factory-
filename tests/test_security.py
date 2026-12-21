"""Security: credential redaction + safety filtering (spec §10)."""

from __future__ import annotations

from datafactory.clean import CleanPipeline
from datafactory.clean.quality_checks import CheckResult, check_safety
from datafactory.clean.redact import contains_credential, redact
from datafactory.config import QualityConfig
from datafactory.records import Record
from datafactory.storage import DedupIndex


def _pipeline(tmp_path, **cfg_kw):
    cfg = QualityConfig()
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    return CleanPipeline(cfg, DedupIndex(tmp_path / "d.db"),
                         topic_keywords=[], min_relevance=0.0)


def _rec(text: str, url: str = "http://a/1") -> Record:
    return Record(text=text, source_url=url).finalize()


# ------------------------------------------------------------- redaction
def test_redacts_common_credential_formats():
    cases = [
        ("key AKIAIOSFODNN7EXAMPLE here", "aws_access_key"),
        ("token ghp_abcdefghijklmnopqrstuvwxyz123456", "github_token"),
        ("use hf_abcdefghijklmnopqrstuvwxyz123456 please",
         "huggingface_token"),
        # NB: assembled at runtime so the committed source itself never
        # contains a contiguous secret-shaped literal (push protection).
        ("slack xox" + "b-1234567890-abcde" + "fghijklmnop", "slack_token"),
        ("stripe sk_" + "live_abcdefghijklmnop" + "qrstuvwx", "stripe_key"),
        ("jwt eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
         "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
         "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", "jwt"),
    ]
    for text, rule in cases:
        out, hits = redact(text)
        assert rule in hits, f"{rule} not detected in {text!r}"
        assert "[REDACTED" in out
        assert text.split()[1] not in out or rule == "email"


def test_redacts_private_key_block():
    text = ("-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQ...\n"
            "-----END RSA PRIVATE KEY-----\n")
    out, hits = redact(text)
    assert hits == ["private_key"]
    assert "MIIEpAIBAAKCAQ" not in out


def test_redacts_secret_assignments():
    out, hits = redact("password: hunter2secret99 and api_key=abcd1234efgh")
    assert hits.count("secret_assignment") >= 2
    assert "hunter2secret99" not in out
    assert "abcd1234efgh" not in out


def test_redacts_emails_by_default_and_toggle():
    out, hits = redact("contact user@example.com for info")
    assert hits == ["email"] and "[REDACTED:email]" in out
    out2, hits2 = redact("contact user@example.com",
                         redact_emails=False)
    assert hits2 == [] and "user@example.com" in out2


def test_redact_leaves_clean_text_alone():
    text = "Python lists are ordered collections with dynamic resizing."
    out, hits = redact(text)
    assert out == text and hits == []


def test_contains_credential():
    assert contains_credential("api_key=abcdefghij1234")
    assert not contains_credential("plain prose without secrets")
    assert not contains_credential("mail me at a@b.co")   # email excluded


def test_pipeline_redacts_before_dedup(tmp_path):
    p = _pipeline(tmp_path)
    secret = ("Config value password: hunter2secret99 loaded at startup. "
              + "word " * 60)
    r1 = p.process([_rec(secret, url="http://a/1")])
    assert len(r1.kept) == 1
    assert "hunter2secret99" not in r1.kept[0].text
    assert "[REDACTED]" in r1.kept[0].text
    assert r1.kept[0].checks["redactions"]
    assert any(k.startswith("redact:") for k in r1.stats)

    # same content, different secret -> identical after redaction -> dup
    secret2 = ("Config value password: othersecretvalue42 loaded at startup. "
               + "word " * 60)
    r2 = p.process([_rec(secret2, url="http://b/2")])
    assert not r2.kept
    assert r2.rejected[0][1] == ["duplicate_exact"]


def test_pipeline_counts_redaction_stats(tmp_path):
    p = _pipeline(tmp_path)
    text = ("reach us at dev@example.com for support about "
            + "programming topics " * 30)
    r = p.process([_rec(text)])
    assert r.kept
    assert r.stats.get("redact:email", 0) == 1


# ---------------------------------------------------------- safety filter
def test_safety_rejects_harmful_instructions():
    res = check_safety("First, how to hack into a bank account in minutes.",
                       CheckResult())
    assert not res.ok and res.reasons == ["unsafe_content"]
    res2 = check_safety("we will build a ransomware sample tonight",
                        CheckResult())
    assert not res2.ok


def test_safety_allows_educational_content():
    for text in ("This chapter explains how TLS handshakes work.",
                 "SQL injection is a common vulnerability class; parameterized "
                 "queries prevent it entirely.",
                 "The global interpreter lock limits CPU-bound threads."):
        assert check_safety(text, CheckResult()).ok, text


def test_pipeline_safety_reject(tmp_path):
    p = _pipeline(tmp_path)
    text = ("malware tutorial: how to hack into a corporate network step "
            + "by step " + "detail " * 40)
    r = p.process([_rec(text)])
    assert not r.kept
    assert "unsafe_content" in r.rejected[0][1]


def test_safety_filter_can_be_disabled(tmp_path):
    p = _pipeline(tmp_path, safety_filter=False)
    text = ("malware tutorial: how to hack into a corporate network step "
            + "by step " + "detail " * 40)
    r = p.process([_rec(text)])
    assert r.kept      # toggle respected (config-driven)


def test_config_security_defaults():
    cfg = QualityConfig()
    assert cfg.redact_emails is True
    assert cfg.safety_filter is True
