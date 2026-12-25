"""Authoritative source seeding + provider outcome classification (Part C)."""
from __future__ import annotations

import pytest

from datafactory.agent.planner import (ProviderPlan, authoritative_seeds,
                                       build_plan)
from datafactory.config import Config
from datafactory.discovery.health import (AUTH_OR_FORBIDDEN, MISCONFIGURED,
                                         NETWORK_BLOCKED, NO_RESULTS, OK,
                                         RATE_LIMITED, classify_provider,
                                         provider_health)
from datafactory.discovery.source_registry import (SCOPE_ECOSYSTEM,
                                                  SCOPE_LANGUAGE, SCOPE_STDLIB,
                                                  license_eligibility,
                                                  seed_urls, sources_for)


# ------------------------------------------------------------ registry
def test_python_seeds_are_authoritative_only():
    seeds = authoritative_seeds(language="python", text="python data")
    hosts = {u.split("/")[2] for u in seeds["seed_urls"]}
    assert hosts <= {"docs.python.org", "peps.python.org",
                     "packaging.python.org"}
    assert seeds["seed_urls"] and seeds["source_ids"]


def test_ecosystem_docs_require_explicit_scope():
    default = sources_for(scopes=[SCOPE_LANGUAGE, SCOPE_STDLIB],
                          language="python")
    assert not [s for s in default if s.requires_explicit_scope]
    named = sources_for(scopes=[SCOPE_LANGUAGE, SCOPE_STDLIB, SCOPE_ECOSYSTEM],
                        language="python", explicit_projects=["pytest"])
    assert any(s.source_id == "docs-pytest-org" for s in named)


def test_operator_deny_policy_wins_over_registry():
    srcs = sources_for(scopes=[SCOPE_LANGUAGE], language="python")
    assert seed_urls(srcs, deny_domains=["docs.python.org"])
    assert seed_urls(srcs, deny_domains=["python.org"]) == []


def test_unknown_license_is_never_marked_permissive():
    src = sources_for(scopes=[SCOPE_LANGUAGE], language="python")[0]
    verdict = license_eligibility(src)
    assert verdict["eligible"] and verdict["evidence"]
    unknown = src.__class__(**{**src.__dict__, "license": "",
                               "license_status": "unknown"})
    gate = license_eligibility(unknown)
    assert gate["eligible"] is False
    assert "quarantine" in gate["action"]


def test_non_python_language_gets_no_python_seeds():
    assert authoritative_seeds(language="c#", text="c sharp data") \
        ["seed_urls"] == []


# ------------------------------------------------------------ plan wiring
def test_docs_provider_receives_seed_urls():
    """The reported zero-result bug: docs had no seeds and skipped silently."""
    plan = build_plan("I want Python data beginner to advanced.", Config())
    docs = [p for p in plan.providers if p.name == "docs"]
    assert docs, "python requests must plan a docs provider"
    assert docs[0].options.get("seed_urls"), docs[0].options
    assert any("docs seeds" in n for n in plan.notes)


def test_csharp_plan_records_the_missing_seeds_reason():
    plan = build_plan("Create C# data for beginners to advanced", Config())
    docs = [p for p in plan.providers if p.name == "docs"]
    if docs:
        assert not docs[0].options.get("seed_urls")
        assert docs[0].options["no_seeds_reason"]
        assert any("no allowlisted" in n for n in plan.notes)


def test_stale_python2_detection():
    from datafactory.discovery.source_registry import looks_like_stale_python2
    assert looks_like_stale_python2("Works on Python 2 only; use print \"x\" "
                                   "and d.has_key(k)")
    assert not looks_like_stale_python2("Use print() with f-strings in 3.12")


# ------------------------------------------------------------ health
def test_docs_zero_is_misconfigured_not_no_results():
    row = classify_provider("docs", result="ok:0", produced=0, options={},
                            required_options=("seed_urls",))
    assert row["status"] == MISCONFIGURED
    assert "seed_urls" in row["detail"]


def test_web_zero_with_seeds_is_genuine_no_results():
    row = classify_provider("web", result="ok:0", produced=0,
                           options={"seed_urls": ["https://x.example/"]})
    assert row["status"] == NO_RESULTS


@pytest.mark.parametrize("text,expected", [
    ("gitlab search failed: [Errno -2] Name or service not known",
     NETWORK_BLOCKED),
    ("gitlab search failed: 429 Too Many Requests", RATE_LIMITED),
    ("gitlab search failed: 401 unauthorized", AUTH_OR_FORBIDDEN),
    ("gitlab search failed: 500 Internal Server Error", "api_failure"),
])
def test_search_failed_is_classified_by_evidence(text, expected):
    row = classify_provider("gitlab", result="error:SearchFailed",
                            error_text=text)
    assert row["status"] == expected
    assert row["hint"]


def test_provider_not_in_plan_is_disabled():
    assert classify_provider("gitlab", enabled=False,
                             result="")["status"] == "disabled"


def test_producer_reports_ok_count():
    assert classify_provider("reference", result="ok:398")["status"] == OK


def test_health_block_lists_non_contributing_providers():
    plans = [ProviderPlan("docs", {}), ProviderPlan("web", {"seed_urls": ["x"]}),
             ProviderPlan("gitlab", {})]
    health = provider_health(plans, {"docs": "ok:0", "web": "ok:0",
                                     "gitlab": "error:SearchFailed"},
                            errors={"gitlab": "gitlab search failed: 502"})
    assert set(health["by_status"]) <= {MISCONFIGURED, NO_RESULTS,
                                        NETWORK_BLOCKED, RATE_LIMITED,
                                        AUTH_OR_FORBIDDEN, "api_failure", OK}
    assert len(health["non_contributing"]) == 3
    assert health["providers"][2]["status"] == "api_failure"


def test_health_never_claims_untested_providers():
    health = provider_health([ProviderPlan("pypi", {})], {})
    row = health["providers"][0]
    assert row["status"] in ("no_results", "undetermined", "misconfigured",
                            "disabled", "not_run")
    assert row["produced"] in (0, None)
