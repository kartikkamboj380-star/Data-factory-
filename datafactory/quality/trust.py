"""Per-dimension trust labels for exported records.

One verdict cannot say *what* was checked, so every record also carries a
status per dimension.  Statuses mean:

* ``VERIFIED``    — confirmed by independent evidence with a documented method
  (corroboration on an independent, non-mirrored site; code executed in the
  sandbox).
* ``LIKELY``      — supported by source metadata or a heuristic check, not
  independently confirmed.
* ``UNCERTAIN``   — a check ran and the evidence is weak or conflicting.
* ``INVALID``     — a check failed.
* ``NOT_CHECKED`` — no check ran, or there was nothing to check.

Provenance is not correctness: a recorded source never raises ``factual``.
"""

from __future__ import annotations

from typing import Any

from ..licensing import allows_derivatives
from ..records import Record
from .content_analysis import chunk_completeness

_CODE_TYPES = ("code", "coding_qa", "code_completion")


def is_redistributable(rec: Record) -> bool:
    """True only for a recognised (SPDX) license that allows adapted copies;
    unknown is never assumed."""
    return bool((rec.license or "").strip()) and allows_derivatives(rec.license)


def _evidence(rec: Record, validator: str) -> str:
    for entry in reversed(rec.verification_evidence):
        if entry.get("validator") == validator:
            return str(entry.get("status") or "")
    return ""


def _source(rec: Record) -> dict[str, Any]:
    recorded = bool(rec.source_url and rec.source_provider
                    and rec.collected_at)
    return {"status": "LIKELY" if recorded else "UNCERTAIN",
            "method": "retrieval metadata recorded by the collector"}


def _license(rec: Record) -> dict[str, Any]:
    evidence = rec.extraction.get("license_evidence") or {}
    if rec.license:
        status = "LIKELY"       # declared by metadata, license text not read
    elif evidence:
        status = "UNCERTAIN"    # a statement exists but is not recognised
    else:
        status = "NOT_CHECKED"
    return {"status": status, "spdx": rec.license,
            "redistributable": is_redistributable(rec), "evidence": evidence}


def _topic(rec: Record) -> dict[str, Any]:
    score = rec.quality_scores.get("relevance")
    if score is None:
        return {"status": "NOT_CHECKED", "score": None}
    return {"status": "LIKELY" if score > 0 else "UNCERTAIN", "score": score,
            "method": "topic keywords in the content"}


def _completeness(rec: Record) -> dict[str, Any]:
    fields = rec.fields
    issues: list[str] = []
    if rec.record_type in ("qa", "gk", "math", "reasoning", "mcq"):
        issues = [f"missing_{k}" for k in ("question", "answer")
                  if not str(fields.get(k, "")).strip()]
    elif rec.record_type in _CODE_TYPES:
        if not str(fields.get("instruction", "")).strip():
            issues = ["no_instruction"]
    else:
        body = str(fields.get("body") or rec.text)
        issues = chunk_completeness(body)["reasons"]
    return {"status": "UNCERTAIN" if issues else "LIKELY", "issues": issues}


def _language(rec: Record) -> dict[str, Any]:
    ev = rec.checks.get("language_evidence") or {}
    conf = ev.get("confidence")
    if not rec.language:
        status = "UNCERTAIN" if ev else "NOT_CHECKED"
    else:
        status = "LIKELY" if conf is None or conf >= 0.6 else "UNCERTAIN"
    return {"status": status, "code": rec.language, "confidence": conf,
            "method": "unicode script and function words"}


def _factual(rec: Record) -> dict[str, Any]:
    if rec.checks.get("contradiction"):
        return {"status": "UNCERTAIN", "method": "internal numeric conflict"}
    hosts = [r.split(":", 1)[1] for r in rec.verdict_reasons
             if r.startswith("corroborated_by:")]
    if hosts and rec.verdict == "VERIFIED":
        return {"status": "VERIFIED", "corroborated_by": hosts[0].split(","),
                "method": "same statement on an independent, non-mirrored site"}
    return {"status": "NOT_CHECKED"}


def _code(rec: Record) -> dict[str, Any]:
    syntax = _evidence(rec, "syntax_check")
    execution = _evidence(rec, "sandbox_execution")
    syntax_label = {"PASS": "syntax_checked", "WARN": "syntax_checked",
                    "FAIL": "failed"}.get(syntax, "not_checked")
    execution_label = {"PASS": "executed_without_errors",
                       "FAIL": "failed"}.get(execution, "execution_not_run")
    if "failed" in (syntax_label, execution_label):
        status = "INVALID"
    elif execution_label == "executed_without_errors":
        status = "VERIFIED"
    elif syntax_label == "syntax_checked":
        status = "LIKELY"       # parses; behaviour was not tested
    else:
        status = "NOT_CHECKED"
    return {"status": status, "syntax": syntax_label,
            "execution": execution_label}


def trust_labels(rec: Record) -> dict[str, Any]:
    """The per-dimension statuses of one record (pure function)."""
    labels = {
        "source": _source(rec),
        "license": _license(rec),
        "topic_relevance": _topic(rec),
        "completeness": _completeness(rec),
        "language": _language(rec),
        "factual": _factual(rec),
        "duplicate": {"unique_in_export": True,
                      "methods": ["exact hash", "MinHash + exact Jaccard",
                                  "task key"]},
    }
    if rec.record_type in _CODE_TYPES:
        labels["code"] = _code(rec)
    return labels
