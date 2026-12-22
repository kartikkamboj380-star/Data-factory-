"""Data quality & verification engine.

Classification (per the DATA FACTORY v0.4 contract — honest semantics):

  VERIFIED   — independent, reproducible evidence supports the record:
               corroborated by >= N *genuinely independent* hosts (different
               registrable domains — mirrors of the same upstream site do
               NOT count), or the record's code actually ran in the sandbox
               with tests passing.  Complete provenance, HTTPS, package
               metadata or a passing syntax check are NOT verification.
  LIKELY     — credible source + complete provenance (or plausible evidence)
               but no independent correctness verification completed.
  UNCERTAIN  — insufficient or conflicting evidence.  Never silently
               modified, never dropped by default — exported with the flag.
  INVALID    — demonstrably broken: failed extraction, empty payload, dead
               source status, corrupted structure, or safety-flagged
               content in strict mode.

Every verdict carries machine-readable reason codes; evidence, provenance,
license, syntax and corroboration are separate fields and separate reason
codes.  If evidence is unavailable the verdict is downgraded — never
invented.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..clean.quality_checks import sentence_facts
from ..config import QualityConfig
from ..export.splits import project_name
from ..records import Record
from . import code_verify
from .content_analysis import registrable_domain

log = logging.getLogger("datafactory.verify")

_COMMON_DOMAINS = 3
STRUCTURED_PROVIDERS = {"pypi", "npm", "github", "huggingface"}
_OK_HTTP = {0, 200, 201, 203, 206, 301, 302, 304}


def _sentence_hash(sentence: str) -> str:
    norm = re.sub(r"[^a-z0-9 ]+", "", sentence.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode()).hexdigest()[:32]


@dataclass
class VerificationSummary:
    total: int = 0
    verified: int = 0
    likely: int = 0
    invalid: int = 0
    uncertain: int = 0
    not_run: int = 0
    corroborated: int = 0
    reasons: Counter = field(default_factory=Counter)
    by_provider: dict[str, Counter] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "verified": self.verified,
            "likely": self.likely,
            "invalid": self.invalid,
            "uncertain": self.uncertain,
            "not_run": self.not_run,
            "corroborated": self.corroborated,
            "reasons": dict(self.reasons.most_common(30)),
            "by_provider": {k: dict(v) for k, v in self.by_provider.items()},
        }


class Verifier:
    """Two-pass, streaming verifier with a disk-backed corroboration index."""

    def __init__(self, cfg: QualityConfig, db_path: Path):
        self.cfg = cfg
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS facts ("
            " shash TEXT NOT NULL, url TEXT NOT NULL, host TEXT NOT NULL,"
            " project TEXT NOT NULL, PRIMARY KEY (shash, url))")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS facts_url ON facts(url)")
        self._conn.commit()
        self.summary = VerificationSummary()

    # ------------------------------------------------------------- pass 1
    def index_facts(self, records: Iterable[Record]) -> int:
        """Pass 1: index fact sentences -> the documents asserting them."""
        rows: list[tuple[str, str, str, str]] = []
        for rec in records:
            host = rec.source_host or _host_of(rec.source_url)
            if not host:
                continue
            project = project_name(rec.source_id) if rec.source_id else ""
            for h in {_sentence_hash(s) for s in sentence_facts(rec.text)}:
                rows.append((h, rec.source_url, host, project))
        if rows:
            self._conn.executemany(
                "INSERT OR IGNORE INTO facts VALUES (?,?,?,?)", rows)
            self._conn.commit()
        return len(rows)

    def corroborated_hosts(self, rec: Record) -> set[str]:
        """Hosts of *independent* documents asserting one of its facts.

        Not independent: the same registrable domain, the same project (a
        GitHub repository and its PyPI package), or a copy — a document that
        shares most fact sentences with the record's document.  Sentences
        found on more than ``_COMMON_DOMAINS`` sites are boilerplate.
        """
        host = rec.source_host or _host_of(rec.source_url)
        own_domain = registrable_domain(host)
        project = project_name(rec.source_id) if rec.source_id else ""
        candidates: dict[str, tuple[str, str]] = {}
        for h in {_sentence_hash(s) for s in sentence_facts(rec.text)}:
            rows = self._conn.execute(
                "SELECT url, host, project FROM facts WHERE shash=?",
                (h,)).fetchall()
            if len({registrable_domain(r[1]) for r in rows}) \
                    > _COMMON_DOMAINS:
                continue
            for url, other_host, other_project in rows:
                if url != rec.source_url:
                    candidates[url] = (other_host, other_project)
        found: set[str] = set()
        for url, (other_host, other_project) in candidates.items():
            if registrable_domain(other_host) in ("", own_domain):
                continue
            if project and other_project == project:
                continue
            if not self._is_copy(rec.source_url, url):
                found.add(other_host)
        return found

    def _is_copy(self, url: str, other_url: str) -> bool:
        def count(sql: str, *args: str) -> int:
            return self._conn.execute(sql, args).fetchone()[0]

        size = "SELECT COUNT(*) FROM facts WHERE url=?"
        smaller = min(count(size, url), count(size, other_url))
        shared = count("SELECT COUNT(*) FROM facts a JOIN facts b"
                       " ON a.shash = b.shash WHERE a.url=? AND b.url=?",
                       url, other_url)
        return shared > 0.5 * smaller

    # ------------------------------------------------------------- pass 2
    def verify_one(self, rec: Record) -> Record:
        """Assign a verdict + reasons to a single record (never mutates text).

        Verdicts: VERIFIED (independent corroboration across registrable
        domains, or code that actually passed in the sandbox), LIKELY
        (credible + complete provenance but no independent verification —
        including every primary-source record), UNCERTAIN (insufficient/
        conflicting evidence -> quarantine), INVALID (demonstrably broken),
        NOT_RUN handled as a LIKELY cap when a mandatory validator could not
        run.  Safety-flagged records are capped at LIKELY even when other
        evidence would verify them.
        """
        reasons: list[str] = []

        # ---- INVALID: demonstrable breakage
        if not rec.text or not rec.text.strip():
            return self._verdict(rec, "INVALID", ["empty_text"])
        if rec.http_status and rec.http_status not in _OK_HTTP:
            return self._verdict(rec, "INVALID",
                                 [f"source_http_{rec.http_status}"])
        if any(r.startswith("extraction_error") for r in rec.verdict_reasons):
            return self._verdict(rec, "INVALID", rec.verdict_reasons)
        if rec.checks.get("reject_reasons"):
            return self._verdict(rec, "INVALID", rec.checks["reject_reasons"])

        # ---- code verification (syntax is mandatory evidence for code)
        cap = ""          # highest allowed verdict ("": no cap)
        if self.cfg.code_verification and rec.record_type in (
                "code", "coding_qa", "code_completion"):
            evidence = code_verify.verify_code_record(
                rec, allow_execution=self.cfg.execute_code_tests)
            syntax = next((e for e in evidence
                           if e["validator"] == "syntax_check"), None)
            if syntax:
                if syntax["status"] == "FAIL":
                    return self._verdict(
                        rec, "INVALID",
                        ["code_syntax_error"] + [syntax["details"]])
                if syntax["status"] == "WARN":
                    cap = "LIKELY"
                    reasons.append("static_warnings:" +
                                   syntax["details"][:120])
                elif syntax["status"] == "NOT_RUN":
                    cap = "LIKELY"
                    reasons.append("validator_not_run:" +
                                   syntax["details"][:120])

        # ---- corroboration (genuinely independent registrable domains)
        others = self.corroborated_hosts(rec)
        own_domain = registrable_domain(
            rec.source_host or _host_of(rec.source_url))
        independent = {h for h in others
                       if registrable_domain(h)
                       and registrable_domain(h) != own_domain}
        corroborated = len(independent) >= max(
            0, self.cfg.corroboration_min_sources - 1)

        # ---- executed-in-sandbox evidence (only when policy allows it)
        executed_pass = any(
            e.get("validator") == "sandbox_execution"
            and e.get("status") == "PASS"
            for e in rec.verification_evidence)

        # ---- provenance completeness (NOT a verification result)
        has_provenance = bool(
            rec.source_url and rec.source_provider and rec.collected_at)
        primary_source = (
            rec.source_provider in STRUCTURED_PROVIDERS
            and has_provenance
            and rec.http_status in _OK_HTTP
            and bool(rec.source_id)
        )
        contradiction = bool(rec.checks.get("contradiction"))
        safety_flagged = bool(rec.checks.get("safety_flags"))
        stale_flagged = bool(rec.checks.get("stale_python2"))

        if contradiction:
            reasons.append("internal_numeric_conflict")
        if safety_flagged:
            reasons.append("safety_flagged")
        if stale_flagged:
            reasons.append("stale_content")
        if corroborated:
            reasons.append(
                "corroborated_by:" + ",".join(sorted(independent)[:5]))

        def _finish(verdict: str, all_reasons: list[str]) -> Record:
            if cap and verdict == "VERIFIED":
                verdict = cap
            if safety_flagged and verdict == "VERIFIED":
                # unsafe examples are never presented as verified-safe
                verdict = "LIKELY"
            if stale_flagged and verdict == "VERIFIED":
                # stale / Python-2-only material is not current training data
                verdict = "LIKELY"
            return self._verdict(rec, verdict, all_reasons)

        if contradiction and not corroborated:
            return _finish("UNCERTAIN", reasons + ["conflicting_evidence"])
        if corroborated:
            return _finish("VERIFIED", reasons)
        if executed_pass:
            return _finish("VERIFIED", reasons + ["executed_tests_pass"])
        if primary_source and rec.license:
            # complete provenance + known license = credible but NOT verified
            return _finish("LIKELY",
                           reasons + ["primary_source_complete_provenance"])
        if primary_source:
            return _finish("LIKELY", reasons + ["primary_source_no_license"])
        if has_provenance:
            return _finish("LIKELY", reasons + ["insufficient_evidence"])
        return _finish("UNCERTAIN", reasons + ["missing_provenance"])

    def verify(self, records: Iterable[Record]) -> Iterator[Record]:
        """Pass 2: stream records with verdicts attached."""
        for rec in records:
            yield self.verify_one(rec)

    def _verdict(self, rec: Record, verdict: str,
                 reasons: list[str]) -> Record:
        rec.verdict = verdict
        for r in reasons:
            if r not in rec.verdict_reasons:
                rec.verdict_reasons.append(r)
        self.summary.total += 1
        if verdict == "VERIFIED":
            self.summary.verified += 1
            if any(r.startswith("corroborated_by") for r in reasons):
                self.summary.corroborated += 1
        elif verdict == "LIKELY":
            self.summary.likely += 1
        elif verdict == "INVALID":
            self.summary.invalid += 1
        elif verdict == "NOT_RUN":
            self.summary.not_run += 1
        else:
            self.summary.uncertain += 1
        for r in reasons:
            self.summary.reasons[r.split(":")[0]] += 1
        prov = rec.source_provider or "unknown"
        bucket = self.summary.by_provider.setdefault(prov, Counter())
        bucket[verdict] += 1
        return rec

    def close(self) -> None:
        self._conn.close()


def _host_of(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1).lower() if m else ""
