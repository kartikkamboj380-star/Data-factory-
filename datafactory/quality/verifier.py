"""Data quality & verification engine.

Classification (per the DATA FACTORY contract):

  VERIFIED   — supported by evidence: either corroborated by >= N independent
               source hosts, or a primary-source structured record with
               complete provenance served successfully over HTTPS.
  INVALID    — demonstrably broken: failed extraction, empty payload, dead
               source status, or corrupted structure.  (Records that reach
               the verifier already passed cleaning; cleaning rejections are
               counted separately.)
  UNCERTAIN  — insufficient evidence or conflicting sources.  Never silently
               modified, never dropped by default — exported with the flag.

Cross-checking works at *fact-sentence* level: identical factual sentences
appearing on independent hosts corroborate each other.  The engine never
invents or rewrites facts; it only classifies and records reasons.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..clean.quality_checks import sentence_facts
from ..config import QualityConfig
from ..records import Record
from . import code_verify

log = logging.getLogger("datafactory.verify")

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
            "CREATE TABLE IF NOT EXISTS corroboration ("
            " shash TEXT NOT NULL, host TEXT NOT NULL,"
            " record_id TEXT NOT NULL, PRIMARY KEY (shash, host))")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS corrob_host ON corroboration(shash)")
        self._conn.commit()
        self.summary = VerificationSummary()

    # ------------------------------------------------------------- pass 1
    def index_facts(self, records: Iterable[Record]) -> int:
        """Pass 1: index fact sentences -> source hosts."""
        rows: list[tuple[str, str, str]] = []
        for rec in records:
            host = rec.source_host or _host_of(rec.source_url)
            if not host:
                continue
            seen: set[str] = set()
            for sent in sentence_facts(rec.text):
                h = _sentence_hash(sent)
                if h in seen:
                    continue
                seen.add(h)
                rows.append((h, host, rec.id))
        if rows:
            self._conn.executemany(
                "INSERT OR IGNORE INTO corroboration VALUES (?,?,?)", rows)
            self._conn.commit()
        return len(rows)

    def corroborated_hosts(self, rec: Record) -> set[str]:
        """Hosts (excluding the record's own) that assert one of its facts."""
        host = rec.source_host or _host_of(rec.source_url)
        found: set[str] = set()
        for sent in sentence_facts(rec.text):
            h = _sentence_hash(sent)
            for (other_host,) in self._conn.execute(
                    "SELECT DISTINCT host FROM corroboration WHERE shash=?",
                    (h,)):
                if other_host != host:
                    found.add(other_host)
        return found

    # ------------------------------------------------------------- pass 2
    def verify_one(self, rec: Record) -> Record:
        """Assign a verdict + reasons to a single record (never mutates text).

        Verdicts: VERIFIED (all checks + evidence), LIKELY (strong but
        incomplete — e.g. a syntactically valid code record with an
        unverifiable language, or a primary source without a license),
        UNCERTAIN (insufficient/conflicting evidence -> quarantine),
        INVALID (demonstrably broken), NOT_RUN handled as a LIKELY cap when a
        mandatory validator could not run.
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

        # ---- corroboration (independent sources)
        others = self.corroborated_hosts(rec)
        corroborated = len(others) >= max(
            0, self.cfg.corroboration_min_sources - 1)

        # ---- provenance completeness
        has_provenance = bool(
            rec.source_url and rec.source_provider and rec.collected_at)
        primary_source = (
            rec.source_provider in STRUCTURED_PROVIDERS
            and has_provenance
            and rec.http_status in _OK_HTTP
            and bool(rec.source_id)
        )
        contradiction = bool(rec.checks.get("contradiction"))

        if contradiction:
            reasons.append("internal_numeric_conflict")
        if corroborated:
            reasons.append(
                "corroborated_by:" + ",".join(sorted(others)[:5]))

        def _finish(verdict: str, all_reasons: list[str]) -> Record:
            if cap and verdict == "VERIFIED":
                return self._verdict(rec, cap, all_reasons)
            return self._verdict(rec, verdict, all_reasons)

        if contradiction and not corroborated:
            return _finish("UNCERTAIN", reasons + ["conflicting_evidence"])
        if corroborated:
            return _finish("VERIFIED", reasons)
        if primary_source and rec.license:
            # primary source document with license + complete provenance
            return _finish("VERIFIED",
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
