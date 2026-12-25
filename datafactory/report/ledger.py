"""The canonical record ledger: one authoritative per-record state.

WHY THIS EXISTS
---------------
v0.6 separated the clean dataset rows (``data-*.jsonl``: content only) from
the provenance sidecar (``source-*.jsonl``: provider, URL, license, verdict,
quality evidence).  That separation is correct and required — but it means
the *dataset rows no longer carry* verdict/license/provider.  Anything that
reads only ``data-*.jsonl`` therefore sees the ``Record`` defaults:
``PENDING`` / ``unknown`` / ``unknown``.

That is exactly the discrepancy the user hit in their Kaggle run: the report
and the source sidecar said ``LIKELY`` + a license + a provider, while
``datafactory inspect`` said ``PENDING`` / ``unknown provider`` /
``unknown license``.  Nothing was wrong with the data — ``inspect`` was
deriving state from a view that deliberately omits it.

THE CONTRACT
------------
``build_ledger()`` joins every export artifact by ``id`` into one
``LedgerEntry`` per record and is the ONLY place export state is derived.
``inspect``, ``metrics``, ``manifest`` and the report all read the ledger, so
they cannot disagree.  The ledger never writes provenance back into dataset
rows; it is an analysis-side join.

Fields are taken from the sidecar when present and marked ``"absent"``
(``MISSING``) rather than silently defaulted, so "no provenance row" is
distinguishable from "provenance row that says unknown".
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

#: the sidecar has no row for this id (as opposed to a row that says unknown)
MISSING = "absent"

DATA_GLOB = "data-*.jsonl"
SOURCE_GLOB = "source-*.jsonl"
QUARANTINE_NAME = "quarantine.jsonl"


@dataclass
class LedgerEntry:
    """The authoritative joined state of one exported record id."""

    id: str
    # --- clean dataset row -------------------------------------------------
    record_type: str = ""
    topic: str = ""
    subtopic: str = ""
    language: str = ""
    difficulty: str = ""
    content_type: str = ""
    origin: str = ""
    text_bytes: int = 0
    # --- provenance sidecar ------------------------------------------------
    in_dataset: bool = False
    in_source: bool = False
    verdict: str = MISSING
    quality_status: str = MISSING
    license: str = MISSING
    license_status: str = MISSING
    providers: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    retrieved_at: list[str] = field(default_factory=list)
    http_status: list[int] = field(default_factory=list)
    roles: dict[str, int] = field(default_factory=dict)
    checks_passed: list[str] = field(default_factory=list)
    checks_failed: list[str] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    quality_scores: dict[str, Any] = field(default_factory=dict)
    trust: dict[str, Any] = field(default_factory=dict)
    duplicate_of: str = ""
    # --- quarantine --------------------------------------------------------
    quarantined: bool = False
    quarantine_reasons: list[str] = field(default_factory=list)

    @property
    def provider(self) -> str:
        """Primary provider label (the sidecar's first ``role=primary``)."""
        return self.providers[0] if self.providers else MISSING

    @property
    def url(self) -> str:
        return self.urls[0] if self.urls else MISSING

    @property
    def corroborated(self) -> bool:
        """True when an independent source backs this record (>=2 sources)."""
        return len({u for u in self.urls if u}) >= 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "record_type": self.record_type,
            "topic": self.topic,
            "subtopic": self.subtopic,
            "language": self.language,
            "difficulty": self.difficulty,
            "content_type": self.content_type,
            "origin": self.origin,
            "text_bytes": self.text_bytes,
            "in_dataset": self.in_dataset,
            "in_source": self.in_source,
            "verdict": self.verdict,
            "quality_status": self.quality_status,
            "license": self.license,
            "license_status": self.license_status,
            "providers": self.providers,
            "urls": self.urls[:4],
            "corroborated": self.corroborated,
            "checks_passed": self.checks_passed,
            "checks_failed": self.checks_failed,
            "reason_codes": self.reason_codes,
            "duplicate_of": self.duplicate_of,
            "quarantined": self.quarantined,
            "quarantine_reasons": self.quarantine_reasons,
        }


def _read_rows(directory: Path, pattern: str) -> Iterable[tuple[str, dict]]:
    """Yield (raw_line_json_dict, id) for every well-formed row of a glob."""
    for path in sorted(directory.glob(pattern)):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    yield path.name, {"__malformed__": True}
                    continue
                if isinstance(row, dict):
                    yield path.name, row


def _collect_sources(row: dict[str, Any], entry: LedgerEntry) -> None:
    """Absorb the nested ``sources[]`` list (the shape the user's run had)."""
    for src in row.get("sources") or []:
        if not isinstance(src, dict):
            continue
        role = str(src.get("role") or "primary")
        entry.roles[role] = entry.roles.get(role, 0) + 1
        provider = str(src.get("provider") or "")
        url = str(src.get("url") or "")
        source_id = str(src.get("repository_or_dataset") or "")
        retrieved = str(src.get("retrieved_at") or "")
        # primary sources first, then corroboration, preserving order
        if provider and ((role == "primary") == (not entry.providers
                                                 or bool(entry.providers))):
            if provider not in entry.providers:
                entry.providers.append(provider)
        elif provider and provider not in entry.providers:
            entry.providers.append(provider)
        if url and url not in entry.urls:
            entry.urls.append(url)
        if source_id and source_id not in entry.source_ids:
            entry.source_ids.append(source_id)
        if retrieved:
            entry.retrieved_at.append(retrieved)
        status = src.get("http_status")
        if isinstance(status, int) and status:
            entry.http_status.append(status)
        # a record-level license of "" with a per-source license still counts
        if not entry.license and str(src.get("license") or ""):
            entry.license = str(src["license"])


def build_ledger(export_dir: str | Path) -> dict[str, LedgerEntry]:
    """Join dataset shards, provenance sidecar and quarantine into one ledger.

    Keys are record ids.  Ids seen only in ``source-*.jsonl`` (orphans) or
    only in ``quarantine.jsonl`` still get an entry, so the reconciliation
    step can report them instead of hiding them.
    """
    export_dir = Path(export_dir)
    entries: dict[str, LedgerEntry] = {}

    for _name, row in _read_rows(export_dir, DATA_GLOB):
        if row.get("__malformed__"):
            continue
        rid = str(row.get("id") or "")
        if not rid:
            continue
        entry = entries.setdefault(rid, LedgerEntry(id=rid))
        entry.in_dataset = True
        entry.record_type = str(row.get("record_type") or "")
        entry.topic = str(row.get("topic") or "")
        entry.subtopic = str(row.get("subtopic") or "")
        entry.language = str(row.get("language") or "")
        entry.difficulty = str(row.get("difficulty") or "unlabeled")
        entry.content_type = str(row.get("content_type") or "")
        entry.origin = str(row.get("origin") or "")
        body = row.get("text")
        if isinstance(body, str):
            entry.text_bytes = len(body.encode("utf-8"))

    for _name, row in _read_rows(export_dir, SOURCE_GLOB):
        if row.get("__malformed__"):
            continue
        rid = str(row.get("id") or "")
        if not rid:
            continue
        entry = entries.setdefault(rid, LedgerEntry(id=rid))
        entry.in_source = True
        entry.verdict = str(row.get("verdict") or MISSING)
        lic = row.get("license")
        entry.license = str(lic) if lic else (entry.license
                                              if entry.license != MISSING
                                              else "")
        entry.license_status = str(row.get("license_status") or MISSING)
        quality = row.get("quality") or {}
        if isinstance(quality, dict):
            entry.quality_status = str(quality.get("status") or MISSING)
            entry.checks_passed = [str(c) for c in
                                   (quality.get("checks_passed") or [])]
            entry.checks_failed = [str(c) for c in
                                   (quality.get("checks_failed") or [])]
            entry.reason_codes = [str(c) for c in
                                  (quality.get("reason_codes") or [])]
            scores = quality.get("quality_scores")
            if isinstance(scores, dict):
                entry.quality_scores = scores
        trust = row.get("trust")
        if isinstance(trust, dict):
            entry.trust = trust
        entry.duplicate_of = str(row.get("duplicate_of") or "")
        _collect_sources(row, entry)

    if (export_dir / QUARANTINE_NAME).is_file():
        for _name, row in _read_rows(export_dir, QUARANTINE_NAME):
            if row.get("__malformed__"):
                continue
            rid = str(row.get("id") or "")
            if not rid:
                continue
            entry = entries.setdefault(rid, LedgerEntry(id=rid))
            entry.quarantined = True
            reasons = row.get("reason_codes") or row.get("reasons") or []
            if isinstance(reasons, str):
                reasons = [reasons]
            for reason in reasons:
                reason = str(reason)
                if reason not in entry.quarantine_reasons:
                    entry.quarantine_reasons.append(reason)
    return entries


def exported_entries(ledger: dict[str, LedgerEntry]) -> list[LedgerEntry]:
    """Only records actually present in the clean dataset shards."""
    return [e for e in ledger.values() if e.in_dataset]


def summarize(ledger: dict[str, LedgerEntry]) -> dict[str, Any]:
    """Distributions derived from the joined ledger (never from one view)."""
    rows = exported_entries(ledger)
    verdicts = Counter(e.verdict for e in rows)
    licenses = Counter((e.license or "unknown") or "unknown" for e in rows)
    license_status = Counter(e.license_status for e in rows)
    providers: Counter = Counter()
    for e in rows:
        for provider in (e.providers or [MISSING]):
            providers[provider] += 1
    difficulties = Counter(e.difficulty or "unlabeled" for e in rows)
    record_types = Counter(e.record_type or "document" for e in rows)
    reasons: Counter = Counter()
    for e in ledger.values():
        if e.quarantined:
            for reason in (e.quarantine_reasons or ["unspecified"]):
                reasons[reason] += 1
    by_id = {e.id: e for e in rows}
    return {
        "records": len(rows),
        "verdicts": dict(verdicts.most_common()),
        "licenses": dict(licenses.most_common(20)),
        "license_status": dict(license_status.most_common()),
        "providers": dict(providers.most_common()),
        "difficulties": dict(difficulties.most_common()),
        "record_types": dict(record_types.most_common()),
        "quarantine_reasons": dict(reasons.most_common(25)),
        "corroborated_records": sum(1 for e in rows if e.corroborated),
        "with_declared_license": sum(
            1 for e in rows if e.license_status == "declared"),
        "missing_provenance_rows": [e.id for e in rows if not e.in_source][:20],
        "orphan_source_rows": [e.id for e in ledger.values()
                               if e.in_source and not e.in_dataset][:20],
        "text_bytes": sum(e.text_bytes for e in rows),
        "_by_id": by_id,
    }


def reconcile(ledger: dict[str, LedgerEntry],
              expected: dict[str, int] | None = None) -> dict[str, Any]:
    """Check the export invariants; ``expected`` comes from manifest/report."""
    stats = {k: v for k, v in summarize(ledger).items() if k != "_by_id"}
    dataset_ids = [e.id for e in ledger.values() if e.in_dataset]
    source_ids = [e.id for e in ledger.values() if e.in_source]
    dup_dataset = [i for i, c in Counter(dataset_ids).items() if c > 1]
    dup_source = [i for i, c in Counter(source_ids).items() if c > 1]
    missing_prov = [e.id for e in ledger.values()
                    if e.in_dataset and not e.in_source]
    orphans = [e.id for e in ledger.values()
               if e.in_source and not e.in_dataset]
    # a ledger row with no verdict at all means the join failed, not that the
    # record is genuinely unjudged: that is an inconsistency we must surface
    unjoined = [e.id for e in ledger.values()
                if e.in_dataset and e.verdict == MISSING]
    checks: dict[str, bool] = {
        "one_provenance_per_data_id": not dup_dataset and not missing_prov,
        "no_orphan_source_entries": not orphans,
        "no_duplicate_data_ids": not dup_dataset,
        "no_duplicate_source_ids": not dup_source,
        "ledger_verdicts_resolved": not unjoined,
    }
    if expected:
        for key, value in expected.items():
            if key in stats and isinstance(stats[key], int):
                checks[f"matches_{key}"] = stats[key] == value
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "counts": {
            "dataset_rows": len(dataset_ids),
            "source_rows": len(source_ids),
            "quarantined": sum(1 for e in ledger.values() if e.quarantined),
        },
        "problems": {
            "missing_provenance": missing_prov[:20],
            "missing_provenance_count": len(missing_prov),
            "orphan_sources": orphans[:20],
            "orphan_source_count": len(orphans),
            "unjoined_verdicts": unjoined[:20],
            "duplicate_dataset_ids": dup_dataset[:20],
            "duplicate_source_ids": dup_source[:20],
        },
        "distributions": stats,
    }
