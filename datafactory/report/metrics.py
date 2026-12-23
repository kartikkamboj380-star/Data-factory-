"""Authoritative metrics registry — one source of truth for all counters.

The previous implementation scattered counters across the orchestrator, the
cleaner, the verifier and the manifest, and totals disagreed.  This module is
the *only* place counters live:

* per-stage ledgers with explicit ``in`` / ``accepted`` / ``rejected`` /
  ``quarantined`` / ``skipped`` buckets (bytes and records)
* global counters (cache hits, dedup counts, provider results...)
* arithmetic invariant checks — e.g. ``in == accepted + rejected +
  quarantined + skipped`` per stage — surfaced in every report
* final reconciliation: exported record counts are recounted from the actual
  output files and compared against the ledger before the manifest is written

All writes of the JSON snapshot are atomic (tmp + rename + checksum).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..util import file_sha256, now_iso

STAGE_BUCKETS = ("in", "accepted", "rejected", "quarantined", "skipped")


@dataclass
class StageLedger:
    name: str
    in_records: int = 0
    accepted: int = 0
    rejected: int = 0
    quarantined: int = 0
    skipped: int = 0
    in_bytes: int = 0
    out_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "in_records": self.in_records,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "quarantined": self.quarantined,
            "skipped": self.skipped,
            "in_bytes": self.in_bytes,
            "out_bytes": self.out_bytes,
        }
        if self.notes:
            d["notes"] = self.notes
        return d


class Metrics:
    """Cumulative counters with per-stage ledgers and invariant checks."""

    def __init__(self) -> None:
        self.created_at = now_iso()
        self.stages: dict[str, StageLedger] = {}
        self.counters: dict[str, int] = {}
        self.provider_stats: dict[str, dict[str, Any]] = {}
        self.verdict_distribution: dict[str, int] = {}
        self.reconcile: dict[str, Any] = {}
        self.invariant_violations: list[str] = []

    # ------------------------------------------------------------ stages
    def stage(self, name: str) -> StageLedger:
        if name not in self.stages:
            self.stages[name] = StageLedger(name=name)
        return self.stages[name]

    def note_once(self, name: str, note: str) -> None:
        notes = self.stage(name).notes
        if note not in notes:
            notes.append(note)

    def stage_in(self, name: str, records: int = 1, bytes_: int = 0) -> None:
        s = self.stage(name)
        s.in_records += records
        s.in_bytes += bytes_

    def stage_accept(self, name: str, records: int = 1,
                     bytes_: int = 0) -> None:
        s = self.stage(name)
        s.accepted += records
        s.out_bytes += bytes_

    def stage_reject(self, name: str, records: int = 1) -> None:
        self.stage(name).rejected += records

    def stage_quarantine(self, name: str, records: int = 1) -> None:
        self.stage(name).quarantined += records

    def stage_skip(self, name: str, records: int = 1) -> None:
        self.stage(name).skipped += records

    # ---------------------------------------------------------- counters
    def bump(self, key: str, n: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + n

    def set_provider(self, name: str, status: str, **extra: Any) -> None:
        rec = {"status": status}
        rec.update(extra)
        self.provider_stats[name] = rec

    def set_verdict(self, verdict: str, n: int = 1) -> None:
        self.verdict_distribution[verdict] = \
            self.verdict_distribution.get(verdict, 0) + n

    # -------------------------------------------------------- invariants
    def check_invariants(self) -> list[str]:
        """Validate arithmetic invariants across all stage ledgers.

        in == accepted + rejected + quarantined + skipped for every stage
        (deltas caused by documented transformations must be recorded in
        ``notes`` and are then allowed).
        """
        violations: list[str] = []
        for name, s in self.stages.items():
            total = (s.accepted + s.rejected + s.quarantined + s.skipped)
            if s.in_records != total and "delta" not in s.notes:
                violations.append(
                    f"stage[{name}]: in({s.in_records}) != "
                    f"accepted+rejected+quarantined+skipped({total})")
        return violations

    def reconcile_export(self, export_dir: str | Path,
                         ledger_count: int) -> dict[str, Any]:
        """Recount records in the actual export files and compare.

        Only dataset ``data-*.jsonl`` files are line-counted (the canonical
        record format); parquet/csv/txt are byte-verified only and the
        ``source-*.jsonl`` provenance sidecar is reconciled separately by
        :func:`reconcile_provenance`.
        """
        export_dir = Path(export_dir)
        counted = 0
        files_scanned = 0
        malformed = 0
        for path in sorted(export_dir.glob("data-*.jsonl")):
            files_scanned += 1
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        json.loads(line)
                        counted += 1
                    except json.JSONDecodeError:
                        malformed += 1
        self.reconcile = {
            "recounted_records": counted,
            "ledger_records": ledger_count,
            "matches": counted == ledger_count and malformed == 0,
            "malformed_lines": malformed,
            "files_scanned": files_scanned,
        }
        return self.reconcile

    # ------------------------------------------------------------- output
    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "counters": dict(self.counters),
            "provider_stats": self.provider_stats,
            "verdict_distribution": self.verdict_distribution,
            "invariants_ok": not self.invariant_violations,
            "invariant_violations": self.invariant_violations,
            "reconciliation": self.reconcile,
        }

    def write_json(self, path: str | Path) -> dict[str, Any]:
        """Atomic snapshot write; returns the summary dict written."""
        data = self.to_dict()
        data["written_at"] = now_iso()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        try:
            data["sha256"] = file_sha256(str(path))
        except (OSError, KeyError):
            pass
        return data


def reconcile_provenance(export_dir: str | Path) -> dict[str, Any]:
    """Prove the dataset/source separation contract on real files.

    Reads the dataset shards and the ``source-*.jsonl`` sidecar and checks:
    every dataset id appears exactly once, every dataset record has a
    provenance row, no orphan provenance rows, and the counts agree.
    """
    export_dir = Path(export_dir)
    dataset_ids: list[str] = []
    duplicate_ids: list[str] = []
    seen: set[str] = set()
    malformed = 0
    leaks: list[str] = []
    for path in sorted(export_dir.glob("data-*.jsonl")):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                rid = row.get("id", "")
                if rid in seen:
                    duplicate_ids.append(rid)
                seen.add(rid)
                dataset_ids.append(rid)
                from ..schemas import has_provenance_leak
                leak = has_provenance_leak(row)
                if leak:
                    leaks.append(f"{rid}:{','.join(leak)}")
    source_ids: list[str] = []
    seen_sources: set[str] = set()
    duplicate_source_ids: list[str] = []
    source_malformed = 0
    for path in sorted(export_dir.glob("source-*.jsonl")):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    source_malformed += 1
                    continue
                rid = row.get("id", "")
                if rid in seen_sources:
                    duplicate_source_ids.append(rid)
                seen_sources.add(rid)
                source_ids.append(rid)
    dataset_set, source_set = set(dataset_ids), set(source_ids)
    return {
        "dataset_records": len(dataset_ids),
        "dataset_unique_ids": len(dataset_set),
        "duplicate_dataset_ids": duplicate_ids[:20],
        "source_records": len(source_ids),
        "missing_provenance": sorted(dataset_set - source_set)[:20],
        "missing_provenance_count": len(dataset_set - source_set),
        "orphan_sources": sorted(source_set - dataset_set)[:20],
        "orphan_source_count": len(source_set - dataset_set),
        "counts_match": len(dataset_ids) == len(source_ids),
        "id_sets_match": dataset_set == source_set,
        "malformed_dataset_lines": malformed,
        "malformed_source_lines": source_malformed,
        "provenance_leaks": leaks[:20],
        "provenance_leak_count": len(leaks),
        "separation_ok": (dataset_set == source_set and not duplicate_ids
                          and not malformed and not source_malformed
                          and not leaks),
    }
