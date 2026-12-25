"""Selects the records of the final export and writes them.

Each record is judged once (verdict flags and quality policy, final exact
duplicate, adapter support).  When the hard byte budget cannot hold every
accepted record, curated reference documents get up to ``CURATED_SHARE`` of
it first; records are taken round-robin across source projects (and across
curated documents), so no single repository or package dominates the output.  Records stream from disk
twice (size them, then write them); memory holds only one small tuple per
record.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..discovery.reference_sources import CURATED_PROVIDERS
from ..records import Record
from ..util import sha256_text
from .hf import SplitWriter
from .quarantine import ReasonReport
from .splits import group_key, split_for
from .writers import ShardWriter, SourceJsonlWriter, _public_fields

# share of the byte budget offered to curated reference records first
CURATED_SHARE = 0.6


@dataclass
class ExportOutcome:
    """What one export wrote and why everything else was left out."""

    considered: int = 0
    exported: int = 0
    quarantined: int = 0
    budget_skipped: int = 0
    source_written: int = 0
    reasons: ReasonReport = field(default_factory=ReasonReport)
    # bounded per-row audit of export-stage quarantines (id + reasons), so
    # quarantine.jsonl covers every considered-but-not-exported record
    quarantined_rows: list[dict[str, Any]] = field(default_factory=list)
    attributions: dict[str, tuple[str, int]] = field(default_factory=dict)
    providers: Counter = field(default_factory=Counter)
    licenses: Counter = field(default_factory=Counter)
    record_types: Counter = field(default_factory=Counter)
    languages: Counter = field(default_factory=Counter)
    difficulties: Counter = field(default_factory=Counter)
    topics: Counter = field(default_factory=Counter)
    subtopics: Counter = field(default_factory=Counter)
    verdicts: Counter = field(default_factory=Counter)
    splits: Counter = field(default_factory=Counter)

    QUARANTINED_ROW_CAP = 5000

    def quarantine(self, rec: Record, reasons: list[str]) -> None:
        self.quarantined += 1
        for reason in reasons:
            self.reasons.add(reason, rec)
        if len(self.quarantined_rows) < self.QUARANTINED_ROW_CAP:
            self.quarantined_rows.append({
                "id": rec.id,
                "record_type": rec.record_type,
                "topic": (rec.topic or "")[:120],
                "verdict": rec.verdict,
                "reason_codes": list(reasons),
                "origin": rec.origin,
            })

    def distributions(self, top: int = 30) -> dict[str, dict[str, int]]:
        tables = {
            "record_type": self.record_types, "provider": self.providers,
            "license": self.licenses, "language": self.languages,
            "difficulty": self.difficulties, "verdict": self.verdicts,
            "split": self.splits, "topic": self.topics,
            "subtopic": self.subtopics,
        }
        return {name: dict(counts.most_common(top))
                for name, counts in tables.items()}


def provider_report(results: dict[str, str],
                    exported: Counter) -> dict[str, dict[str, object]]:
    """Per provider, whether it contributed data, not just ran."""
    report: dict[str, dict[str, object]] = {}
    for name, result in results.items():
        kind, _, produced = result.partition(":")
        records = exported.get(name, 0)
        if records:
            status = "contributed"
        elif kind == "ok":
            status = "nothing_exported" if int(produced or 0) else "no_data"
        else:
            status = result
        report[name] = {"status": status, "result": result,
                        "exported_records": records}
    return report


def _content_key(rec: Record) -> str:
    return sha256_text(" ".join(
        (rec.text or json.dumps(rec.fields, sort_keys=True)).split()).lower())


class _Judge:
    """Admission for one pass; remembers content and ids already accepted."""

    def __init__(self, admit: Callable[[Record], list[str]], adapter: str):
        self.admit = admit
        self.adapter = adapter
        self.seen_keys: set[str] = set()
        self.seen_ids: set[str] = set()

    def __call__(self, rec: Record) -> tuple[dict | None, list[str]]:
        reasons = self.admit(rec)
        if reasons:
            return None, reasons
        key = _content_key(rec)
        if key in self.seen_keys or rec.id in self.seen_ids:
            return None, ["duplicate_final_pass"]
        view = _public_fields(rec, self.adapter)
        if view is None:
            return None, [f"adapter_incompatible:{rec.record_type}"]
        self.seen_keys.add(key)
        self.seen_ids.add(rec.id)
        return view, []


def _select(records: Iterable[Record], judge: _Judge, primary: ShardWriter,
            budget: int) -> set[int]:
    """Positions of the accepted records that fit the budget, fairly."""
    candidates: list[tuple[int, int, int, bool]] = []
    per_group: Counter = Counter()
    for position, rec in enumerate(records):
        view, _reasons = judge(rec)
        if view is None:
            continue
        curated = rec.source_provider in CURATED_PROVIDERS
        group = group_key(rec)       # curated: one group per document
        candidates.append((per_group[group], position,
                           primary.size_of(rec, view), curated))
        per_group[group] += 1
    candidates.sort()
    chosen: set[int] = set()
    overhead = primary.file_overhead()
    used = overhead

    def take(curated_only: bool | None, limit: int) -> None:
        nonlocal used
        for _rank, position, size, curated in candidates:
            if ((curated_only is None or curated == curated_only)
                    and position not in chosen and used + size <= limit):
                used += size
                chosen.add(position)

    take(True, overhead + int((budget - overhead) * CURATED_SHARE))
    take(False, budget)
    take(None, budget)              # whatever still fits
    return chosen


def export_dataset(records: Callable[[], Iterable[Record]],
                   writers: list[ShardWriter], *,
                   admit: Callable[[Record], list[str]],
                   budget: int | None = None, adapter: str = "",
                   split_ratios: list[float] | None = None,
                   split_seed: int = 0,
                   split_writer: SplitWriter | None = None,
                   source_writer: SourceJsonlWriter | None = None,
                   split_ids: dict[str, list[str]] | None = None,
                   group_map: dict[str, str] | None = None
                   ) -> ExportOutcome:
    """Write the accepted records of ``records()`` through ``writers``.

    ``budget`` is a hard cap in bytes of the primary (first) format; None
    exports everything accepted.  ``records`` is called once per pass.
    ``source_writer`` receives one provenance row per exported record —
    it is never counted against the byte budget.  ``split_ids`` (when given)
    collects the per-record train/validation/test assignment for splits.json.
    """
    primary = writers[0]
    chosen = None
    if budget is not None:
        chosen = _select(records(), _Judge(admit, adapter), primary, budget)
    outcome = ExportOutcome()
    judge = _Judge(admit, adapter)
    written_bytes = 0
    for position, rec in enumerate(records()):
        outcome.considered += 1
        view, reasons = judge(rec)
        if view is None:
            outcome.quarantine(rec, reasons)
            continue
        if budget is not None and (
                position not in chosen
                or written_bytes + primary.cost(rec, view) > budget):
            outcome.budget_skipped += 1
            outcome.quarantine(rec, ["export_budget_exceeded"])
            continue
        written_bytes += primary.write(rec, view)
        for writer in writers[1:]:
            writer.write(rec, view)
        if source_writer is not None:
            source_writer.write(rec)
            outcome.source_written += 1
        split = split_for(rec, split_ratios or [1.0], split_seed)
        if split_writer is not None:
            split_writer.write(split, view)
        if split_ids is not None:
            split_ids.setdefault(split, []).append(rec.id)
        if group_map is not None:
            # persisted so a report can prove no group straddles splits
            group_map[rec.id] = group_key(rec)
        outcome.exported += 1
        outcome.splits[split] += 1
        outcome.providers[rec.source_provider or "unknown"] += 1
        outcome.licenses[rec.license.strip() or "unknown"] += 1
        outcome.record_types[rec.record_type or "document"] += 1
        outcome.languages[rec.language or "unknown"] += 1
        outcome.difficulties[rec.difficulty or "unlabeled"] += 1
        outcome.topics[rec.topic[:80] or "general"] += 1
        outcome.subtopics[rec.subtopic[:80] or "unlabeled"] += 1
        outcome.verdicts[rec.verdict] += 1
        source = rec.source_url or rec.source_id
        license_, count = outcome.attributions.get(source, (rec.license, 0))
        outcome.attributions[source] = (license_, count + 1)
    return outcome
