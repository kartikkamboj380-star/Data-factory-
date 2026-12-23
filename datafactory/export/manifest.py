"""Dataset manifest: identity, sizes, quality, licenses, checksums."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..licensing import license_family
from ..records import Record
from ..util import file_sha256, human_size, now_iso

log = logging.getLogger("datafactory.manifest")


def _license_counts(records: Iterable[Record]) -> dict[str, int]:
    counts: Counter = Counter()
    for r in records:
        lic = (r.license or "").strip() or "unknown"
        counts[lic] += 1
    return dict(counts.most_common(50))


def target_reached(exported_bytes: int, target_bytes: int,
                   tolerance: float = 0.03) -> bool:
    """The one rule: bytes on disk >= target * (1 - tolerance)."""
    return exported_bytes >= target_bytes * (1.0 - tolerance)


def build_manifest(*, dataset_name: str, topic: str, dataset_type: str,
                   target_size: str, stage_stats: dict[str, Any],
                   record_counts: dict[str, int],
                   verification: dict[str, Any],
                   cleaning_stats: dict[str, int],
                   sources: dict[str, int],
                   export_files: dict[str, list[dict[str, Any]]],
                   licenses: dict[str, int],
                   created_at: str | None = None,
                   target_tolerance: float = 0.03,
                   splits: dict[str, int] | None = None,
                   source_files: list[dict[str, Any]] | None = None,
                   provenance: dict[str, Any] | None = None,
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
    exported_bytes = sum(
        f.get("bytes", 0)
        for files in export_files.values() for f in files)
    # primary format (first listed) is what "target reached" is measured on
    primary_fmt = next(iter(export_files), "jsonl")
    primary_bytes = sum(f.get("bytes", 0)
                        for f in export_files.get(primary_fmt, []))
    exported_records = max(
        (sum(f.get("records", 0) for f in files)
         for files in export_files.values()), default=0)
    checksums: dict[str, str] = {}
    for fmt, files in export_files.items():
        for f in files:
            p = Path(f["path"])
            if p.exists():
                checksums[str(p)] = file_sha256(str(p))
    source_checksums: dict[str, str] = {}
    source_records = 0
    source_bytes = 0
    for f in source_files or []:
        p = Path(f["path"])
        source_records += f.get("records", 0)
        source_bytes += f.get("bytes", 0)
        if p.exists():
            source_checksums[str(p)] = file_sha256(str(p))

    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "topic": topic,
        "dataset_type": dataset_type,
        "created_at": created_at or now_iso(),
        "generator": "DATA FACTORY (datafactory)",
        "target_size": target_size,
        "target_bytes": stage_stats.get("target_bytes", 0),
        "actual_sizes": {
            "raw_bytes": stage_stats.get("raw", {}).get("bytes", 0),
            "raw_human": human_size(stage_stats.get("raw", {}).get("bytes", 0)),
            "extracted_bytes": stage_stats.get("extracted", {}).get("bytes", 0),
            "cleaned_bytes": stage_stats.get("cleaned", {}).get("bytes", 0),
            "verified_bytes": stage_stats.get("verified", {}).get("bytes", 0),
            "exported_bytes": exported_bytes,
            "exported_human": human_size(exported_bytes),
            "primary_format": primary_fmt,
            "primary_bytes": primary_bytes,
            "primary_human": human_size(primary_bytes),
        },
        "records": {
            "raw": stage_stats.get("raw", {}).get("records", 0),
            "extracted": stage_stats.get("extracted", {}).get("records", 0),
            "cleaned": stage_stats.get("cleaned", {}).get("records", 0),
            "verified_stage": stage_stats.get("verified", {}).get("records", 0),
            "exported": exported_records,
            # ledger counts (authoritative Metrics); reconciliation proves
            # these agree with a recount of the actual files
            "exported_ledger": record_counts.get("exported", exported_records),
            "quarantined": record_counts.get("quarantined", 0),
            "by_record_type": record_counts.get("by_type", {}),
            # within tolerance of the byte target, or the export consumed
            # its entire hard budget (the honest "we delivered all we could")
            "target_reached": (target_reached(
                primary_bytes, stage_stats.get("target_bytes", 0),
                target_tolerance)
                or bool((extra or {}).get("budget_exhausted", False))),
        },
        "quality": {
            "verification": verification,
            "cleaning": cleaning_stats,
            "rejected_records": cleaning_stats.get("rejected", 0),
            "uncertain_records": verification.get("uncertain", 0),
            "likely_records": verification.get("likely", 0),
            "not_run_records": verification.get("not_run", 0),
            "verified_records": verification.get("verified", 0),
            "invalid_records": verification.get("invalid", 0),
        },
        "sources": {
            "distinct_hosts": len(sources),
            "by_provider": dict(sorted(sources.items(),
                                       key=lambda kv: -kv[1])),
        },
        "licenses": licenses,
        "license_families": {
            lic: license_family(lic) for lic in list(licenses)[:50]},
        "files": export_files,
        "file_checksums_sha256": checksums,
        "splits": (splits if splits is not None
                   else {"train": exported_records}),
        # v0.6: the provenance sidecar and its reconciliation.  The clean
        # dataset file and source.jsonl are separate by contract; this block
        # proves every exported record is traceable exactly once.
        "source_files": source_files or [],
        "source_checksums_sha256": source_checksums,
        "provenance": {
            "dataset_records": exported_records,
            "source_records": source_records,
            "source_bytes": source_bytes,
            "counts_match": bool(
                provenance.get("counts_match", False)) if provenance
            else source_records == exported_records,
            **(provenance or {}),
            "layout": "dataset shards (data-*) + source.jsonl sidecar; "
                      "provenance fields never appear in dataset rows",
        },
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_manifest(manifest: dict[str, Any], out_dir: Path) -> Path:
    """Atomically write manifest.json (crash-safe: tmp + rename)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    from ..util import atomic_write_json
    atomic_write_json(path, manifest)
    log.info("manifest written: %s", path)
    return path


def record_source_counts(records: Iterable[Record]) -> dict[str, int]:
    counts: Counter = Counter()
    for r in records:
        counts[r.source_provider or "unknown"] += 1
    return dict(counts)
