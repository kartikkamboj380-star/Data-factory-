"""Export inspection: honest numbers from the actual files on disk.

``inspect_export`` recounts the exported files (never trusting counters),
validates every record against its schema, and summarizes quality, topics,
licenses and storage.  Powers ``datafactory inspect`` and is used in tests to
prove report/files agreement.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..records import Record, record_from_json
from ..schemas import validate_record
from ..util import human_size
from .ledger import build_ledger, reconcile, summarize

JSON_SUFFIXES = {".jsonl"}


def _record_from_line(line: str) -> tuple[Record, bool]:
    """(record, is_adapter_row); adapter rows keep their metadata in meta."""
    row = json.loads(line)
    if isinstance(row, dict) and "record_type" not in row and "meta" in row:
        return Record.from_dict({**row["meta"], "text": "adapter row"}), True
    return record_from_json(line), False


def _iter_records(export_dir: Path) -> tuple[list[Record], int, int]:
    records: list[Record] = []
    malformed = 0
    adapter_rows = 0
    # top level, dataset shards only: hf/data/ repeats the same records
    # split by source; source-*.jsonl / quarantine.jsonl are separate files
    # with their own contracts (reconcile_provenance summarizes them)
    for path in sorted(export_dir.glob("data-*.jsonl")):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record, is_adapter = _record_from_line(line)
                except (json.JSONDecodeError, TypeError, AttributeError):
                    malformed += 1
                    continue
                records.append(record)
                adapter_rows += is_adapter
    return records, malformed, adapter_rows


def inspect_export(path: str | Path) -> dict[str, Any]:
    """Summarize an export directory (or workdir/export root)."""
    path = Path(path)
    if not path.exists():
        return {"error": f"path does not exist: {path}"}
    # pick the newest dataset dir if given the export root
    if (path / "manifest.json").is_file():
        dataset_dirs = [path]
    else:
        dataset_dirs = sorted(
            (d for d in path.iterdir() if d.is_dir()
             and (d / "manifest.json").is_file()),
            key=lambda d: d.stat().st_mtime, reverse=True)
        if not dataset_dirs:
            return {"error": f"no export/manifest found under {path}"}
    d = dataset_dirs[0]

    # v0.6: dataset shards only (source-*/quarantine are separate contracts)
    records, malformed, adapter_rows = _iter_records(d)
    types = Counter(r.record_type or "document" for r in records)
    topics = Counter((r.topic or "general")[:40] for r in records)
    # THE CANONICAL LEDGER (v0.8).  Dataset rows deliberately carry no
    # verdict/license/provider — those live in source-*.jsonl.  Counting them
    # off the clean rows is what made inspect report "PENDING / unknown
    # provider / unknown license" while the sidecar and the report were
    # correct.  Join by id instead; see datafactory/report/ledger.py.
    ledger = build_ledger(d)
    stats = summarize(ledger)
    verdicts = Counter(stats["verdicts"])
    licenses = Counter(stats["licenses"])
    providers = Counter(stats["providers"])
    difficulties = Counter(stats["difficulties"])
    issues = Counter()
    # adapter rows are model-facing views; the schema applies to canonical ones
    for r in (records if not adapter_rows else []):
        for issue in validate_record(r):
            issues[issue] += 1

    # storage by stage (when inspecting a workdir)
    storage: dict[str, Any] = {}
    workdir = d.parent.parent if d.parent.name == "export" else None
    if workdir and (workdir / "stages").exists():
        for stage_dir_p in sorted((workdir / "stages").glob("*")):
            if stage_dir_p.is_dir():
                size = sum(p.stat().st_size for p in stage_dir_p.rglob("*")
                           if p.is_file())
                storage[stage_dir_p.name] = {
                    "bytes": size, "human": human_size(size)}
    export_size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())

    result: dict[str, Any] = {
        "export_dir": str(d),
        "records": len(records),
        "malformed_lines": malformed,
        "adapter_rows": adapter_rows,
        "verdicts": dict(verdicts.most_common()),
        "record_types": dict(types.most_common()),
        "difficulties": dict(difficulties.most_common()),
        "topics_top10": dict(topics.most_common(10)),
        "licenses": dict(licenses.most_common(15)),
        "providers": dict(providers.most_common()),
        "schema_issues": dict(issues.most_common(15)),
        "schema_valid": not issues,
        "export_bytes": export_size,
        "export_human": human_size(export_size),
        "stage_storage": storage,
        "workdir_bytes": (human_size(_dir_size(workdir))
                          if workdir and workdir.exists() else None),
    }
    # v0.6: when the provenance sidecar exists, reconcile it against the
    # dataset shards and include the result (counts, orphans, leaks)
    if any(d.glob("source-*.jsonl")):
        from .metrics import reconcile_provenance
        result["provenance"] = reconcile_provenance(d)
        result["provenance_ok"] = result["provenance"]["separation_ok"]
    # v0.8: state comes from the joined ledger; prove it here so a reader can
    # see WHERE the numbers came from, and that no record was left unjoined.
    result["verdict_source"] = ("ledger(data+source join)"
                                if any(d.glob("source-*.jsonl"))
                                else "dataset rows (no provenance sidecar)")
    result["ledger"] = {
        "joined_records": stats["records"],
        "corroborated_records": stats["corroborated_records"],
        "with_declared_license": stats["with_declared_license"],
        "quarantined": sum(1 for e in ledger.values() if e.quarantined),
        "quarantine_reasons": stats["quarantine_reasons"],
        "license_status": stats["license_status"],
    }
    rec = reconcile(ledger)
    result["ledger_ok"] = rec["ok"]
    result["ledger_checks"] = rec["checks"]
    if not rec["ok"]:
        result["ledger_problems"] = rec["problems"]
    return result


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total
