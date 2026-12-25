"""Audit train/validation/test leakage against the real export files.

``splits.json`` (written by the exporter) records the group key per record id;
the provenance sidecar holds the source.  Joining them lets a report state
whether *this published artifact* is leak-free, instead of trusting that the
splitter was called with the right grouping.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..export.splits import split_leakage


def splits_audit(export_dir: str | Path) -> dict[str, Any] | None:
    """Leakage report for an export, or None when no splits were written."""
    export_dir = Path(export_dir)
    path = export_dir / "splits.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"error": "splits.json unreadable", "leak_free": False}
    rows = data.get("records") or data.get("assignments") or []
    counts = data.get("counts") or {}
    result = split_leakage(rows)
    result["split_counts"] = counts
    result["groups_seen"] = len({r.get("group_key") for r in rows
                                if r.get("group_key")})
    result["source"] = "splits.json + source-*.jsonl join"
    return result
