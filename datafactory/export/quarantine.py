"""Quarantine / rejection report: counts per reason with a few examples."""

from __future__ import annotations

from typing import Any

from ..quality.code_verify import scan_and_redact_secrets
from ..records import Record

_EXCERPT_CHARS = 200


class ReasonReport:
    """Stable per-reason counts plus the first ``samples`` records seen."""

    def __init__(self, samples: int = 3):
        self.samples = samples
        self.reasons: dict[str, dict[str, Any]] = {}

    def add(self, reason: str, rec: Record) -> None:
        entry = self.reasons.setdefault(reason, {"count": 0, "samples": []})
        entry["count"] += 1
        if len(entry["samples"]) < self.samples:
            # rejected text was never cleaned, so redact before quoting it
            excerpt, _ = scan_and_redact_secrets(
                rec.text[:_EXCERPT_CHARS * 2])
            entry["samples"].append({
                "id": rec.id, "record_type": rec.record_type,
                "source_url": rec.source_url,
                "excerpt": excerpt[:_EXCERPT_CHARS]})

    def to_dict(self) -> dict[str, Any]:
        return dict(sorted(self.reasons.items(),
                           key=lambda kv: (-kv[1]["count"], kv[0])))
