"""Audit artifacts written next to an export (mission Part F).

Everything here derives from the canonical ledger plus the run's own recorded
hardware/provider observations.  Nothing is estimated, and nothing is invented:
if a stage did not run, its counters stay zero and the reason is written out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..curriculum import build_coverage
from ..util import sha256_text
from .ledger import build_ledger, exported_entries, reconcile
from .metrics import reconcile_provenance


def _score_histogram(entries) -> dict[str, int]:
    buckets = {"0-49": 0, "50-69": 0, "70-84": 0, "85-94": 0, "95-100": 0,
               "unscored": 0}
    for entry in entries:
        raw = entry.quality_scores.get("overall")
        try:
            score = float(raw)
        except (TypeError, ValueError):
            buckets["unscored"] += 1
            continue
        if score >= 95:
            buckets["95-100"] += 1
        elif score >= 85:
            buckets["85-94"] += 1
        elif score >= 70:
            buckets["70-84"] += 1
        elif score >= 50:
            buckets["50-69"] += 1
        else:
            buckets["0-49"] += 1
    return buckets


def quality_metrics(export_dir: str | Path) -> dict[str, Any]:
    """Verdict/license/difficulty distributions straight from the ledger."""
    export_dir = Path(export_dir)
    ledger = build_ledger(export_dir)
    stats = {k: v for k, v in
             __import__("datafactory.report.ledger", fromlist=["summarize"])
             .summarize(ledger).items() if k != "_by_id"}
    entries = exported_entries(ledger)
    return {
        "records": stats["records"],
        "verdicts": stats["verdicts"],
        "quality_score_histogram": _score_histogram(entries),
        "export_gate": {"documented_threshold": 85,
                        "records_at_or_above": sum(
                            1 for e in entries
                            if _num(e.quality_scores.get("overall")) >= 85)},
        "difficulty": stats["difficulties"],
        "record_types": stats["record_types"],
        "licenses": stats["licenses"],
        "license_status": stats["license_status"],
        "providers": stats["providers"],
        "cross_source_corroborated": stats["corroborated_records"],
        "verification_states": _verification_states(entries),
        "quarantine": {"count": sum(1 for e in ledger.values()
                                    if e.quarantined),
                       "reasons": stats["quarantine_reasons"]},
        "reconciliation": reconcile(ledger)["checks"],
        "provenance": reconcile_provenance(export_dir),
        "derivation": "ledger join of data-*.jsonl + source-*.jsonl + "
                      "quarantine.jsonl",
    }


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return -1.0


def _verification_states(entries) -> dict[str, int]:
    """Counts per honest state; VERIFIED never inferred from a parse success."""
    out = {"AST_PARSE_OK": 0, "SYNTAX_OK": 0, "TEST_PASS": 0,
           "FACT_CHECKED": 0, "SOURCE_CORROBORATED": 0, "VERIFIED": 0}
    for e in entries:
        passed = set(e.checks_passed)
        if "ast_parse" in passed or "syntax" in passed:
            out["AST_PARSE_OK"] += 1
        if "compile" in passed or "syntax" in passed:
            out["SYNTAX_OK"] += 1
        if "tests" in passed or "test_pass" in passed:
            out["TEST_PASS"] += 1
        if "fact_check" in passed:
            out["FACT_CHECKED"] += 1
        if e.corroborated:
            out["SOURCE_CORROBORATED"] += 1
        if e.verdict == "VERIFIED":
            out["VERIFIED"] += 1
    return out


def curriculum_coverage(export_dir: str | Path, *, topic_filter: str = "python"
                        ) -> dict[str, Any]:
    """Curriculum coverage for the exported rows (substantive evidence only)."""
    export_dir = Path(export_dir)
    from ..records import record_from_json
    records = []
    for path in sorted(export_dir.glob("data-*.jsonl")):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = record_from_json(line)
                except Exception:  # noqa: BLE001 - malformed rows counted later
                    continue
                if topic_filter and topic_filter not in (rec.topic or "").lower():
                    continue
                records.append({"topic": rec.topic, "record_type":
                                rec.record_type or "document",
                                "difficulty": rec.difficulty,
                                "title": rec.title, "text": rec.text,
                                "fields": rec.fields})
    coverage = build_coverage(records)
    coverage["topic_filter"] = topic_filter
    coverage["content_sha"] = sha256_text(
        "".join(r["text"][:512] for r in records))
    return coverage


def hardware_report() -> dict[str, Any]:
    """Detected runtime limits — read from cgroup/affinity, not cpu_count()."""
    from ..hardware import HardwareProfile
    profile = HardwareProfile.detect()
    data = profile.to_dict()
    data["note"] = ("values come from the live container (cgroup v2/v1 quota, "
                    "sched_getaffinity, /proc, cgroup memory limit); RAM and "
                    "CPU are limits and recommendations, not a claim that the "
                    "run consumed them")
    return data


def release_gate(export_dir: str | Path) -> dict[str, bool]:
    """Pass/fail gates the spec requires before anything is published."""
    ledger = build_ledger(export_dir)
    rec = reconcile(ledger)
    from .splits_audit import splits_audit
    audit = splits_audit(export_dir) or {}
    metrics = quality_metrics(export_dir)
    return {
        "provenance_1_to_1": rec["ok"],
        "no_orphan_sources": rec["checks"]["no_orphan_source_entries"],
        "ledger_verdicts_resolved": rec["checks"]["ledger_verdicts_resolved"],
        "splits_leak_free": bool(audit.get("leak_free", True)),
        "exported_rows_nonzero": metrics["records"] > 0,
    }


def write_artifacts(export_dir: str | Path, *, provider_health: dict | None =
                    None, plan: Any | None = None) -> dict[str, str]:
    """Write every audit artifact; returns {name: path}."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    payloads: dict[str, Any] = {
        "quality_metrics.json": quality_metrics(export_dir),
        "curriculum_coverage.json": curriculum_coverage(export_dir),
        "hardware_report.json": hardware_report(),
    }
    if provider_health is not None:
        payloads["provider_health.json"] = provider_health
    if plan is not None and getattr(plan, "planner_meta", None):
        payloads["plan.json"] = {
            "instruction": plan.instruction, "topic": plan.topic,
            "language": plan.language, "difficulty": plan.difficulty,
            "record_types": plan.record_types, "subtopics": plan.subtopics,
            "providers": [p.name for p in plan.providers],
            "planner_meta": plan.planner_meta,
            "notes": plan.notes,
        }
    from .splits_audit import splits_audit
    audit = splits_audit(export_dir)
    if audit is not None:
        payloads["splits_audit.json"] = audit
    import json
    from ..util import atomic_write_text
    for name, payload in payloads.items():
        target = export_dir / name
        atomic_write_text(target, json.dumps(payload, indent=1,
                                             ensure_ascii=False,
                                             default=str))
        written[name] = str(target)
    return written
