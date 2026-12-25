"""Versioned structured collection plan: contract, validation, migration.

The planner's full output is published as a *structured plan* (mission §1B
contract).  The execution engine keeps using the in-memory :class:`Plan`
object; the structured view is what ``datafactory plan --json`` prints, what
tests assert against, and what a resumed run re-validates before continuing.

``PLAN_VERSION`` is bumped whenever a field's meaning changes in an
incompatible way; :func:`migrate_structured_plan` upgrades older persisted
plans so old run directories keep working.
"""

from __future__ import annotations

import re
from typing import Any

PLAN_VERSION = "1"

KNOWN_INTENTS = frozenset({"create_dataset", "plan_only", "extend_dataset"})

KNOWN_FORMATS = frozenset({"jsonl", "json", "csv", "txt", "parquet"})

KNOWN_RECORD_TYPES = frozenset({
    "coding_qa", "qa", "code", "docs_chunk", "document", "instruction",
    "conversational", "reasoning", "educational", "math", "mcq", "gk",
    "summary", "explanation",
})

DIFFICULTY_LEVELS = frozenset(
    {"beginner", "intermediate", "advanced", "expert"})

_VERDICT_POLICY = frozenset(
    {"strict", "balanced", "fast", "include_unverified", "include_uncertain"})


def structured_plan(plan: Any) -> dict[str, Any]:
    """Build the versioned structured-plan dict from a planner ``Plan``."""
    subtopics = []
    for s in getattr(plan, "subtopic_details", None) or []:
        subtopics.append({
            "name": s.get("name", ""),
            "parent": s.get("parent", ""),
            "difficulty": list(s.get("difficulty") or []),
            "budget": {
                "records": s.get("budget", {}).get("records"),
                "bytes": s.get("budget", {}).get("bytes"),
                "weight": s.get("budget", {}).get("weight", 1.0),
            },
            "queries": list(s.get("queries") or []),
        })
    if not subtopics:
        # fall back to the flat subtopic list (older plans)
        for name in getattr(plan, "subtopics", []) or []:
            subtopics.append({
                "name": name,
                "parent": getattr(plan, "topic", ""),
                "difficulty": list(getattr(plan, "difficulty_levels", [])
                                   or []),
                "budget": {
                    "records": None,
                    "bytes": (getattr(plan, "subtopic_budgets", {}) or
                              {}).get(name),
                    "weight": 1.0,
                },
                "queries": [],
            })
    difficulty = list(getattr(plan, "difficulty_levels", []) or [])
    if not difficulty and getattr(plan, "difficulty", ""):
        difficulty = [d for d in
                      re.split(r"[,\s]+", plan.difficulty or "") if d]
    meta = dict(getattr(plan, "planner_meta", {}) or {})
    evidence = dict(getattr(plan, "field_evidence", {}) or {})
    assumptions = list(getattr(plan, "assumptions", []) or [])
    ambiguities = list(getattr(plan, "ambiguities", []) or [])
    constraints = list(getattr(plan, "constraints", []) or [])
    notes = list(getattr(plan, "notes", []) or [])
    # notes that were never classified become disclosed assumptions
    covered = {a.get("reason", "") for a in assumptions}
    for note in notes:
        if note not in covered:
            assumptions.append({"field": "note", "value": note,
                                "reason": note})
    return {
        "plan_version": PLAN_VERSION,
        "original_request": getattr(plan, "instruction", ""),
        "normalized_request": getattr(plan, "normalized_request", "")
        or getattr(plan, "instruction", ""),
        "intent": getattr(plan, "intent", "create_dataset"),
        "topic": getattr(plan, "topic", ""),
        "domain": getattr(plan, "domain", "")
        or getattr(plan, "dataset_type", "general"),
        "dataset_type": getattr(plan, "dataset_type", "general"),
        "dataset_name": getattr(plan, "dataset_name", "dataset"),
        "subtopics": subtopics,
        "programming_language": (getattr(plan, "programming_language", "")
                                 or getattr(plan, "language", "")),
        "instruction_language": getattr(plan, "instruction_language", None)
        or None,
        "difficulty": difficulty,
        "region": getattr(plan, "region", "") or None,
        "audience": getattr(plan, "audience", "") or None,
        "purpose": getattr(plan, "purpose", "") or None,
        "record_types": list(getattr(plan, "record_types", []) or []),
        "requested_formats": list(getattr(plan, "export_formats", [])
                                  or ["jsonl"]),
        "natural_language_scope": getattr(plan, "languages", "") or None,
        "target_size_bytes": getattr(plan, "target_bytes", 0) or None,
        "target_size": getattr(plan, "target_size", ""),
        "constraints": constraints,
        "providers": [
            {"name": p.name, "options": p.options, "rationale": p.rationale}
            for p in (getattr(plan, "providers", []) or [])],
        "trusted_source_policy": dict(
            getattr(plan, "trusted_source_policy", {}) or {}),
        "budget_policy": dict(getattr(plan, "budgets", {}) or {}),
        "ambiguities": ambiguities,
        "assumptions": assumptions,
        "planner": {
            "mode": meta.get("mode", "deterministic"),
            "confidence": float(meta.get("confidence", 0.0)),
            "taxonomy_version": meta.get("taxonomy_version", ""),
            "llm_assisted": bool(meta.get("llm_assisted", False)),
        },
        "evidence": evidence,
        "quality_profile": getattr(plan, "quality_profile", "balanced"),
    }


def validate_structured_plan(sp: dict[str, Any]) -> list[str]:
    """Validate a structured plan against the versioned contract.

    Returns a list of human-readable violations (empty when valid).  The
    planner self-checks every plan it produces; a resumed run re-validates
    the persisted plan before executing it.
    """
    errors: list[str] = []
    if not isinstance(sp, dict):
        return ["plan is not an object"]
    version = str(sp.get("plan_version", ""))
    if version != PLAN_VERSION:
        errors.append(f"unsupported plan_version {version!r} "
                      f"(expected {PLAN_VERSION!r})")
        return errors

    def _req(key: str, typ: type | tuple[type, ...]) -> None:
        if key not in sp:
            errors.append(f"missing required field {key!r}")
        elif not isinstance(sp[key], typ):
            errors.append(f"field {key!r} must be {typ}")

    for key, typ in (("original_request", str), ("normalized_request", str),
                     ("intent", str), ("topic", str), ("domain", str),
                     ("dataset_type", str)):
        _req(key, typ)
    for key in ("subtopics", "record_types", "requested_formats",
                "providers", "constraints", "ambiguities", "assumptions"):
        if key in sp and not isinstance(sp[key], list):
            errors.append(f"field {key!r} must be a list")
    if sp.get("intent") not in KNOWN_INTENTS:
        errors.append(f"unknown intent {sp.get('intent')!r}")

    names: set[str] = set()
    for i, s in enumerate(sp.get("subtopics") or []):
        if not isinstance(s, dict) or not s.get("name"):
            errors.append(f"subtopic[{i}] has no name")
            continue
        name = s["name"]
        if name in names:
            errors.append(f"duplicate subtopic name {name!r}")
        names.add(name)
        queries = s.get("queries")
        if queries is not None and not all(isinstance(q, str)
                                           for q in queries):
            errors.append(f"subtopic {name!r}: queries must be strings")
        budget = s.get("budget") or {}
        if not isinstance(budget, dict):
            errors.append(f"subtopic {name!r}: budget must be an object")
        else:
            for key in ("records", "bytes"):
                v = budget.get(key)
                if v is not None and (not isinstance(v, int) or v < 0):
                    errors.append(f"subtopic {name!r}: budget.{key} "
                                  "must be a non-negative integer or null")
        for d in s.get("difficulty") or []:
            if d not in DIFFICULTY_LEVELS:
                errors.append(f"subtopic {name!r}: unknown difficulty {d!r}")

    for d in sp.get("difficulty") or []:
        if d not in DIFFICULTY_LEVELS:
            errors.append(f"unknown difficulty level {d!r}")
    for rt in sp.get("record_types") or []:
        if rt not in KNOWN_RECORD_TYPES:
            errors.append(f"unknown record type {rt!r}")
    for fmt in sp.get("requested_formats") or []:
        if fmt not in KNOWN_FORMATS:
            errors.append(f"unknown export format {fmt!r}")
    if "providers" not in sp or not isinstance(sp.get("providers"), list):
        # an empty list is legal only for migrated legacy plans; a fresh
        # planner plan always carries at least one provider
        errors.append("plan has no providers")

    planner = sp.get("planner") or {}
    if not isinstance(planner, dict):
        errors.append("planner must be an object")
    else:
        if planner.get("mode") not in ("deterministic", "llm_assisted",
                                       "hybrid"):
            errors.append(f"unknown planner mode {planner.get('mode')!r}")
        conf = planner.get("confidence", 0.0)
        if not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
            errors.append("planner.confidence must be in [0, 1]")

    for amb in sp.get("ambiguities") or []:
        if isinstance(amb, dict) and not amb.get("code"):
            errors.append("ambiguity entries need a machine-readable 'code'")
    return errors


def migrate_structured_plan(sp: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a persisted plan of an older version to ``PLAN_VERSION``.

    v0 -> v1: the pre-mission plans had no ``plan_version`` at all; they are
    recognized by their shape and given sensible defaults (intent, planner
    mode deterministic).  Unknown/invalid plans are returned unchanged so
    validation can report the problems.
    """
    if not isinstance(sp, dict):
        return sp
    if sp.get("plan_version") == PLAN_VERSION:
        return sp
    migrated = dict(sp)
    migrated.setdefault("plan_version", PLAN_VERSION)
    migrated.setdefault("original_request",
                        migrated.get("instruction", ""))
    migrated.setdefault("normalized_request",
                        migrated.get("original_request", ""))
    migrated.setdefault("intent", "create_dataset")
    migrated.setdefault("domain", migrated.get("dataset_type", "general"))
    migrated.setdefault("programming_language",
                        migrated.get("language", ""))
    migrated.setdefault("instruction_language", None)
    migrated.setdefault("difficulty", [])
    migrated.setdefault("region", None)
    migrated.setdefault("audience", None)
    migrated.setdefault("purpose", None)
    migrated.setdefault("record_types", [])
    migrated.setdefault("requested_formats", ["jsonl"])
    migrated.setdefault("constraints", [])
    migrated.setdefault("ambiguities", [])
    migrated.setdefault("assumptions", [])
    migrated.setdefault("providers", [])
    migrated.setdefault("trusted_source_policy", {})
    migrated.setdefault("budget_policy", migrated.get("budgets", {}))
    migrated.setdefault("planner", {
        "mode": "deterministic", "confidence": 0.0,
        "taxonomy_version": migrated.get("taxonomy_version", ""),
        "llm_assisted": False,
    })
    migrated.setdefault("evidence", {})
    return migrated
