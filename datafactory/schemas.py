"""Versioned record-type schemas with validation + training-format adapters.

Each dataset record type declares which ``fields`` are REQUIRED and which are
OPTIONAL, plus a light structural validator.  Every exported record is
validated against its schema before it can enter a strict export — malformed,
empty-required-field, or mismatched records are rejected with reason codes.

Adapters convert canonical records into common fine-tuning formats
(``chat_messages``, ``instruction_input_output``) while keeping provenance and
quality metadata out of the model-facing text.
"""

from __future__ import annotations

import re
from typing import Any

from .records import (SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, Origin,
                      Record)
from .util import now_iso

# --------------------------------------------------------------- definitions
# field spec: {field_name: (required, value_kind)}
# value kinds: "text" (non-empty str), "str", "list", "list_str",
#              "int", "dict", "choices:beginner|intermediate|advanced"
_RECORD_TYPES: dict[str, dict[str, tuple[bool, str]]] = {
    "document": {},
    "docs_chunk": {
        "section": (False, "text"),
    },
    "code": {
        "code": (True, "text"),
        "code_language": (False, "text"),
    },
    "qa": {
        "question": (True, "text"),
        "answer": (True, "text"),
    },
    "gk": {
        "question": (True, "text"),
        "answer": (True, "text"),
    },
    "math": {
        "question": (True, "text"),
        "answer": (True, "text"),
        "solution": (False, "text"),
    },
    "mcq": {
        "question": (True, "text"),
        "options": (True, "list_str"),
        "answer": (True, "text"),
    },
    "coding_qa": {
        "instruction": (True, "text"),
        "code": (True, "text"),
        "explanation": (False, "text"),
        "code_language": (False, "text"),
        "tests": (False, "list"),
    },
    "code_completion": {
        "instruction": (True, "text"),
        "prefix": (True, "text"),
        "completion": (True, "text"),
        "code_language": (False, "text"),
    },
    "instruction": {
        "instruction": (True, "text"),
        "output": (True, "text"),
        "input": (False, "text"),
    },
    "dialogue": {
        "messages": (True, "list"),
    },
    "reasoning": {
        "question": (True, "text"),
        "answer": (True, "text"),
        "explanation": (False, "text"),
    },
    "summary": {
        "document": (True, "text"),
        "summary": (True, "text"),
    },
}

_DIFFICULTIES = {"beginner", "intermediate", "advanced", ""}
_DIFFICULTY_RE = re.compile(r"choices:.+")


def known_record_types() -> list[str]:
    return sorted(_RECORD_TYPES)


def validate_record(rec: Record) -> list[str]:
    """Validate a record against its declared record-type schema.

    Returns a list of issue codes; an empty list means the record is valid.
    Pure function — never mutates the record.
    """
    issues: list[str] = []
    rtype = (rec.record_type or "document").strip()
    if rtype == "document" or rtype not in _RECORD_TYPES:
        if rtype not in _RECORD_TYPES and rtype != "document":
            issues.append("schema:unknown_record_type")
        # base invariants still apply to documents
    if not rec.id:
        issues.append("schema:missing_id")
    if not rec.text and not rec.fields:
        issues.append("schema:empty_content")
    if rec.difficulty and rec.difficulty not in _DIFFICULTIES:
        issues.append("schema:bad_difficulty")
    # record schema 2.x OR the clean export schema 3.0 (dataset rows).
    # Provenance-leak checking is done on the raw row keys (a Record's
    # defaulted attributes cannot distinguish "absent" from "empty").
    if (rec.schema_version not in SUPPORTED_SCHEMA_VERSIONS
            and rec.schema_version != EXPORT_SCHEMA_VERSION):
        issues.append("schema:version_mismatch")
    if rec.verdict not in {"VERIFIED", "LIKELY", "UNCERTAIN", "INVALID",
                           "NOT_RUN", "NOT_CHECKED", "PENDING"}:
        issues.append("schema:bad_verdict")

    spec = _RECORD_TYPES.get(rtype)
    if spec:
        for fname, (required, kind) in spec.items():
            val = rec.fields.get(fname)
            if val is None or (isinstance(val, str) and not val.strip()):
                if required:
                    issues.append(f"schema:missing_required_field:{fname}")
                continue
            issue = _check_kind(fname, val, kind)
            if issue:
                issues.append(issue)
    # duplicate ids are checked at export time (needs the whole set)
    return issues


def _check_kind(fname: str, val: Any, kind: str) -> str | None:
    if kind == "text":
        if not isinstance(val, str) or len(val.strip()) < 2:
            return f"schema:bad_field:{fname}"
        return None
    if kind == "list_str":
        if not isinstance(val, list) or not val:
            return f"schema:bad_field:{fname}"
        if not all(isinstance(x, str) and x.strip() for x in val):
            return f"schema:bad_field:{fname}"
        return None
    if kind == "list":
        if not isinstance(val, list):
            return f"schema:bad_field:{fname}"
        return None
    if kind == "int":
        if not isinstance(val, int):
            return f"schema:bad_field:{fname}"
        return None
    return None


def validate_export_set(records: list[Record]) -> dict[str, Any]:
    """Validate a whole export: schemas + duplicate ids.

    Returns a summary with per-issue counts and duplicate id clusters.
    """
    seen: dict[str, str] = {}
    dupes: list[str] = []
    issue_counts: dict[str, int] = {}
    invalid_records = 0
    for rec in records:
        if rec.id in seen:
            dupes.append(rec.id)
        else:
            seen[rec.id] = rec.source_url
        issues = validate_record(rec)
        if issues:
            invalid_records += 1
        for issue in issues:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "records": len(records),
        "schema_invalid_records": invalid_records,
        "duplicate_ids": len(dupes),
        "duplicate_id_examples": dupes[:10],
        "issue_counts": issue_counts,
        "valid": invalid_records == 0 and not dupes,
    }


# ------------------------------------------------------------------ adapters
def _guess_content_type(rec: Record) -> str:
    if rec.record_type in ("coding_qa", "code", "code_completion"):
        return "code"
    return rec.record_type


def to_instruction_io(rec: Record) -> dict[str, Any] | None:
    """Adapter: instruction/input/output fine-tuning format.

    Model-facing fields carry ONLY content; provenance stays under ``meta``.
    Returns None for record types without a prompt/response pair (no
    instruction is invented for them).
    """
    f = rec.fields
    extra: dict[str, Any] = {}
    if rec.record_type in ("qa", "gk", "math", "reasoning"):
        instruction, given, output = (f.get("question", ""), "",
                                      f.get("answer", ""))
    elif rec.record_type == "coding_qa":
        instruction, given, output = (f.get("instruction", ""),
                                      f.get("input", "") or "",
                                      f.get("code", ""))
        extra = {"subtopic": rec.subtopic,
                 "code_language": f.get("code_language", "")}
    elif rec.record_type == "instruction":
        instruction, given, output = (f.get("instruction", ""),
                                      f.get("input", "") or "",
                                      f.get("output", ""))
    elif rec.record_type == "mcq":
        options = [str(o) for o in f.get("options") or []]
        lettered = [f"{chr(65 + i)}. {o}" for i, o in enumerate(options)]
        instruction = "\n".join([f.get("question", ""), *lettered])
        given, output = "", f.get("answer", "")
    elif rec.record_type == "code_completion":
        instruction, given, output = (f.get("instruction", ""),
                                      f.get("prefix", ""),
                                      f.get("completion", ""))
        extra = {"code_language": f.get("code_language", "")}
    else:
        return None
    if not str(instruction).strip() or not str(output).strip():
        return None
    return {
        "instruction": instruction,
        "input": given,
        "output": output,
        # v0.6: adapters keep identity/topic labels only.  License and
        # source_url live in source.jsonl (join by id) — the dataset file
        # never carries provenance.
        "meta": {"id": rec.id, "record_type": rec.record_type,
                 "topic": rec.topic, "difficulty": rec.difficulty, **extra,
                 "language": rec.language},
    }


def to_chat_messages(rec: Record) -> dict[str, Any] | None:
    """Adapter: OpenAI-style chat messages format."""
    io = to_instruction_io(rec)
    if io is None:
        return None
    user = io["instruction"] + (f"\n\n{io['input']}" if io["input"] else "")
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": io["output"]},
        ],
        "meta": io.get("meta", {}),
    }


def _prompt_of(rec: Record) -> str:
    """Model-facing question/instruction for typed records ('' when N/A)."""
    f = rec.fields
    for key in ("question", "instruction"):
        val = f.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _content_of(rec: Record) -> str:
    """Model-facing answer/explanation ('' when the text IS the content)."""
    f = rec.fields
    for key in ("answer", "output", "explanation"):
        val = f.get(key)
        if isinstance(val, str) and val.strip():
            return val
    if rec.record_type in ("qa", "gk", "math", "reasoning", "instruction",
                           "coding_qa"):
        return ""
    return rec.text


def export_view(rec: Record) -> dict[str, Any]:
    """Canonical public export schema (stable field order).

    Content fields first (prompt/content convenience + typed fields), then
    provenance (flat + nested ``source``), then quality (flat verdict +
    nested ``quality`` with per-check evidence).  Machine-checkable via
    :func:`validate_record`.  Optional unavailable fields are ``''``/``[]``
    (never fabricated values).
    """
    from .quality.trust import trust_labels  # quality imports schemas

    checks_passed = [e["validator"] for e in rec.verification_evidence
                     if e.get("status") == "PASS"]
    checks_failed = [e["validator"] for e in rec.verification_evidence
                     if e.get("status") == "FAIL"]
    prompt = _prompt_of(rec)
    content = _content_of(rec)
    return {
        "id": rec.id,
        "record_type": rec.record_type,
        "schema_version": SCHEMA_VERSION,
        "text": rec.text,
        "title": rec.title,
        "prompt": prompt,
        "content": content,
        "fields": rec.fields,
        "topic": rec.topic,
        "subtopic": rec.subtopic,
        "language": rec.language,
        "difficulty": rec.difficulty,
        "region": rec.region,
        "content_type": rec.content_type,
        "source_url": rec.source_url,
        "source_provider": rec.source_provider,
        "source_host": rec.source_host,
        "source_id": rec.source_id,
        "source": {
            "provider": rec.source_provider,
            "url": rec.source_url,
            "repository_or_dataset": rec.source_id,
            "license": rec.license,
            "retrieved_at": rec.collected_at,
        },
        "license": rec.license,
        "collected_at": rec.collected_at,
        "verdict": rec.verdict,
        "trust": trust_labels(rec),
        "quality": {
            "status": rec.verdict,
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "evidence": rec.verification_evidence,
            "reason_codes": list(rec.verdict_reasons),
            # honest difficulty evidence when present (level may be "" when
            # the classifier was uncertain — recorded, never guessed)
            **({"difficulty": rec.checks["difficulty_evidence"]}
               if rec.checks.get("difficulty_evidence") else {}),
            **({"safety_flags": rec.checks["safety_flags"]}
               if rec.checks.get("safety_flags") else {}),
            **({"language_evidence": rec.checks["language_evidence"]}
               if rec.checks.get("language_evidence") else {}),
        },
        "verdict_reasons": rec.verdict_reasons,
        "quality_scores": rec.quality_scores,
        "verification_evidence": rec.verification_evidence,
        "origin": rec.origin,
        "created_at": rec.collected_at or now_iso(),
    }


# ---------------------------------------------------------------------------
# v0.6 dataset/source separation (mission §2 contract)
# The canonical export is TWO files: a clean training dataset and a separate
# provenance sidecar.  ``dataset_view`` carries training content only;
# ``source_view`` maps every dataset record id to where it came from and how
# it was judged.  ``export_view`` (above) is the legacy combined view kept
# for backward-compatible consumers.
EXPORT_SCHEMA_VERSION = "3.0"

# fields every dataset row has, in stable order (machine-checked: these are
# also the columns CSV/Parquet dataset exports keep)
DATASET_FIELDS = ("id", "record_type", "schema_version", "text", "title",
                  "prompt", "content", "fields", "topic", "subtopic",
                  "language", "difficulty", "region", "content_type",
                  "origin", "created_at")

# a dataset row must never contain these (they live in source.jsonl)
_PROVENANCE_FIELD_RE = re.compile(
    r"^(source|quality|verdict|trust|license|collected_at|extraction|http_|"
    r"duplicate_of|checks|verification)")


def dataset_view(rec: Record) -> dict[str, Any]:
    """The clean training row: content + typed fields + task labels only.

    No source URLs, no provider metadata, no license, no retrieval logs and
    no quality/verification blocks.  ``tests/test_source_separation.py``
    asserts this mechanically.
    """
    return {
        "id": rec.id,
        "record_type": rec.record_type,
        "schema_version": EXPORT_SCHEMA_VERSION,
        "text": rec.text,
        "title": rec.title,
        "prompt": _prompt_of(rec),
        "content": _content_of(rec),
        "fields": rec.fields,
        "topic": rec.topic,
        "subtopic": rec.subtopic,
        "language": rec.language,
        "difficulty": rec.difficulty,
        "region": rec.region,
        "content_type": rec.content_type,
        # synthetic records must be identifiable as such in the dataset file
        # itself (mission §2); "collected" is the default origin
        "origin": rec.origin or Origin.COLLECTED.value,
        "created_at": rec.collected_at or now_iso(),
    }


def source_view(rec: Record) -> dict[str, Any]:
    """The provenance row for one dataset record (source.jsonl).

    Maps ``id`` to where the record came from, its license/rights status,
    when it was retrieved, how it was extracted, and the full quality
    verdict with per-check evidence.  Unknown/missing provenance is recorded
    as such — never fabricated, never marked verified without evidence.
    """
    from .licensing import license_family
    from .quality.trust import trust_labels  # quality imports schemas

    lic = (rec.license or "").strip()
    license_status = "declared" if lic else "unknown"
    sources: list[dict[str, Any]] = []
    if rec.source_url or rec.source_provider or rec.source_id:
        sources.append({
            "provider": rec.source_provider or "",
            "url": rec.source_url or "",
            "repository_or_dataset": rec.source_id or "",
            "license": lic,
            "license_family": license_family(lic) if lic else "unknown",
            "retrieved_at": rec.collected_at or "",
            "http_status": rec.http_status or 0,
            "content_bytes": rec.content_bytes or 0,
            "role": "primary",
        })
    # genuinely derived-from-multiple-inputs records: corroborating sources
    # recorded by the verifier become additional provenance entries
    for ev in rec.verification_evidence:
        for url in (ev.get("urls") or [])[:4]:
            if url and url != rec.source_url:
                sources.append({
                    "provider": "",
                    "url": url,
                    "repository_or_dataset": "",
                    "license": "",
                    "license_family": "unknown",
                    "retrieved_at": rec.collected_at or "",
                    "http_status": 0,
                    "content_bytes": 0,
                    "role": "corroboration",
                })
    checks_passed = [e["validator"] for e in rec.verification_evidence
                     if e.get("status") == "PASS"]
    checks_failed = [e["validator"] for e in rec.verification_evidence
                     if e.get("status") == "FAIL"]
    return {
        "id": rec.id,
        "dataset_schema_version": EXPORT_SCHEMA_VERSION,
        "origin": rec.origin or Origin.COLLECTED.value,
        "sources": sources,
        "license": lic,
        "license_status": license_status,
        "verdict": rec.verdict,
        "trust": trust_labels(rec),
        "quality": {
            "status": rec.verdict,
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "evidence": rec.verification_evidence,
            "reason_codes": list(rec.verdict_reasons),
            "quality_scores": dict(rec.quality_scores),
        },
        "duplicate_of": rec.duplicate_of or "",
        "extraction": dict(rec.extraction) if rec.extraction else {},
        "pipeline": {
            "engine": "DATA FACTORY (datafactory)",
            "record_schema": SCHEMA_VERSION,
        },
        "synthetic": rec.origin == Origin.SYNTHETIC.value,
    }


def has_provenance_leak(row: dict[str, Any]) -> list[str]:
    """Keys of a dataset row that carry provenance (must be empty list).

    Used by tests and by ``datafactory validate`` to mechanically prove the
    separation contract on real exported files.
    """
    return [k for k in row if _PROVENANCE_FIELD_RE.match(k)]


def validate_dataset_row(row: dict[str, Any]) -> list[str]:
    """Structural check of one exported dataset row (clean schema v3)."""
    issues: list[str] = []
    if not row.get("id"):
        issues.append("dataset:missing_id")
    if not row.get("record_type"):
        issues.append("dataset:missing_record_type")
    if row.get("schema_version") != EXPORT_SCHEMA_VERSION:
        issues.append("dataset:schema_version_mismatch")
    leaks = has_provenance_leak(row)
    if leaks:
        issues.append("dataset:provenance_leak:" + ",".join(leaks))
    if not row.get("text") and not row.get("fields"):
        issues.append("dataset:empty_content")
    return issues
