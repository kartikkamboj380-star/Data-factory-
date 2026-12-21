"""Structured training formats (spec §6) and provenance separation (spec §4).

Two views of every record:

* **Clean task view** — one of the task schemas (instruction / qa / code /
  docs).  This is what the model-facing training files contain: no crawler
  annotations, no fetch timestamps, no pipeline commentary.
* **Provenance view** — URL, provider, license, author, retrieval time,
  content hash, collection method, verdict + quality scores.  Exported as a
  *separate* sidecar for auditing, license compliance, dedup and takedowns.
  Nothing is erased: the two views join on ``id``.

Schemas are validated before export; records that cannot be represented
honestly (e.g. a "qa" record with no actual question) fall back to the
docs schema instead of fabricating content.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .records import Record

# ---------------------------------------------------------------- schemas
TASK_SCHEMAS: dict[str, tuple[str, ...]] = {
    "instruction": ("instruction", "input", "output", "topic", "difficulty"),
    "qa": ("question", "answer", "topic", "difficulty", "evidence_status"),
    "code": ("task", "language", "prompt", "code", "expected_answer",
             "tests", "difficulty"),
    "docs": ("title", "section", "content", "topic", "language"),
}

# Stable column order for fixed-column formats (csv/parquet): the union of
# all task schemas plus the join key.
TASK_COLUMNS: tuple[str, ...] = ("id",) + tuple(
    dict.fromkeys(f for fields in TASK_SCHEMAS.values() for f in fields))

TASK_FORMATS = tuple(TASK_SCHEMAS)
EVIDENCE_MAP = {"VERIFIED": "verified", "LIKELY": "likely",
                "UNCERTAIN": "uncertain", "INVALID": "rejected",
                "REJECTED": "rejected"}


def resolve_task_format(rec: Record, fmt: str = "auto") -> str:
    """Pick the honest schema for a record (never fabricates structure)."""
    if fmt and fmt != "auto":
        if fmt not in TASK_SCHEMAS:
            raise ValueError(f"unknown task format {fmt!r}; "
                             f"expected one of {TASK_FORMATS} or 'auto'")
        return fmt
    ct = (rec.content_type or "").lower()
    if ct in ("qa", "question", "q_and_a"):
        return "qa"
    if ct == "code":
        return "code"
    return "docs"          # markdown/html/text/structured rows -> docs chunk


def _difficulty(rec: Record) -> str:
    """Heuristic beginner/intermediate/advanced label (never a fact claim)."""
    depth = float(rec.quality_scores.get("depth") or 0.0)
    words = len(rec.text.split())
    if depth >= 0.55 or words > 1200:
        return "advanced"
    if depth >= 0.30 or words > 450:
        return "intermediate"
    return "beginner"


def _code_language(rec: Record) -> str:
    meta = rec.extraction.get("provider_meta") or {}
    lang = str(rec.extraction.get("language") or meta.get("language")
               or rec.language or "").lower()
    if lang:
        return lang
    if rec.source_provider == "pypi":
        return "python"
    if rec.source_provider == "npm":
        return "javascript"
    if rec.source_provider == "github" and str(
            rec.source_id).endswith(".cs"):
        return "csharp"
    return "unknown"


def convert_task_record(rec: Record,
                        fmt: str = "auto") -> tuple[dict[str, Any], str]:
    """Convert a record to its clean task view; returns (dict, format_used).

    ``format_used`` may differ from the requested one when honesty forces
    a fallback (a 'qa' record with no actual question becomes docs).
    """
    fmt = resolve_task_format(rec, fmt)
    rid = rec.id
    topic = rec.topic or ""
    if fmt == "qa":
        meta = rec.extraction.get("provider_meta") or {}
        question = str(rec.extraction.get("question") or meta.get("question")
                       or rec.title or "")
        # Only a genuine question signal may become a QA pair (spec §6).
        if "?" not in question:
            fmt = "docs"
        else:
            return {
                "id": rid,
                "question": question.strip(),
                "answer": rec.text,
                "topic": topic,
                "difficulty": _difficulty(rec),
                "evidence_status": EVIDENCE_MAP.get(rec.verdict, "uncertain"),
            }, "qa"
    if fmt == "code":
        return {
            "id": rid,
            "task": str(rec.extraction.get("task") or "explain"),
            "language": _code_language(rec),
            "prompt": rec.title or "",
            "code": rec.text,
            "expected_answer": str(rec.extraction.get("explanation") or ""),
            "tests": list(rec.extraction.get("tests") or []),
            "difficulty": _difficulty(rec),
        }, "code"
    if fmt == "instruction":
        return {
            "id": rid,
            "instruction": rec.title or (f"Explain {topic}" if topic
                                         else "Explain the following content"),
            "input": "",
            "output": rec.text,
            "topic": topic,
            "difficulty": _difficulty(rec),
        }, "instruction"
    # docs chunk (default)
    return {
        "id": rid,
        "title": rec.title or "",
        "section": str(rec.extraction.get("section") or ""),
        "content": rec.text,
        "topic": topic,
        "language": rec.language or "en",
    }, "docs"


def to_task_record(rec: Record, fmt: str = "auto") -> dict[str, Any]:
    """Convert a pipeline record into its clean task-schema view."""
    return convert_task_record(rec, fmt)[0]


def validate_task_record(d: dict[str, Any], fmt: str) -> list[str]:
    """Schema validation before export (spec §6).  Returns error list."""
    errors: list[str] = []
    fields = TASK_SCHEMAS.get(fmt)
    if fields is None:
        return [f"unknown_format:{fmt}"]
    for f in fields:
        if f not in d:
            errors.append(f"missing_field:{f}")
    required = {
        "instruction": ("instruction", "output"),
        "qa": ("question", "answer"),
        "code": ("code",),
        "docs": ("content",),
    }[fmt]
    for f in required:
        val = d.get(f)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"empty_required:{f}")
    if fmt == "qa" and isinstance(d.get("answer"), str) \
            and len(d["answer"].strip()) < 20:
        errors.append("answer_too_short")
    return errors


# ------------------------------------------------------------- provenance
def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def provenance_view(rec: Record) -> dict[str, Any]:
    """Audit-side metadata (spec §4): kept out of model-facing text but
    never erased — joined to the clean view via ``id``."""
    return {
        "id": rec.id,
        "source_url": rec.source_url,
        "source_provider": rec.source_provider,
        "source_host": rec.source_host,
        "source_id": rec.source_id,
        "license": rec.license,
        "author": str(rec.extraction.get("author") or ""),
        "collected_at": rec.collected_at,
        "retrieved_via": rec.source_provider or "http_fetch",
        "content_hash": content_hash(rec.text),
        "content_type": rec.content_type,
        "content_bytes": rec.content_bytes,
        "http_status": rec.http_status,
        "origin": rec.origin,
        "verdict": rec.verdict,
        "verdict_reasons": list(rec.verdict_reasons),
        "quality_scores": dict(rec.quality_scores),
        # provider-level detail (HF dataset/config/file/row counts, package
        # ids, ...) — trimmed copy kept for audits (spec §3, §4)
        "provider_meta": dict(rec.extraction.get("provider_meta") or {}),
    }


def clean_view(rec: Record, fmt: str = "auto",
               inline_provenance: bool = False) -> dict[str, Any]:
    """Model-facing export row; ``inline_provenance`` restores the legacy
    merged layout (export.provenance: inline) for old consumers."""
    d = to_task_record(rec, fmt)
    if inline_provenance:
        prov = provenance_view(rec)
        prov.pop("content_hash", None)
        d.update(prov)
    return d
