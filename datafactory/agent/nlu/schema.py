"""AI NLU output contract: strict JSON schema validation + plan mapping.

The AI model's ONLY job is to *understand the request* and emit a JSON
object matching :data:`NLU_JSON_SCHEMA`.  Understanding never reaches the
execution engine unvalidated:

1. the model returns text;
2. ``extract_json`` pulls the JSON object out (fences/prose tolerated);
3. ``validate_nlu_json`` enforces the schema (types, enums, size caps);
4. ``apply_nlu_to_plan`` maps validated fields onto the engine's ``Plan``
   (query/provider/budget machinery stays deterministic);
5. anything failing at 2–4 causes a *recorded* fallback to the deterministic
   planner — an invalid AI plan never drives a run.
"""

from __future__ import annotations

import json
import re
from typing import Any

# The published contract the model is asked to fill (docs/nlu.md shows the
# same shape; tests validate it).
NLU_JSON_SCHEMA: dict[str, str] = {
    "topic": "string (required unless needs_clarification) — canonical "
             "subject, e.g. 'Python programming'",
    "domain": "one of: programming, gk, math_science, history, educational, "
              "qa, technical_docs, conversational, reasoning, instruction, "
              "general",
    "programming_language": "string ('' when not a code dataset)",
    "difficulty": "array from: beginner, intermediate, advanced, expert "
                  "(an ascending range expands to every level)",
    "subtopics": "array of strings, 1..20 items, each <= 80 chars",
    "content_types": "array from: explanations, coding_examples, "
                     "coding_questions, answers, questions, exercises, "
                     "tutorials, documentation, mcq, facts",
    "purpose": "string, e.g. 'AI training'",
    "audience": "string, e.g. 'beginners'",
    "region": "string ISO-ish code, e.g. 'IN' (only when the request says "
              "so — never invented)",
    "natural_languages": "array of BCP-47-ish codes, e.g. ['en','hi']",
    "requested_formats": "array from: jsonl, json, csv, txt, parquet",
    "target_size": "string like '500 MB' (only when the request says so)",
    "quality_profile": "low | balanced | high",
    "confidence": "number 0..1 — the model's own understanding confidence",
    "needs_clarification": "boolean — true only when essential information "
                           "is genuinely missing",
    "clarification_question": "string question for the user",
    "assumptions": "array of short strings — every default the model applied",
}

NLU_SCHEMA_VERSION = "1"

_DOMAINS = frozenset({
    "programming", "gk", "math_science", "history", "educational", "qa",
    "technical_docs", "conversational", "reasoning", "instruction", "general",
})
_DIFFICULTY = frozenset({"beginner", "intermediate", "advanced", "expert"})
_CONTENT_TYPES = frozenset({
    "explanations", "coding_examples", "coding_questions", "answers",
    "questions", "exercises", "tutorials", "documentation", "mcq", "facts",
})
_FORMATS = frozenset({"jsonl", "json", "csv", "txt", "parquet"})
_QUALITY = {"low": "fast", "balanced": "balanced", "high": "strict",
            "fast": "fast", "medium": "balanced", "strict": "strict"}

# content-type -> engine record types (the engine's vocabulary)
_RECORD_TYPE_MAP = {
    "explanations": ["explanation"],
    "coding_examples": ["code"],
    "coding_questions": ["coding_qa"],
    "answers": ["qa"],
    "questions": ["qa"],
    "exercises": ["coding_qa", "qa"],
    "tutorials": ["tutorial"],
    "documentation": ["document"],
    "mcq": ["mcq"],
    "facts": ["gk"],
}

# difficulty range phrase -> the full ordered level list
_RANGE_SHORT = {"beginner_to_advanced", "beginner_to_intermediate",
                "intermediate_to_advanced", "beginner_to_expert",
                "intermediate_to_expert", "fundamentals_to_expert",
                "fundamentals_to_advanced"}
_DIFF_ORDER = ["beginner", "intermediate", "advanced", "expert"]


class NLUSchemaError(Exception):
    """The model's JSON is present but does not satisfy the contract."""


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response.

    Tolerates markdown fences, leading prose and trailing commentary —
    models often wrap JSON even in JSON mode.  Raises ValueError when no
    object can be recovered (caller falls back, with the reason recorded).
    """
    if not text or not text.strip():
        raise ValueError("empty model response")
    body = text.strip()
    # strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", body, re.DOTALL)
    if fence:
        body = fence.group(1)
    else:
        # first balanced {...} scan
        start = body.find("{")
        if start == -1:
            raise ValueError("no JSON object in model response")
        depth = 0
        in_str = False
        esc = False
        end = -1
        for i, ch in enumerate(body[start:], start):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            raise ValueError("unterminated JSON object in model response")
        body = body[start:end + 1]
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"model response is not valid JSON: {exc}") from exc
    # ValueError (not TypeError) is the documented contract here
    if not isinstance(obj, dict):
        raise ValueError("model response is not a JSON object")  # noqa: TRY004
    return obj


def validate_nlu_json(obj: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the AI JSON against the contract.

    Returns a cleaned dict (unknown keys dropped, values normalized).
    Raises :class:`NLUSchemaError` with every violation — invalid plans
    never proceed silently.
    """
    errors: list[str] = []
    out: dict[str, Any] = {}

    # ---- clarification path
    needs_clarification = obj.get("needs_clarification")
    if not isinstance(needs_clarification, bool):
        errors.append("needs_clarification must be a boolean")
        needs_clarification = False
    out["needs_clarification"] = needs_clarification
    question = obj.get("clarification_question")
    if question is not None and not isinstance(question, str):
        errors.append("clarification_question must be a string")
        question = None
    out["clarification_question"] = (question or "").strip()[:500]

    # ---- topic
    topic = obj.get("topic")
    if topic is not None and not isinstance(topic, str):
        errors.append("topic must be a string")
        topic = None
    topic = (topic or "").strip()[:200]
    out["topic"] = topic
    if not needs_clarification and not topic:
        errors.append("topic is required unless needs_clarification=true")

    # ---- domain
    domain = str(obj.get("domain") or "").strip().lower()
    if domain and domain not in _DOMAINS:
        errors.append(f"unknown domain {domain!r}")
        domain = "general"
    out["domain"] = domain or "general"

    # ---- programming language
    lang = obj.get("programming_language")
    if lang is not None and not isinstance(lang, str):
        errors.append("programming_language must be a string")
        lang = ""
    out["programming_language"] = (lang or "").strip().lower()[:40]

    # ---- difficulty (array; a range string is expanded)
    diff = obj.get("difficulty")
    levels: list[str] = []
    if isinstance(diff, str):
        diff = [diff]
    if isinstance(diff, list):
        for d in diff:
            if not isinstance(d, str):
                errors.append("difficulty items must be strings")
                continue
            d = d.strip().lower().replace(" ", "_")
            if d in _RANGE_SHORT:
                lo, _, hi = d.partition("_to_")
                lo_i, hi_i = (_DIFF_ORDER.index(lo), _DIFF_ORDER.index(hi))
                if lo_i > hi_i:
                    lo_i, hi_i = hi_i, lo_i
                levels += _DIFF_ORDER[lo_i:hi_i + 1]
            elif "_to_" in d and all(p in _DIFFICULTY for p in
                                     d.split("_to_")):
                # generic two-level range (handles reversed model output
                # like "expert_to_beginner" without a hard-coded phrase)
                lo, _, hi = d.partition("_to_")
                lo_i, hi_i = (_DIFF_ORDER.index(lo), _DIFF_ORDER.index(hi))
                if lo_i > hi_i:
                    lo_i, hi_i = hi_i, lo_i
                levels += _DIFF_ORDER[lo_i:hi_i + 1]
            elif d in _DIFFICULTY:
                if d not in levels:
                    levels.append(d)
            else:
                errors.append(f"unknown difficulty {d!r}")
    elif diff is not None:
        errors.append("difficulty must be an array of strings")
    # keep ascending order (a range is ordered; a list is normalized)
    levels = sorted(set(levels), key=_DIFF_ORDER.index)
    out["difficulty"] = levels

    # ---- subtopics
    subs = obj.get("subtopics")
    if subs is not None and not isinstance(subs, list):
        errors.append("subtopics must be an array of strings")
        subs = None
    clean_subs: list[str] = []
    for s in (subs or []):
        if not isinstance(s, str):
            errors.append("subtopics items must be strings")
            continue
        s = s.strip()[:80]
        if s and s.lower() not in {c.lower() for c in clean_subs}:
            clean_subs.append(s)
        if len(clean_subs) >= 20:
            break
    out["subtopics"] = clean_subs

    # ---- content types
    ctypes = obj.get("content_types")
    if ctypes is not None and not isinstance(ctypes, list):
        errors.append("content_types must be an array")
        ctypes = None
    types: list[str] = []
    for t in (ctypes or []):
        if not isinstance(t, str):
            errors.append("content_types items must be strings")
            continue
        t = t.strip().lower()
        if t in _CONTENT_TYPES and t not in types:
            types.append(t)
        elif t and t not in _CONTENT_TYPES:
            errors.append(f"unknown content type {t!r}")
    out["content_types"] = types

    # ---- simple string fields
    for key in ("purpose", "audience", "region"):
        v = obj.get(key)
        if v is not None and not isinstance(v, str):
            errors.append(f"{key} must be a string")
            v = None
        out[key] = (v or "").strip()[:120]

    # ---- natural languages
    nlangs = obj.get("natural_languages")
    if nlangs is not None and not isinstance(nlangs, list):
        errors.append("natural_languages must be an array")
        nlangs = None
    langs: list[str] = []
    for c in (nlangs or []):
        if not isinstance(c, str):
            errors.append("natural_languages items must be strings")
            continue
        c = c.strip().lower()[:8]
        if re.fullmatch(r"[a-z]{2}(-[a-z]{2,4})?", c) and c not in langs:
            langs.append(c)
        elif c:
            errors.append(f"unknown natural language code {c!r}")
    out["natural_languages"] = langs

    # ---- formats
    fmts = obj.get("requested_formats")
    if fmts is not None and not isinstance(fmts, list):
        errors.append("requested_formats must be an array")
        fmts = None
    clean_fmts: list[str] = []
    for f in (fmts or []):
        if not isinstance(f, str):
            errors.append("requested_formats items must be strings")
            continue
        f = f.strip().lower()
        if f in _FORMATS and f not in clean_fmts:
            clean_fmts.append(f)
        elif f:
            errors.append(f"unknown requested format {f!r}")
    out["requested_formats"] = clean_fmts

    # ---- target size
    size = obj.get("target_size")
    if size is not None and not isinstance(size, str):
        errors.append("target_size must be a string")
        size = None
    out["target_size"] = (size or "").strip()[:20]

    # ---- quality profile
    qual = str(obj.get("quality_profile") or "").strip().lower()
    if qual and qual not in _QUALITY:
        errors.append(f"unknown quality_profile {qual!r}")
        qual = ""
    out["quality_profile"] = qual

    # ---- confidence
    conf = obj.get("confidence", 0.0)
    if not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
        errors.append("confidence must be a number in [0, 1]")
        conf = 0.0
    out["confidence"] = float(conf)

    # ---- assumptions
    assumes = obj.get("assumptions")
    if assumes is not None and not isinstance(assumes, list):
        errors.append("assumptions must be an array")
        assumes = None
    out["assumptions"] = [str(a)[:200] for a in (assumes or [])][:10]

    if errors:
        raise NLUSchemaError("; ".join(errors[:8]))
    return out


def record_types_for(content_types: list[str]) -> list[str]:
    """Map AI content types onto the engine's record-type vocabulary."""
    out: list[str] = []
    for t in content_types:
        for rt in _RECORD_TYPE_MAP.get(t, []):
            if rt not in out:
                out.append(rt)
    return out
