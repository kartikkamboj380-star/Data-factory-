"""The local layered NLU understander — works with no API key and no model.

Pipeline (each layer records itself so the plan can say what actually ran):

    L1 language identification        langid.detect()
    L2 normalization + spelling         tokens.normalize / correct_tokens
    L3 topic ontology + synonyms        ontology.match_topics()
    L4 intent/slot extraction           slots.extract_*
    L5 contract assembly + validation   nlu.schema.validate_nlu_json
    L6 plan mapping                     nlu.planner.apply_nlu_to_plan

This is an **NLP/NLU rule-and-lexicon system**, not a language model.  The
docs and reports must call it that.  When spaCy / fastText / RapidFuzz are
installed they are used automatically and named in ``models_used``; when they
are absent the deterministic layers still produce a plan and say so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ....config import Config
from ..schema import validate_nlu_json
from ..planner import NLUOutcome, apply_nlu_to_plan
from . import langid as lid
from .ontology import (BY_ID, CORRECTABLE, ONTOLOGY_VERSION, TopicMatch,
                       match_topics)
from .slots import (Slot, all_slots, needs_clarification,
                    spelling_corrections)
from .tokens import rapidfuzz_backend, spacy_backend

LAYER_VERSION = "1"

#: content-type vocabulary -> the contract's allowed content types
_CONTRACT_CONTENT = {
    "explanations": ["explanations"],
    "tutorials": ["tutorials"],
    "coding_examples": ["coding_examples"],
    "coding_questions": ["coding_questions"],
    "exercises": ["exercises"],
    "documentation": ["documentation"],
    "qa": ["questions", "answers"],
    "mcq": ["mcq"],
    "facts": ["facts"],
    "projects": ["coding_examples"],
}

_FORMAT_RE = re.compile(r"\b(jsonl|json|csv|parquet|txt|arrow|tsv)\b",
                        re.IGNORECASE)
_FORMAT_MAP = {"jsonl": "jsonl", "json": "json", "csv": "csv",
               "parquet": "parquet", "txt": "txt", "tsv": "txt",
               "arrow": "parquet"}


@dataclass
class LocalNLUResult:
    """Everything the local understander learned about one request."""

    request: str = ""
    contract: dict[str, Any] = field(default_factory=dict)
    slots: dict[str, Slot] = field(default_factory=dict)
    lang: lid.LangId | None = None
    field_confidence: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    layers_used: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    disclosures: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str = ""
    validation_errors: list[str] = field(default_factory=list)
    topic_matches: list[TopicMatch] = field(default_factory=list)
    schema_valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": "local_nlu",
            "layer_version": LAYER_VERSION,
            "ontology_version": ONTOLOGY_VERSION,
            "request": self.request,
            "instruction_language": self.lang.to_dict() if self.lang else {},
            "contract": self.contract,
            "fields": {k: v.to_dict() for k, v in self.slots.items()},
            "field_confidence": self.field_confidence,
            "confidence": round(self.confidence, 3),
            "layers_used": self.layers_used,
            "models_used": self.models_used,
            "disclosures": self.disclosures,
            "assumptions": self.assumptions,
            "ambiguities": self.ambiguities,
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "schema_valid": self.schema_valid,
            "validation_errors": self.validation_errors,
            "topic_candidates": [m.to_dict() for m in self.topic_matches],
        }


def _content_types_from(slots: dict[str, Slot]) -> tuple[list[str], str]:
    """Map the local content vocabulary onto the contract vocabulary."""
    raw = slots["content_types"].value or []
    out: list[str] = []
    for ctype in raw:
        for mapped in _CONTRACT_CONTENT.get(ctype, []):
            if mapped not in out:
                out.append(mapped)
    return out, slots["content_types"].method


def _subtopics(topic: TopicMatch | None, slots: dict[str, Slot],
               text: str) -> tuple[list[str], list[str]]:
    """Curriculum subtopics filtered to the requested levels + explicit asks."""
    if not topic:
        return [], []
    ontology_topic = BY_ID.get(topic.topic.topic_id)
    if not ontology_topic:
        return [], []
    subtopics = list(ontology_topic.subtopics)
    explicit = [h for h in topic.subtopic_hits]
    levels = slots["difficulty"].value or []
    # an "advanced topics" request must not silently pull beginner material
    notes: list[str] = []
    if levels and "beginner" not in levels:
        notes.append(f"difficulty={','.join(levels)} (fundamentals not "
                     "implied)")
    if explicit:
        ordered = explicit + [s for s in subtopics if s not in explicit]
        return ordered[:14], notes
    return subtopics[:14], notes


def _formats(text: str) -> list[str]:
    found: list[str] = []
    for m in _FORMAT_RE.finditer(text or ""):
        mapped = _FORMAT_MAP.get(m.group(1).lower(), "")
        if mapped and mapped not in found:
            found.append(mapped)
    return found


def understand(text: str, cfg: Config | None = None) -> LocalNLUResult:
    """Run every layer and return a validated structured understanding."""
    result = LocalNLUResult(request=text or "")
    raw = (text or "").strip()
    if not raw:
        result.needs_clarification = True
        result.clarification_question = ("What should the dataset be about?")
        result.contract = {"needs_clarification": True,
                           "clarification_question":
                           result.clarification_question, "topic": ""}
        result.layers_used = ["L1:empty", "L5:contract"]
        return result

    # ------------------------------------------------ L1 language id
    lang = lid.detect(raw)
    result.lang = lang
    result.layers_used.append(f"L1:langid({lang.method})")
    if "fasttext" in lang.method or "langdetect" in lang.method:
        result.models_used.extend(lang.models_used)

    # ------------------------------------------------ L2 normalize/spell
    corrections = spelling_corrections(raw, CORRECTABLE)
    work = raw
    if corrections:
        result.disclosures.extend(corrections)
    result.layers_used.append(
        f"L2:tokens(corrected={len(corrections)})")

    # ------------------------------------------------ L3 ontology
    matches = match_topics(work)
    result.topic_matches = matches
    topic = matches[0] if matches else None
    result.layers_used.append(f"L3:ontology(topics={len(matches)})")

    # ------------------------------------------------ L4 slots
    slots = all_slots(work)
    result.slots = slots
    result.layers_used.append("L4:slots")

    # ------------------------------------------------ L5 contract
    content_types, ct_method = _content_types_from(slots)
    difficulty = slots["difficulty"].value or []
    subtopics, sub_notes = _subtopics(topic, slots, work)
    assumptions = list(sub_notes)
    if not content_types:
        assumptions.append("content types defaulted from the topic")
    if not difficulty:
        assumptions.append("difficulty not stated: collecting all levels")
    if not slots["size"].filled:
        assumptions.append("size not stated: using the configured target")
    for name, slot in slots.items():
        if slot.assumed:
            assumptions.append(f"{name} defaulted (no request evidence)")

    clarify, question, ambiguities = needs_clarification(
        slots["topic"], slots["task"], work)
    programming = slots["programming_language"].value or ""
    contract: dict[str, Any] = {
        "topic": (topic.topic.label if topic else ""),
        "domain": (topic.topic.domain if topic else "general"),
        "programming_language": programming,
        "difficulty": list(difficulty),
        "subtopics": subtopics,
        "content_types": content_types,
        "purpose": slots["purpose"].value or "",
        "audience": (difficulty[0] if difficulty else ""),
        "region": slots["region"].value or "",
        "natural_languages": slots["natural_languages"].value or [],
        "requested_formats": _formats(work),
        "target_size": slots["size"].value or "",
        "quality_profile": slots["quality_profile"].value or "balanced",
        "confidence": round(max(
            [s.confidence for s in slots.values() if s.filled] or [0.0]), 3),
        "needs_clarification": bool(clarify),
        "clarification_question": question,
        "assumptions": assumptions,
    }
    result.assumptions = assumptions
    result.ambiguities = ambiguities
    result.needs_clarification = bool(clarify)
    result.clarification_question = question

    try:
        result.contract = validate_nlu_json(contract)
        result.schema_valid = True
    except Exception as exc:  # noqa: BLE001 - contract violation
        result.schema_valid = False
        result.validation_errors = [str(exc)[:300]]
        result.contract = contract
    result.layers_used.append(
        f"L5:contract(valid={result.schema_valid})")

    # ------------------------------------------------ confidences
    result.field_confidence = {name: round(slot.confidence, 3)
                               for name, slot in slots.items()}
    core = ["topic", "difficulty", "content_types", "task"]
    vals = [slots[k].confidence for k in core if slots[k].filled]
    result.confidence = round(sum(vals) / len(vals), 3) if vals else 0.0

    # ------------------------------------------------ optional backends
    _, spacy_note = spacy_backend()
    rf_ok, rf_note = rapidfuzz_backend()
    result.models_used.append(rf_note if rf_ok else rf_note)
    result.models_used.append(spacy_note)
    if not any("fasttext" in m for m in result.models_used):
        result.models_used.append("fastText lid.176.ftz not present "
                                 "(heuristic LID used)")
    return result


def to_outcome(result: LocalNLUResult) -> NLUOutcome:
    """Wrap the local understanding as an NLUOutcome (mode never 'ai')."""
    return NLUOutcome(
        mode="local_nlu",
        provider="local",
        model=f"ontology-{ONTOLOGY_VERSION}",
        fallback_reason="",
        validation_errors=result.validation_errors,
        clarification_question=result.clarification_question,
        ai_confidence=result.confidence,
        needs_clarification=result.needs_clarification,
        extra={"layers_used": result.layers_used,
               "models_used": result.models_used,
               "field_confidence": result.field_confidence,
               "assumptions": result.assumptions,
               "ambiguities": result.ambiguities,
               "instruction_language": (result.lang.lang if result.lang else
                                        ""),
               "ontology_version": ONTOLOGY_VERSION},
    )


def build_plan_local(instruction: str,
                     cfg: Config | None = None) -> tuple[Any, LocalNLUResult]:
    """Understand locally, then hand the engine its plan.

    Returns ``(plan, result)``.  ``plan`` is ``None`` when the request is too
    ambiguous: the caller must surface ``clarification_question`` instead of
    collecting against a guessed topic.
    """
    from ...planner import Plan  # engine plan type
    result = understand(instruction, cfg)
    cfg = cfg or Config()
    if result.needs_clarification or not result.schema_valid:
        return None, result
    # Same ordering as the AI path: parse -> operator config -> understanding.
    # Skipping apply_config_overrides here would silently drop cfg.providers,
    # cfg.provider_options and explicit target sizes (e2e tests caught it).
    from ...planner import apply_config_overrides, parse_instruction
    plan: Plan = apply_config_overrides(parse_instruction(instruction, cfg), cfg)
    outcome = to_outcome(result)
    # An ASSUMED value may inform reporting but must never narrow collection.
    # Content types defaulted from the topic would otherwise turn into a
    # record_type filter and discard every document record (caught by the e2e
    # tests: raw=4, extracted=3, cleaned=0).
    engine_contract = dict(result.contract)
    ct = result.slots.get("content_types")
    if ct is not None and ct.assumed:
        engine_contract["content_types"] = []
    plan = apply_nlu_to_plan(plan, engine_contract, outcome, cfg)
    plan.planner_meta.update({
        "mode": "local_nlu",
        "engine": "local_nlu",
        "provider": "local",
        "model": f"ontology-{ONTOLOGY_VERSION}",
        "llm_used": False,
        "layers_used": result.layers_used,
        "models_used": result.models_used,
        "field_confidence": result.field_confidence,
        "confidence": result.confidence,
        "assumptions": result.assumptions,
        "ambiguities": result.ambiguities,
        "disclosures": result.disclosures,
        "instruction_language": result.lang.lang if result.lang else "",
        "ontology_version": ONTOLOGY_VERSION,
        # the local NLU is the primary offline engine: no fallback happened.
        # build_plan_auto fills this in when it explains why AI was skipped.
        "fallback_reason": "",
    })
    return plan, result
