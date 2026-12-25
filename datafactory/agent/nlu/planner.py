"""The AI NLU planner: LLM understanding first, deterministic fallback.

This module makes the AI model the *primary* understanding system when a
provider is configured and reachable, and keeps the deterministic planner
strictly as a **recorded fallback** — never the other way round, and never
a rename: the planner_meta in the resulting plan states exactly which
provider/model produced the understanding, or why it fell back.

Flow
----
1. build the contract prompt (docs/nlu.md documents the JSON schema);
2. call the configured provider (timeout, retries, size caps);
3. extract + validate the JSON (strict schema; invalid -> fallback);
4. map the validated understanding onto the engine ``Plan`` (the query,
   provider and budget machinery stays deterministic and provider-driven);
5. cache by (normalized request, model, prompt version);
6. record everything honestly in ``plan.planner_meta``:
   ``mode: "ai"`` + provider + model, or ``mode: "deterministic"`` +
   ``fallback_reason``.  The engine, manifest and reports surface it.

An invalid or unavailable AI path NEVER reaches the execution engine: the
worst case is the deterministic plan with a disclosed fallback reason.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ...config import Config
from ...util import parse_size
from ..planner import (
    Plan,
    _rebuild_subtopic_details,
    apply_config_overrides,
    parse_instruction,
)
from .providers import (
    NLUConfig,
    NLUProvider,
    ProviderError,
    ProviderResult,
    build_nlu_provider,
)
from .schema import (
    NLU_SCHEMA_VERSION,
    NLUSchemaError,
    extract_json,
    record_types_for,
    validate_nlu_json,
)

log = logging.getLogger("datafactory.nlu")

SYSTEM_PROMPT = """You are the natural-language understanding module of a \
dataset factory.  You convert one user instruction into a JSON object that \
describes what dataset the user wants.  You output ONLY the JSON object — \
no prose, no markdown fences.

Rules:
- "topic" is a short canonical subject phrase ("Python programming", not \
the whole sentence).
- Extract ONLY what the request actually says.  If the size, region, \
natural language or formats are not stated, omit them or return empty \
values — NEVER invent them.  Defaults you genuinely need go into \
"assumptions" (short strings).
- "difficulty": expand ranges ("beginner to advanced") to the full level \
list ["beginner","intermediate","advanced"].
- "subtopics": the concrete subjects to cover (4 to 14 focused items).  \
For a programming language use its standard curriculum (fundamentals, \
syntax, data types, control flow, functions, OOP, modules, exceptions, \
file handling, testing, concurrency, advanced topics, ...).  For general \
knowledge use region-appropriate subjects (geography, history, polity, \
economy, science, culture, ...).
- "quality_profile": "high" when the user asks for quality/verification, \
"balanced" default, "low" only when the user asks for speed.
- "needs_clarification": true ONLY when no subject at all can be inferred; \
then set "clarification_question" and leave "topic" empty.
- Detect Hindi and Hinglish requests and understand them the same way; \
"natural_languages" reflects the natural language of the requested CONTENT \
(e.g. ["hi","en"] for a Hindi GK dataset), not the instruction language.
- confidence: your own 0..1 certainty about the understanding.
"""

USER_TEMPLATE = """Dataset request from the user:

<<<
{instruction}
>>>

Return the JSON object now (schema: topic, domain, programming_language, \
difficulty, subtopics, content_types, purpose, audience, region, \
natural_languages, requested_formats, target_size, quality_profile, \
confidence, needs_clarification, clarification_question, assumptions)."""


@dataclass
class NLUOutcome:
    """The honest record of one AI-planning attempt."""

    plan: Plan | None = None
    mode: str = "deterministic"           # ai | deterministic | clarified
    provider: str = ""
    model: str = ""
    fallback_reason: str = ""
    validation_errors: list[str] = field(default_factory=list)
    clarification_question: str = ""
    ai_confidence: float = 0.0
    raw_response_chars: int = 0
    cached: bool = False
    #: set by non-AI layers too (local NLU) so callers see one shape
    needs_clarification: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "provider": self.provider, "model": self.model,
            "fallback_reason": self.fallback_reason,
            "validation_errors": self.validation_errors[:6],
            "clarification_question": self.clarification_question,
            "ai_confidence": self.ai_confidence,
            "raw_response_chars": self.raw_response_chars,
            "cached": self.cached,
        }


def _cache_key(instruction: str, cfg: NLUConfig) -> str:
    basis = f"{re.sub(chr(92)+'s+', ' ', instruction.strip().lower())}|" \
            f"{cfg.provider}|{cfg.model}|{cfg.prompt_version}|" \
            f"{NLU_SCHEMA_VERSION}"
    return hashlib.sha256(basis.encode()).hexdigest()[:24]


def _extract_target_bytes(size_text: str) -> int | None:
    if not size_text:
        return None
    try:
        return parse_size(size_text)
    except ValueError:
        return None


def apply_nlu_to_plan(plan: Plan, nlu: dict[str, Any],
                      outcome: NLUOutcome, cfg: Config) -> Plan:
    """Map validated AI understanding onto the engine Plan.

    The AI owns *understanding* fields (topic, language, difficulty,
    subtopics, purpose, audience, region, natural languages, formats,
    quality).  The engine owns *mechanics* (providers, budgets, query
    generation) which re-derive from the AI's topic/subtopics so the
    execution stays independent from the AI provider.
    """
    # Evidence must say WHO understood the request.  Labelling a rule-based
    # local NLU result "ai:" would be exactly the mislabelling the mission
    # forbids, so the prefix follows the outcome mode.
    origin = {"ai": "ai", "local_nlu": "local_nlu"}.get(
        outcome.mode, "deterministic")
    ev_src = f"{origin}:{outcome.provider}/{outcome.model}"

    # topic (canonical form from the model)
    if nlu.get("topic"):
        plan.topic = nlu["topic"]
        plan.normalized_request = plan.instruction

    # programming language
    lang = nlu.get("programming_language") or ""
    if lang:
        aliases = {"c++": "c++", "cpp": "c++", "c sharp": "c#", "c#": "c#",
                   "cs": "c#", "javascript": "javascript", "js": "javascript",
                   "typescript": "typescript", "ts": "typescript",
                   "golang": "golang", "go": "golang", "python": "python"}
        lang = aliases.get(lang, lang)
    plan.language = lang
    plan.programming_language = lang

    # dataset type / domain: keep the deterministic type when the AI
    # confirms or refines it; a language without an explicit domain means
    # programming (same rule as the deterministic planner)
    ai_domain = nlu.get("domain") or ""
    if ai_domain and ai_domain != "general":
        plan.dataset_type = ai_domain
    elif lang and plan.dataset_type == "general":
        plan.dataset_type = "programming"
    plan.domain = plan.dataset_type

    # difficulty
    if nlu.get("difficulty"):
        plan.difficulty_levels = list(nlu["difficulty"])
        plan.difficulty = ",".join(plan.difficulty_levels)
        plan.field_evidence["difficulty"] = {
            "value": plan.difficulty_levels,
            "confidence": nlu.get("confidence", outcome.ai_confidence),
            "source": ev_src}

    # subtopics (+ regenerated query plan; budgets re-split)
    if nlu.get("subtopics"):
        plan.subtopics = list(nlu["subtopics"])
        from ..planner import allocate_subtopic_budgets
        plan.subtopic_budgets = allocate_subtopic_budgets(
            plan.subtopics, plan.target_bytes)
        _rebuild_subtopic_details(plan)

    # content types -> record types
    rts = record_types_for(nlu.get("content_types") or [])
    if rts:
        plan.record_types = rts
        plan.field_evidence["record_types"] = {
            "value": rts, "confidence": nlu.get("confidence",
                                                outcome.ai_confidence),
            "source": ev_src}

    # simple understood fields
    if nlu.get("purpose"):
        plan.purpose = nlu["purpose"]
        plan.field_evidence["purpose"] = {
            "value": nlu["purpose"],
            "confidence": nlu.get("confidence", outcome.ai_confidence),
            "source": ev_src}
    if nlu.get("audience"):
        plan.audience = nlu["audience"]
    region = nlu.get("region") or ""
    if region:
        plan.region = region.upper()[:8]
    if nlu.get("natural_languages"):
        plan.languages = ",".join(nlu["natural_languages"])

    # formats
    if nlu.get("requested_formats"):
        plan.export_formats = list(nlu["requested_formats"])
        plan.field_evidence["export_formats"] = {
            "value": plan.export_formats, "confidence": nlu.get("confidence",
                                                                0.8),
            "source": ev_src}

    # target size (only what the request actually said)
    tb = _extract_target_bytes(nlu.get("target_size") or "")
    if tb:
        plan.target_size = nlu["target_size"]
        plan.target_bytes = tb
        plan.subtopic_budgets = {
            s: max(1, int(tb / len(plan.subtopics)))
            for s in plan.subtopics} if plan.subtopics else {}
        if plan.subtopic_details:
            for d in plan.subtopic_details:
                d["budget"]["bytes"] = plan.subtopic_budgets.get(d["name"], 0)

    # quality profile (high -> strict; disclosed)
    qual = nlu.get("quality_profile") or ""
    mapped = {"high": "strict", "balanced": "balanced", "low": "fast",
              "strict": "strict", "medium": "balanced", "fast": "fast"}.get(
        qual, "")
    if mapped and mapped != plan.quality_profile:
        plan.quality_profile = mapped
        plan.notes.append(f"AI set quality profile to {mapped} "
                          f"(from {qual!r})")

    # AI-stated assumptions are appended to the plan's disclosed list
    for a in nlu.get("assumptions") or []:
        plan.assumptions.append({"field": "ai_assumption", "value": a,
                                 "reason": f"stated by {ev_src}"})

    # topic label + name follow the AI topic
    from ..planner import _slugify, _topic_label
    plan.topic_label = _topic_label(plan.topic)
    name = _slugify(plan.language or plan.topic) or "dataset"
    if plan.dataset_type not in ("general",):
        name = f"{name}-{plan.dataset_type}"
    plan.dataset_name = name

    # topic keywords re-derived so providers/relevance match the AI topic
    from ...discovery.base import topic_keywords
    plan.keywords = topic_keywords(plan.topic, plan.dataset_type)
    if plan.language and plan.language not in plan.keywords:
        plan.keywords.insert(0, plan.language)
    return plan


class AIPlanner:
    """Primary NLU: the configured model; deterministic as recorded fallback."""

    def __init__(self, cfg: Config, nlu_cfg: NLUConfig,
                 provider: NLUProvider | None = None):
        self.cfg = cfg
        self.nlu_cfg = nlu_cfg
        self._provider = provider          # injectable (tests)
        self._owns_provider = provider is None

    async def close(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self._provider.close()
            self._provider = None

    # ------------------------------------------------------------ main API
    async def plan(self, instruction: str) -> NLUOutcome:
        outcome = NLUOutcome()
        provider = await self._ensure_provider(outcome)
        if provider is None:
            return await self._fallback(instruction, outcome)

        cache_path = self.cfg.workdir_path / "nlu_cache.json"
        key = _cache_key(instruction, self.nlu_cfg)
        raw_text = None
        if self.nlu_cfg.cache:
            raw_text = self._cache_get(cache_path, key)
            if raw_text is not None:
                outcome.cached = True

        if raw_text is None:
            result: ProviderResult = await provider.complete_json(
                SYSTEM_PROMPT, USER_TEMPLATE.format(
                    instruction=instruction.strip()))
            outcome.provider = result.provider
            outcome.model = result.model
            outcome.raw_response_chars = len(result.text or "")
            if not result.ok:
                outcome.fallback_reason = (
                    f"provider {result.provider or self.nlu_cfg.provider} "
                    f"failed ({result.error_kind}): {result.error}")
                return await self._fallback(instruction, outcome)
            raw_text = result.text
            if self.nlu_cfg.cache:
                self._cache_put(cache_path, key, raw_text)

        # ---- parse + strict validation (invalid plans never proceed)
        try:
            obj = extract_json(raw_text or "")
        except ValueError as exc:
            outcome.fallback_reason = f"unparseable model response: {exc}"
            outcome.validation_errors.append(str(exc))
            return await self._fallback(instruction, outcome)
        try:
            nlu = validate_nlu_json(obj)
        except NLUSchemaError as exc:
            outcome.fallback_reason = f"AI JSON failed schema validation: {exc}"
            outcome.validation_errors.append(str(exc))
            return await self._fallback(instruction, outcome)

        outcome.ai_confidence = nlu.get("confidence", 0.0)
        if nlu.get("needs_clarification") and not nlu.get("topic"):
            outcome.mode = "clarified"
            outcome.clarification_question = (
                nlu.get("clarification_question")
                or "Which subject should the dataset cover?")
            return outcome
        if not nlu.get("topic"):
            outcome.fallback_reason = ("model returned no topic and no "
                                       "clarification request")
            return await self._fallback(instruction, outcome)
        if outcome.ai_confidence < self.nlu_cfg.min_confidence:
            outcome.fallback_reason = (
                f"model confidence {outcome.ai_confidence:.2f} below "
                f"configured minimum {self.nlu_cfg.min_confidence:.2f}")
            return await self._fallback(instruction, outcome)

        # ---- deterministic base (machinery) + AI understanding on top
        base = parse_instruction(instruction, self.cfg)
        apply_config_overrides(base, self.cfg)
        # set before mapping so evidence rows are attributed to the AI layer
        # (apply_nlu_to_plan derives the "ai:"/"local_nlu:" prefix from mode)
        outcome.mode = "ai"
        plan = apply_nlu_to_plan(base, nlu, outcome, self.cfg)
        plan.planner_meta = {
            "mode": "ai",
            "provider": outcome.provider or self.nlu_cfg.provider,
            "model": outcome.model or self.nlu_cfg.model,
            "ai_confidence": outcome.ai_confidence,
            "ai_cached": outcome.cached,
            "prompt_version": self.nlu_cfg.prompt_version,
            "nlu_schema_version": NLU_SCHEMA_VERSION,
            "taxonomy_version": plan.planner_meta.get("taxonomy_version",
                                                      ""),
            "llm_assisted": True,
            # explicitly empty: the record states NO fallback happened
            "fallback_reason": "",
            "validation_errors": list(outcome.validation_errors),
        }
        plan.notes.append(
            f"understanding by AI NLU ({plan.planner_meta['provider']}/"
            f"{plan.planner_meta['model']}"
            + (", cached" if outcome.cached else "")
            + f", confidence {outcome.ai_confidence:.2f})")
        outcome.plan = plan
        outcome.mode = "ai"
        return outcome

    # -------------------------------------------------------- internals
    async def _ensure_provider(self, outcome: NLUOutcome) -> NLUProvider | None:
        if self._provider is not None:
            outcome.provider = self._provider.name
            outcome.model = self._provider.model
            return self._provider
        try:
            self._provider = build_nlu_provider(self.nlu_cfg)
        except ProviderError as exc:
            outcome.fallback_reason = f"provider unavailable: {exc}"
            return None
        outcome.provider = self._provider.name
        outcome.model = self._provider.model
        return self._provider

    async def _fallback(self, instruction: str,
                        outcome: NLUOutcome) -> NLUOutcome:
        """Deterministic fallback with the reason RECORDED, never hidden."""
        plan = parse_instruction(instruction, self.cfg)
        apply_config_overrides(plan, self.cfg)
        meta = plan.planner_meta
        meta["mode"] = "deterministic"
        meta["fallback_reason"] = outcome.fallback_reason or \
            "AI planner not used"
        meta["ai_provider_configured"] = self.nlu_cfg.provider
        meta["ai_model_configured"] = self.nlu_cfg.model
        meta["llm_assisted"] = False
        plan.notes.append(
            "deterministic planner used (AI NLU fallback: "
            f"{outcome.fallback_reason})")
        if outcome.validation_errors:
            meta["ai_validation_errors"] = outcome.validation_errors[:6]
        outcome.plan = plan
        outcome.mode = "deterministic"
        return outcome

    # ------------------------------------------------------------- cache
    def _cache_path(self) -> Any:
        return self.cfg.workdir_path / "nlu_cache.json"

    def _cache_get(self, path: Any, key: str) -> str | None:
        try:
            if not path.exists():
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = data.get(key)
            if isinstance(entry, dict) \
                    and entry.get("prompt_version") == self.nlu_cfg.prompt_version \
                    and isinstance(entry.get("response"), str):
                return entry["response"]
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def _cache_put(self, path: Any, key: str, response: str) -> None:
        from ...util import atomic_write_json
        try:
            data = {}
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
            data = {k: v for k, v in list(data.items())[-99:]}
            data[key] = {"prompt_version": self.nlu_cfg.prompt_version,
                         "response": response[:50000]}
            atomic_write_json(path, data)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            log.warning("nlu cache not saved: %s", exc)


class PlanningClarificationNeeded(Exception):
    """The AI asked the user a clarification question (no plan produced).

    Carries the question so the CLI can surface it verbatim; the engine
    never guesses an answer on the user's behalf.
    """

    def __init__(self, question: str, outcome: NLUOutcome | None = None):
        super().__init__(question)
        self.question = question
        self.outcome = outcome


async def build_plan_auto(instruction: str,
                          cfg: Config,
                          provider: Any | None = None,
                          transport: Any | None = None,
                          ) -> tuple[Plan | None, NLUOutcome]:
    """The single honest entry point used by the CLI and the orchestrator.

    ``cfg.planner_mode``:
      * ``"deterministic"`` -- never call a model (AI disabled by config);
      * ``"ai"`` -- the AI planner is the primary path; if it fails for any
        reason the deterministic plan is returned with the fallback reason
        recorded (never a silent switch);
      * ``"auto"`` (default) -- like ``"ai"`` when ``cfg.ai.enabled`` is
        true, otherwise the deterministic planner with the reason recorded.

    Returns ``(plan, outcome)``; ``plan is None`` means the AI asked a
    clarification question (``outcome.mode == "clarified"``).
    """
    mode = (getattr(cfg, "planner_mode", "auto") or "auto").lower()
    if mode not in ("auto", "ai", "deterministic", "local"):
        mode = "auto"
    ai = getattr(cfg, "ai", None)

    if mode in ("local", "auto") and not getattr(ai, "enabled", False) \
            and mode != "deterministic":
        # v0.8: the offline default is the LOCAL LAYERED NLU (language id ->
        # normalization -> topic ontology -> slot extraction -> validated JSON
        # contract).  It needs no API key and no model download, and it is an
        # NLP rule/lexicon system — never described as an LLM.
        from .local.understander import build_plan_local, to_outcome
        plan, result = build_plan_local(instruction, cfg)
        if plan is not None:
            outcome = to_outcome(result)
            outcome.fallback_reason = (
                "AI planner not enabled (set ai.enabled=true, ai.provider "
                "and ai.model to enable); local layered NLU used instead")
            # keep plan.planner_meta and the outcome in exact agreement: the
            # report, inspect and manifest all read planner_meta
            plan.planner_meta["fallback_reason"] = outcome.fallback_reason
            plan.planner_meta["ai_disabled"] = True
            return plan, outcome
        outcome = NLUOutcome(mode="local_nlu", provider="local",
                            fallback_reason=(
                                "local NLU could not resolve the request "
                                "safely: " + (result.clarification_question
                                              or "no topic evidence")))
        if result.needs_clarification:
            outcome.mode = "clarified"
            outcome.clarification_question = result.clarification_question
            raise PlanningClarificationNeeded(result.clarification_question)

    if mode == "deterministic" or (mode == "auto" and not getattr(
            ai, "enabled", False)):
        outcome = NLUOutcome(mode="deterministic")
        if mode == "deterministic":
            outcome.fallback_reason = (
                "planner_mode=deterministic (AI understanding disabled by "
                "config)")
        else:
            outcome.fallback_reason = (
                "AI planner not enabled (set ai.enabled=true, ai.provider "
                "and ai.model to enable)")
        outcome.provider = ""
        outcome.model = getattr(ai, "model", "") if ai else ""
        from ..planner import apply_config_overrides as _aco
        plan = _aco(parse_instruction(instruction, cfg), cfg)
        meta = plan.planner_meta
        meta["mode"] = "deterministic"
        meta["fallback_reason"] = outcome.fallback_reason
        meta["ai_provider_configured"] = getattr(ai, "provider", "") if ai else ""
        meta["ai_model_configured"] = getattr(ai, "model", "") if ai else ""
        meta["llm_assisted"] = False
        plan.notes.append(
            f"deterministic planner used ({outcome.fallback_reason})")
        outcome.plan = plan
        return plan, outcome

    from .providers import NLUConfig as _NC
    planner = AIPlanner(cfg, _NC.from_ai(ai), provider=provider)
    if transport is not None and provider is None:
        planner._provider = build_nlu_provider(planner.nlu_cfg,
                                               transport=transport)
        planner._owns_provider = True
    try:
        outcome = await planner.plan(instruction)
    finally:
        await planner.close()
    if outcome.mode == "clarified":
        return None, outcome
    return outcome.plan, outcome


def planner_mode_description(cfg: Config) -> str:
    """One-line honest description of which planner will run."""
    mode = (getattr(cfg, "planner_mode", "auto") or "auto").lower()
    ai = getattr(cfg, "ai", None)
    if mode == "deterministic":
        return "deterministic (rules only; AI disabled by --planner)"
    if mode == "ai" or (mode == "auto" and getattr(ai, "enabled", False)):
        model = getattr(ai, "model", "") or "(model not set)"
        return (f"AI NLU primary ({getattr(ai, 'provider', '?')}/{model}); "
                "deterministic fallback recorded on failure")
    if mode == "local":
        return ("local layered NLU (language id -> tokens -> topic ontology -> "
                "slot extraction -> validated JSON contract); no LLM, no API "
                "key")
    return ("local layered NLU (language id -> tokens -> topic ontology -> "
            "slot extraction -> validated JSON contract) by default; enable "
            "ai.enabled + ai.model to make an LLM the primary understanding "
            "path")
