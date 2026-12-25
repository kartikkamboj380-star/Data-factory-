"""AIPlanner + build_plan_auto: honest modes, guarded gates, disclosed fallback.

The provider here is an in-process fake speaking the ``NLUProvider``
protocol (adapter-level HTTP behavior is covered in
``tests/test_nlu_providers.py`` via httpx.MockTransport).  These tests pin
the *honesty* contract:

* ``mode == "ai"`` only after a real (here: fake) completion + validation;
* every deterministic fallback carries ``fallback_reason`` in planner_meta;
* invalid AI plans never reach the execution engine;
* clarification questions return no plan at all (never a guessed one);
* the engine mechanics (providers/queries/budgets) stay deterministic even
  in AI mode.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

import pytest

from datafactory.agent.nlu.planner import (
    AIPlanner,
    NLUOutcome,
    PlanningClarificationNeeded,
    build_plan_auto,
    planner_mode_description,
)
from datafactory.agent.nlu.providers import NLUConfig, NLUProvider, ProviderResult
from datafactory.config import Config

MISSION_JSON = json.dumps({
    "topic": "Python programming", "domain": "programming",
    "programming_language": "python",
    "difficulty": ["beginner_to_advanced"],
    "subtopics": ["Fundamentals and syntax", "Data types", "Control flow",
                  "Functions", "OOP", "Modules and packages", "Exceptions",
                  "File handling", "Testing", "Concurrency",
                  "Advanced topics", "Best practices"],
    "content_types": ["explanations", "coding_examples", "coding_questions",
                      "answers", "exercises"],
    "purpose": "AI training", "audience": "", "region": "",
    "natural_languages": ["en"], "requested_formats": [], "target_size": "",
    "quality_profile": "high", "confidence": 0.92,
    "needs_clarification": False, "clarification_question": "",
    "assumptions": ["quality 'high' interpreted as strict verification"],
})

CLARIFY_JSON = json.dumps({
    "topic": "", "domain": "general", "programming_language": "",
    "difficulty": [], "subtopics": [], "content_types": [], "purpose": "",
    "audience": "", "region": "", "natural_languages": [],
    "requested_formats": [], "target_size": "", "quality_profile": "",
    "confidence": 0.9, "needs_clarification": True,
    "clarification_question": "Which subject should the dataset cover?",
    "assumptions": [],
})

LOW_CONF_JSON = json.dumps({
    "topic": "maybe python?", "domain": "programming",
    "programming_language": "python", "difficulty": [],
    "subtopics": ["unclear"], "content_types": [], "purpose": "",
    "audience": "", "region": "", "natural_languages": [],
    "requested_formats": [], "target_size": "", "quality_profile": "",
    "confidence": 0.2, "needs_clarification": False,
    "clarification_question": "", "assumptions": [],
})


@dataclass
class FakeProvider(NLUProvider):
    """Scriptable provider speaking the NLUProvider protocol."""
    name: str = "openai_compat"
    _text: str = MISSION_JSON
    _ok: bool = True
    _error: str = ""
    _error_kind: str = ""
    calls: list = field(default_factory=list)

    def __init__(self, cfg: NLUConfig, text: str = MISSION_JSON, ok: bool = True,
                 error: str = "", error_kind: str = ""):
        super().__init__(cfg)
        self._text, self._ok = text, ok
        self._error, self._error_kind = error, error_kind
        self.calls = []

    async def complete_json(self, system: str, user: str) -> ProviderResult:
        self.calls.append({"system": system, "user": user})
        return ProviderResult(ok=self._ok, text=self._text,
                              provider=self.name, model=self.cfg.model,
                              latency_ms=1.0, attempts=1, error=self._error,
                              error_kind=self._error_kind)


def _make(cfg: Config | None = None, **prov_kw):
    cfg = cfg or Config()
    cfg.workdir = cfg.workdir or "workdir"
    ncfg = NLUConfig(enabled=True, provider="openai_compat", model="mock-1")
    prov = FakeProvider(ncfg, **prov_kw)
    planner = AIPlanner(cfg, ncfg, provider=prov)
    return planner, prov


# ------------------------------------------------------------------ AI mode
def test_ai_mode_mission_example_full_mapping(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg)
    outcome = asyncio.run(planner.plan(
        "I want Python data beginner to advanced."))
    asyncio.run(planner.close())

    assert outcome.mode == "ai"
    assert outcome.ai_confidence == pytest.approx(0.92)
    assert outcome.fallback_reason == ""
    assert outcome.plan is not None
    plan = outcome.plan
    meta = plan.planner_meta
    assert meta["mode"] == "ai"
    assert meta["provider"] == "openai_compat"
    assert meta["model"] == "mock-1"
    assert meta["llm_assisted"] is True
    assert meta["nlu_schema_version"] == "1"
    assert meta["fallback_reason"] == ""
    # the mission's expected understanding
    assert plan.topic == "Python programming"
    assert plan.difficulty_levels == ["beginner", "intermediate", "advanced"]
    assert len(plan.subtopics) == 12
    assert plan.record_types == ["explanation", "code", "coding_qa", "qa"]
    assert plan.purpose == "AI training"
    assert plan.quality_profile == "strict"          # high -> strict
    assert plan.language == "python"
    # evidence: fields are marked as coming from the AI
    assert plan.field_evidence["difficulty"]["source"] == \
        "ai:openai_compat/mock-1"
    # mechanics stay deterministic: queries were regenerated for the topic
    assert any(s.get("queries") for s in plan.subtopic_details)
    # assumption disclosure
    assert any(a.get("field") == "ai_assumption" for a in plan.assumptions)


def test_ai_mode_prompt_carries_the_instruction(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, prov = _make(cfg)
    asyncio.run(planner.plan("Create a Rust dataset"))
    asyncio.run(planner.close())
    assert prov.calls, "provider must be called"
    assert "Create a Rust dataset" in prov.calls[0]["user"]
    assert "JSON" in prov.calls[0]["system"]


def test_ai_mode_with_spelling_errors_still_maps(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg)
    outcome = asyncio.run(planner.plan(
        "I want a pyton dataset for beginers"))
    asyncio.run(planner.close())
    assert outcome.mode == "ai"
    assert outcome.plan.topic == "Python programming"


# ------------------------------------------------------------ guarded gates
def test_provider_failure_falls_back_with_recorded_reason(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, ok=False, error="HTTP 503", error_kind="transient")
    outcome = asyncio.run(planner.plan(
        "I want Python data beginner to advanced."))
    asyncio.run(planner.close())

    assert outcome.mode == "deterministic"
    assert "503" in outcome.fallback_reason
    meta = outcome.plan.planner_meta
    assert meta["mode"] == "deterministic"
    assert meta["fallback_reason"] == outcome.fallback_reason
    assert meta["ai_provider_configured"] == "openai_compat"
    assert meta["ai_model_configured"] == "mock-1"
    assert meta["llm_assisted"] is False
    assert any("deterministic planner used" in n for n in
               outcome.plan.notes)


def test_invalid_json_never_reaches_engine(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text="totally not json {{{{")
    outcome = asyncio.run(planner.plan("Create a Rust dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "deterministic"
    assert "unparseable model response" in outcome.fallback_reason
    assert outcome.validation_errors


def test_schema_violation_never_reaches_engine(tmp_path):
    bad = json.loads(MISSION_JSON)
    bad["confidence"] = 5.0
    bad["domain"] = "cookery"
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text=json.dumps(bad))
    outcome = asyncio.run(planner.plan("Create a Rust dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "deterministic"
    assert "schema validation" in outcome.fallback_reason


def test_low_confidence_falls_back_with_recorded_reason(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text=LOW_CONF_JSON)
    outcome = asyncio.run(planner.plan("Create a dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "deterministic"
    assert "below" in outcome.fallback_reason
    assert "0.20" in outcome.fallback_reason or "0.2" in \
        outcome.fallback_reason


def test_clarification_returns_question_and_no_plan(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text=CLARIFY_JSON)
    outcome = asyncio.run(planner.plan("make me a dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "clarified"
    assert outcome.plan is None
    assert outcome.clarification_question == \
        "Which subject should the dataset cover?"


def test_clarification_flag_without_topic_but_no_question_still_asks(tmp_path):
    vague = json.loads(CLARIFY_JSON)
    vague["clarification_question"] = ""
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text=json.dumps(vague))
    outcome = asyncio.run(planner.plan("make me a dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "clarified"
    assert outcome.clarification_question     # default question substituted


def test_no_topic_and_no_clarification_falls_back(tmp_path):
    """A topic-less response is caught by the schema gate (defensive
    planner branch kept behind it) and recorded as a fallback."""
    weird = json.loads(MISSION_JSON)
    weird["topic"] = ""
    cfg = Config()
    cfg.workdir = str(tmp_path)
    planner, _ = _make(cfg, text=json.dumps(weird))
    outcome = asyncio.run(planner.plan("Create a Rust dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "deterministic"
    assert ("no topic" in outcome.fallback_reason
            or "schema validation" in outcome.fallback_reason)
    assert outcome.validation_errors


# -------------------------------------------------------------------- cache
def test_cache_hit_skips_provider_and_marks_outcome(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    ncfg = NLUConfig(enabled=True, provider="openai_compat", model="mock-1")
    prov = FakeProvider(ncfg)
    planner = AIPlanner(cfg, ncfg, provider=prov)
    first = asyncio.run(planner.plan("I want Python data beginner to "
                                     "advanced."))
    second = asyncio.run(planner.plan("I want Python data beginner to "
                                      "advanced."))
    asyncio.run(planner.close())
    assert len(prov.calls) == 1
    assert first.cached is False
    assert second.cached is True
    assert second.mode == "ai"
    assert second.plan.planner_meta["ai_cached"] is True


def test_cache_disabled_calls_provider_every_time(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    ncfg = NLUConfig(enabled=True, provider="openai_compat", model="mock-1",
                     cache=False)
    prov = FakeProvider(ncfg)
    planner = AIPlanner(cfg, ncfg, provider=prov)
    asyncio.run(planner.plan("same instruction"))
    asyncio.run(planner.plan("same instruction"))
    asyncio.run(planner.close())
    assert len(prov.calls) == 2


# ------------------------------------------------------------ build_plan_auto
def test_build_plan_auto_disabled_config_is_honest_offline(tmp_path):
    """No AI configured -> the LOCAL layered NLU runs and says so.

    Updated with intent when the offline default became ``local_nlu``: the
    request must be understood without an API key, and the plan must never
    claim that a language model did the understanding.
    """
    cfg = Config()
    cfg.workdir = str(tmp_path)
    assert cfg.ai.enabled is False
    plan, outcome = asyncio.run(build_plan_auto(
        "I want Python data beginner to advanced.", cfg))
    assert outcome.mode == "local_nlu"
    assert "not enabled" in outcome.fallback_reason
    assert plan.planner_meta["mode"] == "local_nlu"
    assert plan.planner_meta["llm_used"] is False
    assert plan.planner_meta["provider"] == "local"
    assert "ontology-" in plan.planner_meta["model"]
    assert plan.planner_meta["fallback_reason"] == outcome.fallback_reason
    # the mission's expected understanding, without any model call
    assert plan.topic == "Python programming"
    assert plan.language == "python"
    assert plan.difficulty_levels == ["beginner", "intermediate", "advanced"]
    # the layers that ran are recorded, and fastText is disclosed honestly
    layers = " ".join(plan.planner_meta["layers_used"])
    assert "L1:langid" in layers and "L4:slots" in layers


def test_build_plan_auto_deterministic_mode_never_calls_ai(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    cfg.ai.enabled = True
    cfg.ai.model = "mock-1"
    cfg.planner_mode = "deterministic"
    plan, outcome = asyncio.run(build_plan_auto(
        "Create a Rust dataset", cfg))
    assert outcome.mode == "deterministic"
    assert "planner_mode=deterministic" in outcome.fallback_reason
    assert plan.planner_meta["llm_assisted"] is False


def test_build_plan_auto_ai_mode_uses_model(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    cfg.ai.enabled = True
    cfg.ai.model = "mock-1"
    cfg.planner_mode = "ai"
    ncfg = NLUConfig(enabled=True, provider="openai_compat", model="mock-1")
    plan, outcome = asyncio.run(build_plan_auto(
        "I want Python data beginner to advanced.", cfg,
        provider=FakeProvider(ncfg)))
    assert outcome.mode == "ai"
    assert plan.planner_meta["mode"] == "ai"
    assert plan.topic == "Python programming"


def test_build_plan_auto_ai_mode_fails_recorded_fallback(tmp_path):
    """planner_mode=ai with an unreachable provider still yields a plan —
    the deterministic one, with the reason recorded (honest fallback)."""
    cfg = Config()
    cfg.workdir = str(tmp_path)
    cfg.ai.enabled = True
    cfg.ai.model = "mock-1"
    cfg.planner_mode = "ai"
    cfg.ai.base_url = "http://127.0.0.1:9"   # nothing listens here
    cfg.ai.timeout_seconds = 0.2
    cfg.ai.max_retries = 0
    plan, outcome = asyncio.run(build_plan_auto(
        "Create a Rust dataset", cfg))
    assert outcome.mode == "deterministic"
    assert outcome.fallback_reason
    assert plan.planner_meta["mode"] == "deterministic"


def test_orchestrator_raises_clarification_with_question(tmp_path):
    """The engine never guesses: clarification aborts with the question."""
    from datafactory.agent.orchestrator import Orchestrator

    cfg = Config()
    cfg.workdir = str(tmp_path)
    cfg.target_size = "1 MB"
    orch = Orchestrator(cfg, "make me a dataset")
    # inject the AI planner path: monkeypatch build_plan_auto

    # the orchestrator imports build_plan_auto lazily inside run(); patch
    # the nlu.planner module attribute it will import
    import datafactory.agent.nlu.planner as nlu_planner_mod

    async def fake_auto(instruction, cfg2):
        return None, NLUOutcome(mode="clarified",
                                clarification_question="Which subject?")

    original = nlu_planner_mod.build_plan_auto
    nlu_planner_mod.build_plan_auto = fake_auto
    try:
        with pytest.raises(PlanningClarificationNeeded) as exc:
            asyncio.run(orch.run())
    finally:
        nlu_planner_mod.build_plan_auto = original
    assert exc.value.question == "Which subject?"


def test_planner_mode_description_states_the_truth():
    cfg = Config()
    desc = planner_mode_description(cfg)
    # offline default: local NLU, and the text must not imply an LLM ran
    assert "local layered NLU" in desc
    assert "no LLM" in desc or "enable ai.enabled" in desc
    cfg.ai.enabled = True
    cfg.ai.model = "qwen2.5:14b"
    assert "qwen2.5:14b" in planner_mode_description(cfg)
    cfg.planner_mode = "deterministic"
    assert "disabled by --planner" in planner_mode_description(cfg)
