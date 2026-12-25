"""Natural-language planner tests (mission §1 examples + §8A gates).

Every mission example must parse into the correct structured plan without
any LLM, network API or model download — the deterministic planner is the
default and must always work offline.
"""

from __future__ import annotations

import json

import pytest

from datafactory.agent.plan_schema import (PLAN_VERSION, validate_structured_plan)
from datafactory.agent.planner import (TAXONOMY_VERSION, TOPIC_TAXONOMIES,
                                       Plan, build_plan, generate_subtopic_queries,
                                       parse_instruction)
from datafactory.config import Config


# ------------------------------------------------- the four mission examples
def test_example_i_want_a_python_dataset():
    p = parse_instruction("I want a Python dataset.")
    assert p.dataset_type == "programming"
    assert p.language == "python"
    assert p.programming_language == "python"
    assert p.topic.strip().lower() == "python"
    assert p.intent == "create_dataset"
    # first-person phrasing never leaks into the topic
    assert "want" not in p.topic.lower()
    assert p.structured()["plan_version"] == PLAN_VERSION


def test_example_advanced_cpp_dataset():
    p = parse_instruction("Create an advanced C++ programming dataset.")
    assert p.dataset_type == "programming"
    assert p.language == "c++"
    assert p.difficulty == "advanced"
    assert p.difficulty_levels == ["advanced"]
    assert (p.field_evidence["difficulty"]["value"] == ["advanced"]
            and p.field_evidence["difficulty"]["confidence"] >= 0.8), \
        "difficulty needs evidence"


def test_example_indian_gk_for_ai_training():
    p = parse_instruction("Collect Indian general knowledge for AI training.")
    assert p.dataset_type == "gk"
    assert p.region == "IN"
    assert p.purpose == "AI training"
    assert p.topic.strip().lower() == "indian general knowledge"
    assert any(s.startswith("indian") for s in p.subtopics)


def test_example_rust_beginner_to_expert_qa():
    p = parse_instruction(
        "Build a beginner-to-expert Rust dataset with coding questions "
        "and answers.")
    assert p.dataset_type == "programming"      # stays a Rust dataset
    assert p.language == "rust"
    # "beginner-to-expert" expands to the full ordered range
    assert p.difficulty_levels == ["beginner", "intermediate", "advanced",
                                   "expert"]
    # coding questions and answers => coding_qa record types
    assert "coding_qa" in p.record_types
    assert "qa" in p.record_types


def test_example_hindi_request_still_infers_python():
    p = parse_instruction("मुझे पायथन प्रोग्रामिंग डेटासेट चाहिए")
    assert p.dataset_type == "programming"
    assert p.language == "python"
    assert p.instruction_language == "hi"
    assert p.programming_language == "python"
    assert "python" in p.topic.lower()
    # the original request is preserved verbatim
    assert p.instruction == "मुझे पायथन प्रोग्रामिंग डेटासेट चाहिए"
    assert p.normalized_request != p.instruction


# ------------------------------------------------------- structured contract
@pytest.mark.parametrize("instruction", [
    "I want a Python dataset.",
    "Create an advanced C++ programming dataset.",
    "Collect Indian general knowledge for AI training.",
    "Build a beginner-to-expert Rust dataset with coding questions and "
    "answers.",
    "मुझे पायथन प्रोग्रामिंग डेटासेट चाहिए",
])
def test_structured_plan_validates_for_all_examples(instruction):
    sp = parse_instruction(instruction, Config()).structured()
    assert validate_structured_plan(sp) == []
    # required §1B fields present
    for key in ("plan_version", "original_request", "normalized_request",
                "intent", "topic", "domain", "subtopics",
                "programming_language", "difficulty", "region", "purpose",
                "record_types", "requested_formats", "providers",
                "ambiguities", "assumptions", "planner"):
        assert key in sp, f"missing structured-plan field {key}"
    planner = sp["planner"]
    assert planner["mode"] == "deterministic"
    assert planner["taxonomy_version"] == TAXONOMY_VERSION
    assert 0.0 <= planner["confidence"] <= 1.0
    assert planner["llm_assisted"] is False


def test_structured_plan_subtopics_have_budgets_and_queries():
    sp = parse_instruction("Create a Python programming dataset",
                           Config()).structured()
    assert sp["subtopics"]
    for s in sp["subtopics"]:
        assert s["parent"] == sp["topic"]
        assert s["budget"]["bytes"] and s["budget"]["bytes"] > 0
        assert s["queries"], f"subtopic {s['name']!r} has no queries"
        assert len(s["queries"]) >= 3


def test_plan_schema_validator_rejects_broken_plans():
    sp = {"plan_version": PLAN_VERSION}
    errors = validate_structured_plan(sp)
    assert any("missing required field" in e for e in errors)
    assert any("no providers" in e for e in errors)
    bad = parse_instruction("Create a Python dataset", Config()).structured()
    bad["intent"] = "take_over_the_world"
    assert any("intent" in e for e in validate_structured_plan(bad))
    bad2 = parse_instruction("Create a Python dataset", Config()).structured()
    bad2["difficulty"] = ["wizard"]
    assert any("difficulty" in e for e in validate_structured_plan(bad2))
    bad3 = parse_instruction("Create a Python dataset", Config()).structured()
    bad3["requested_formats"] = ["xlsx"]
    assert any("format" in e for e in validate_structured_plan(bad3))


def test_plan_migration_upgrades_old_plans():
    from datafactory.agent.plan_schema import migrate_structured_plan
    old = {"topic": "Python programming", "dataset_type": "programming"}
    migrated = migrate_structured_plan(old)
    assert migrated["plan_version"] == PLAN_VERSION
    assert migrated["intent"] == "create_dataset"
    assert validate_structured_plan(migrated) == []
    assert migrate_structured_plan("junk") == "junk"


# ------------------------------------------------------------- field details
def test_difficulty_range_variants():
    for phrase in ("beginner-to-expert", "beginner to expert",
                   "beginner through advanced", "from beginner to advanced",
                   "beginner-expert"):
        p = parse_instruction(f"Create a {phrase} Java dataset", Config())
        assert p.difficulty_levels, f"no difficulty for {phrase!r}"
        assert p.difficulty_levels[0] == "beginner"
        assert p.difficulty_levels[-1] in ("advanced", "expert")


def test_explicit_difficulty_list_and_config_default():
    p = parse_instruction("Create a dataset with difficulty: beginner, "
                          "advanced", Config())
    assert p.difficulty_levels == ["beginner", "advanced"]
    # config difficulty wins when the instruction names none
    p2 = build_plan("Create a Python dataset",
                    Config(difficulty="intermediate"))
    assert p2.difficulty == "intermediate"
    assert p2.difficulty_levels == ["intermediate"]


def test_formats_and_audience_extraction():
    p = parse_instruction("Create a Python dataset in jsonl and csv for "
                          "beginners", Config())
    assert p.export_formats == ["jsonl", "csv"]
    assert p.audience == "beginners"


def test_constraints_preserved():
    p = parse_instruction("Create a Python dataset without marketing pages",
                          Config())
    assert any("marketing" in c for c in p.constraints)


def test_multiple_languages_noted_not_dropped():
    p = parse_instruction("Create a Python and Rust dataset", Config())
    langs = set()
    lm = None
    from datafactory.agent.planner import _LANG_RE
    langs = {m.group(0).lower() for m in _LANG_RE.finditer(p.instruction)}
    assert {"python", "rust"} <= langs
    assert any("multiple programming languages" in n for n in p.notes)


def test_aliases_and_abbreviations():
    # abbreviations canonicalize to the same language identity
    assert parse_instruction("Create a cpp dataset").language == "c++"
    assert parse_instruction("Create a C++ dataset").language == "c++"
    assert parse_instruction("Create a gk dataset").dataset_type == "gk"
    assert parse_instruction("Make a JS dataset").language == "javascript"
    assert parse_instruction("Make a TS dataset").language == "typescript"


def test_no_region_or_size_is_ever_invented():
    p = parse_instruction("Create a Python dataset", Config())
    assert p.region == ""           # no India/US invented
    assert p.structured()["region"] is None
    # but the default target size is a *disclosed assumption*
    assert any(a["field"] == "target_size" for a in p.assumptions)


def test_ambiguity_for_topicless_request():
    p = parse_instruction("make me something", Config())
    codes = {a["code"] for a in p.ambiguities}
    assert "missing_topic" in codes
    high = [a for a in p.ambiguities if a.get("impact") == "high"]
    assert high and all(a.get("suggestion") for a in high)


# ----------------------------------------------------------- query diversity
def test_queries_are_diverse_and_deterministic():
    q1 = generate_subtopic_queries("functions and modules", "programming",
                                   "python", ["beginner"])
    q2 = generate_subtopic_queries("functions and modules", "programming",
                                   "python", ["beginner"])
    assert q1 == q2, "query generation must be deterministic"
    assert len(q1) >= 3
    assert len(set(q1)) == len(q1), "queries must be deduplicated"
    assert not any("create a python dataset" in q.lower() for q in q1), \
        "never search the literal user sentence"
    # different subtopics yield different query sets
    other = generate_subtopic_queries("classes and OOP", "programming",
                                      "python", ["beginner"])
    assert set(q1) != set(other)
    # difficulty appears where relevant
    assert any("beginner" in q for q in q1)


def test_gk_queries_use_region():
    q = generate_subtopic_queries("indian history", "gk", "", [], "IN")
    assert any("indian history" in s.lower() for s in q)


def test_every_subtopic_gets_queries_in_full_plan():
    p = build_plan("Create a Python programming dataset", Config())
    assert p.subtopic_details
    for s in p.subtopic_details:
        assert s["queries"], s["name"]
        assert s["parent"] == p.topic
        assert s["budget"]["bytes"] == p.subtopic_budgets[s["name"]]


def test_planner_output_roundtrips():
    p = build_plan("Build a beginner-to-expert Rust dataset with coding "
                   "questions and answers", Config())
    d = p.to_dict()
    p2 = Plan.from_dict(d)
    assert p2.difficulty_levels == p.difficulty_levels
    assert p2.record_types == p.record_types
    assert p2.instruction_language == p.instruction_language
    assert json.dumps(p2.to_dict(), sort_keys=True) == json.dumps(d,
                                                                  sort_keys=True)


def test_taxonomy_is_hierarchical_and_versioned():
    assert TAXONOMY_VERSION
    subs = TOPIC_TAXONOMIES["python"]
    assert len(subs) >= 8
    sp = build_plan("Create a Python programming dataset",
                    Config()).structured()
    for s in sp["subtopics"]:
        assert s["parent"] == sp["topic"], "hierarchy parent must be set"


def test_plan_queries_reach_search_providers():
    p = build_plan("Create a Python programming dataset", Config())
    web = next(x for x in p.providers if x.name == "web")
    assert web.options.get("queries"), "web provider must receive the query plan"
    assert all(isinstance(q, str) for q in web.options["queries"])
