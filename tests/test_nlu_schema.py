"""The NLU JSON contract: tolerant extraction, strict validation.

The AI model output is *untrusted input*: extract_json recovers the object
from prose/fences, validate_nlu_json enforces the contract and raises with
every violation.  Invalid plans never reach the execution engine.
"""

from __future__ import annotations

import pytest

from datafactory.agent.nlu.schema import (
    NLU_JSON_SCHEMA,
    NLU_SCHEMA_VERSION,
    NLUSchemaError,
    extract_json,
    record_types_for,
    validate_nlu_json,
)


# ---------------------------------------------------------------- extraction
def test_extract_plain_object():
    assert extract_json('{"topic": "x"}') == {"topic": "x"}


def test_extract_markdown_fenced():
    text = "Here is the JSON:\n```json\n{\"topic\": \"y\"}\n```\nDone."
    assert extract_json(text) == {"topic": "y"}


def test_extract_surrounded_by_prose():
    text = 'Sure! {"topic": "z", "nested": {"a": [1, 2]}} hope that helps'
    obj = extract_json(text)
    assert obj["topic"] == "z"
    assert obj["nested"] == {"a": [1, 2]}


def test_extract_braces_inside_strings_do_not_confuse_the_scan():
    text = '{"topic": "use { and } carefully", "n": 1} trailing'
    assert extract_json(text) == {"topic": "use { and } carefully", "n": 1}


def test_extract_rejects_garbage():
    for bad in ("", "   ", "no object here", '{"unterminated": ', "{not json"):
        with pytest.raises(ValueError):
            extract_json(bad)


def test_extract_rejects_non_object_json():
    with pytest.raises(ValueError):
        extract_json("[1, 2, 3]")


# --------------------------------------------------------------- validation
def _valid(**overrides):
    """A contract-complete document (the shape the prompt asks the model
    to return); tests override single fields to probe validation."""
    base = {
        "topic": "Python programming", "domain": "programming",
        "programming_language": "python",
        "difficulty": ["beginner", "intermediate", "advanced"],
        "subtopics": ["Fundamentals and syntax", "Data types",
                      "Control flow", "Functions"],
        "content_types": ["explanations", "coding_examples"],
        "purpose": "AI training", "audience": "", "region": "",
        "natural_languages": ["en"], "requested_formats": [],
        "target_size": "", "quality_profile": "balanced",
        "confidence": 0.9, "needs_clarification": False,
        "clarification_question": "", "assumptions": [],
    }
    base.update(overrides)
    return base


def test_schema_contract_is_self_describing():
    assert NLU_SCHEMA_VERSION == "1"
    required = {"topic", "domain", "programming_language", "difficulty",
                "subtopics", "content_types", "purpose", "audience", "region",
                "natural_languages", "requested_formats", "target_size",
                "quality_profile", "confidence", "needs_clarification",
                "clarification_question", "assumptions"}
    assert required.issubset(set(NLU_JSON_SCHEMA))


def test_valid_document_passes():
    out = validate_nlu_json(_valid())
    assert out["topic"] == "Python programming"
    assert out["difficulty"] == ["beginner", "intermediate", "advanced"]
    assert out["confidence"] >= 0.0


def test_missing_topic_without_clarification_flag_is_an_error():
    with pytest.raises(NLUSchemaError, match="topic is required"):
        validate_nlu_json(_valid(topic=""))


def test_topic_with_clarification_is_accepted():
    out = validate_nlu_json(_valid(topic="", needs_clarification=True,
                                   clarification_question="Which subject?"))
    assert out["needs_clarification"] is True
    assert out["clarification_question"] == "Which subject?"


def test_difficulty_range_string_is_expanded():
    out = validate_nlu_json(_valid(difficulty=["beginner_to_advanced"]))
    assert out["difficulty"] == ["beginner", "intermediate", "advanced"]


def test_difficulty_reversed_range_is_ordered():
    out = validate_nlu_json(_valid(difficulty=["expert_to_beginner"]))
    assert out["difficulty"] == ["beginner", "intermediate", "advanced",
                                 "expert"]


def test_unknown_values_are_recorded_as_errors():
    bad = _valid(difficulty=["godlike"], content_types=["recipes"],
                 natural_languages=["h-i"], domain="cookery",
                 quality_profile="extreme", confidence=1.7,
                 requested_formats=["xlsx"])
    with pytest.raises(NLUSchemaError) as exc:
        validate_nlu_json(bad)
    msg = str(exc.value)
    for fragment in ("godlike", "recipes", "h-i", "cookery", "extreme",
                     "confidence", "xlsx"):
        assert fragment in msg


def test_type_violations_are_errors():
    with pytest.raises(NLUSchemaError):
        validate_nlu_json(_valid(topic=42, subtopics="not-a-list",
                                 needs_clarification="yes",
                                 confidence="high"))


def test_subtopics_are_deduplicated_capped_and_trimmed():
    subs = [f"topic {i}" for i in range(30)] + ["topic 0"]
    subs.insert(3, "x" * 200)
    out = validate_nlu_json(_valid(subtopics=subs))
    assert len(out["subtopics"]) == 20
    assert all(len(s) <= 80 for s in out["subtopics"])
    lowered = [s.lower() for s in out["subtopics"]]
    assert len(lowered) == len(set(lowered))


def test_assumptions_are_capped():
    out = validate_nlu_json(_valid(assumptions=[f"a{i}" for i in range(20)]))
    assert len(out["assumptions"]) == 10


def test_hindi_natural_language_codes_accepted():
    out = validate_nlu_json(_valid(natural_languages=["hi", "en"]))
    assert out["natural_languages"] == ["hi", "en"]


def test_quality_profile_low_balanced_high_maps():
    assert validate_nlu_json(_valid(quality_profile="high"))[
        "quality_profile"] == "high"
    assert validate_nlu_json(_valid(quality_profile="low"))[
        "quality_profile"] == "low"


# ------------------------------------------------------------------- mapping
def test_record_types_for_mission_example():
    rts = record_types_for(["explanations", "coding_examples",
                            "coding_questions", "answers", "exercises"])
    assert rts == ["explanation", "code", "coding_qa", "qa"]


def test_record_types_for_gk():
    assert record_types_for(["facts", "questions", "answers"]) == \
        ["gk", "qa"]


def test_record_types_for_unknown_is_empty():
    assert record_types_for(["recipes"]) == []
    assert record_types_for([]) == []
