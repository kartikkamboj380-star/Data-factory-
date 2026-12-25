"""The NLU evaluation corpus: 112 diverse instructions.

Measures *intent* accuracy (dataset type / language / difficulty — the
three fields that drive collection) and *field-level* accuracy across
English, Hindi (Devanagari), romanized Hinglish, spelling variants and
ambiguous requests.

Honesty note: with no reachable LLM in this environment the eval runs on
the deterministic understanding layer — which is exactly the recorded
fallback path the engine takes when the AI planner is unavailable.  The
AI mapping layer is evaluated separately with a scripted provider
(``test_ai_mapping_layer_on_representative_cases``); that test measures
the plan-mapping code, NOT a real model.  ``benchmarks/bench_nlu.py``
writes the same metrics to ``benchmarks/results/nlu-corpus.json``.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from datafactory.agent.nlu.planner import AIPlanner
from datafactory.agent.nlu.providers import NLUConfig, NLUProvider, ProviderResult
from datafactory.agent.planner import parse_instruction
from datafactory.config import Config

# ---------------------------------------------------------------------------
# corpus: (instruction, expected-fields-subset)
# ---------------------------------------------------------------------------

BI_TO_ADV = ("beginner", "intermediate", "advanced")
B_TO_E = ("beginner", "intermediate", "advanced", "expert")

CORPUS: list[tuple[str, dict]] = [
    # ---------------------------------------------- English programming (26)
    ("I want Python data beginner to advanced.",
     {"topic_has": "python", "lang": "python", "diff": BI_TO_ADV,
      "dt": "programming"}),
    ("Create a 10 MB Python dataset with coding questions and answers",
     {"lang": "python", "dt": "programming", "size": "10 MB",
      "rt_contains": ("coding_qa", "qa")}),
    ("Create a Python programming dataset for AI training",
     {"lang": "python", "dt": "programming", "pur": "AI training"}),
    ("I need a 500MB Java dataset for interview preparation",
     {"lang": "java", "dt": "programming", "size": "500 MB",
      "aud": "interview preparation"}),
    (("Build a 2 GB C++ dataset with detailed solutions for advanced "
      "programmers"),
     {"lang": "c++", "dt": "programming", "size": "2 GB",
      "diff": ("advanced",)}),
    ("Create a JavaScript dataset with tutorials and examples",
     {"lang": "javascript", "rt_contains": ("tutorial", "code")}),
    ("Generate a 5 MB Go dataset for AI training",
     {"lang": "golang", "dt": "programming", "size": "5 MB",
      "pur": "AI training"}),
    ("I want a Rust dataset with coding problems and detailed solutions",
     {"lang": "rust", "dt": "programming",
      "rt_contains": ("coding_qa", "qa", "explanation", "code")}),
    (("Create a TypeScript dataset with documentation and examples "
      "for developers"),
     {"lang": "typescript", "aud": "developers"}),
    ("Create a C sharp dataset for beginners with exercises",
     {"lang": "c#", "dt": "programming", "aud": "beginners"}),
    ("I need a golang dataset covering basics to advanced",
     {"lang": "golang", "diff": BI_TO_ADV}),
    ("Create a SQL dataset with mcq questions",
     {"lang": "sql", "rt_contains": ("mcq",)}),
    ("Create a Ruby dataset for beginners with examples",
     {"lang": "ruby", "aud": "beginners"}),
    ("A PHP dataset with documentation and code examples",
     {"lang": "php", "rt_contains": ("document", "code")}),
    ("Kotlin dataset with coding tasks for students",
     {"lang": "kotlin", "aud": "students"}),
    ("Create a Swift programming dataset for AI training",
     {"lang": "swift", "dt": "programming", "pur": "AI training"}),
    ("I want an R dataset for statistics with questions and answers",
     {"lang": "r", "dt": "math_science", "rt_contains": ("qa",)}),
    ("Build a Scala dataset covering beginner through expert",
     {"lang": "scala", "diff": B_TO_E}),
    (("Create a machine learning dataset covering fundamentals to "
      "expert level"),
     {"topic_has": "machine learning", "diff": B_TO_E,
      "dt": "educational"}),
    ("Create a highly advanced C++ programming dataset.",
     {"lang": "c++", "diff": ("advanced",), "dt": "programming"}),
    ("Python dataset in hindi for beginners",
     {"lang": "python", "langs_contains": ("hi",), "aud": "beginners"}),
    ("Create a React dataset with tutorials and questions",
     {"lang": "react", "dt": "educational"}),
    ("I want a Django web development dataset with examples",
     {"lang": "django", "dt": "programming"}),
    ("c plus plus dataset from beginner to expert",
     {"lang": "c++", "diff": B_TO_E}),
    ("Create a 20 GB Python dataset for fine-tuning",
     {"lang": "python", "size": "20 GB", "pur": "AI training"}),
    (("Collect Python tutorials, examples, documentation and real-world "
      "coding tasks"),
     {"lang": "python",
      "rt_contains": ("tutorial", "code", "document", "coding_qa")}),



    # ------------------------------------------------ difficulty variants (16)
    ("Create a Python dataset for novice programmers",
     {"lang": "python", "diff": ("beginner",)}),
    ("A Java dataset covering the fundamentals",
     {"lang": "java", "diff": ("beginner",)}),
    ("Rust dataset with basics to expert level content",
     {"lang": "rust", "diff": B_TO_E}),
    ("Create an intermediate Python dataset",
     {"lang": "python", "diff": ("intermediate",)}),
    ("advanced java dataset with coding questions",
     {"lang": "java", "diff": ("advanced",), "rt_contains": ("coding_qa",)}),
    ("expert level C++ dataset",
     {"lang": "c++", "diff": ("expert",)}),
    ("python dataset beginner to intermediate",
     {"lang": "python", "diff": ("beginner", "intermediate")}),
    ("python dataset intermediate to advanced",
     {"lang": "python", "diff": ("intermediate", "advanced")}),
    ("python dataset fundamentals to advanced",
     {"lang": "python", "diff": ("beginner", "intermediate", "advanced")}),
    ("difficulty: beginner, intermediate python dataset",
     {"lang": "python", "diff": ("beginner", "intermediate")}),
    ("Create a beginner difficulty Rust dataset",
     {"lang": "rust", "diff": ("beginner",)}),
    ("Java dataset for beginners then advanced topics",
     {"lang": "java", "diff": BI_TO_ADV}),
    ("I want a basic python dataset",
     {"lang": "python", "diff": ("beginner",)}),
    ("An advanced dataset about go programming",
     {"lang": "golang", "diff": ("advanced",), "dt": "programming"}),
    ("novice to advanced rust programming dataset",
     {"lang": "rust", "diff": BI_TO_ADV}),
    ("Create an expert Rust dataset for systems programming",
     {"lang": "rust", "diff": ("expert",), "dt": "programming"}),

    # ------------------------------------------------- content types (14)
    ("Create a dataset of programming questions and answers",
     {"rt_contains": ("coding_qa", "qa"), "dt": "programming"}),
    ("python coding exercises with solutions",
     {"lang": "python", "rt_contains": ("coding_qa", "explanation"),
      "dt": "programming"}),
    ("Create a dataset with faq entries about python",
     {"lang": "python", "rt_contains": ("qa",)}),
    ("Java tutorials dataset",
     {"lang": "java", "rt_contains": ("tutorial",), "dt": "educational"}),
    ("documentation dataset for django",
     {"lang": "django", "dt": "technical_docs"}),
    ("Create a python dataset of code snippets",
     {"lang": "python", "rt_contains": ("code",), "dt": "programming"}),
    ("world history dataset with summaries",
     {"dt": "history", "rt_contains": ("summary",)}),
    ("trivia questions dataset",
     {"dt": "gk", "rt_contains": ("qa",)}),
    ("multiple choice questions about python",
     {"lang": "python", "rt_contains": ("mcq",)}),
    ("Create a general knowledge facts dataset",
     {"dt": "gk", "rt_contains": ("gk",)}),
    ("python explanations dataset for teaching",
     {"lang": "python", "rt_contains": ("explanation",)}),
    ("interview questions and answers for java",
     {"lang": "java", "rt_contains": ("qa",)}),
    ("Create a conversational dialog dataset",
     {"dt": "conversational"}),
    ("step by step reasoning problems dataset",
     {"dt": "reasoning"}),

    # ------------------------------------------- GK / geography / India (15)
    ("I need Indian general knowledge for AI training.",
     {"dt": "gk", "region": "IN", "pur": "AI training"}),
    ("Create an Indian history dataset with facts and quizzes for kids",
     {"dt": "history", "region": "IN", "aud": "kids",
      "rt_contains": ("gk", "qa")}),
    ("world geography dataset with questions and answers",
     {"dt": "qa", "topic_has": "geography"}),
    ("I need indian polity and constitution dataset for exam preparation",
     {"dt": "history", "region": "IN", "aud": "exam preparation"}),
    ("world war 2 history dataset with summaries",
     {"dt": "history", "rt_contains": ("summary",)}),
    ("Create a 1GB dataset of Hindi and English stories",
     {"size": "1 GB", "langs_contains": ("hi", "en")}),
    ("Create a dataset with 500MB of Spanish vocabulary",
     {"size": "500 MB", "langs_contains": ("es",)}),
    ("ancient india history dataset",
     {"dt": "history", "region": "IN"}),
    ("Indian constitution articles dataset with explanations",
     {"dt": "history", "region": "IN"}),
    ("bharat ka itihas dataset banao",
     {"dt": "history", "region": "IN", "il": "hi"}),
    ("world geography mcq dataset for students 50 MB",
     {"rt_contains": ("mcq",), "aud": "students", "size": "50 MB"}),
    ("Create a math dataset with algebra questions for students",
     {"dt": "math_science", "aud": "students"}),
    ("physics questions and answers dataset",
     {"dt": "math_science", "rt_contains": ("qa",)}),
    ("I want a dataset of hindi stories for reading practice",
     {"langs_contains": ("hi",)}),
    ("Create an Indian GK dataset for kids",
     {"dt": "gk", "region": "IN", "aud": "kids"}),

    # ------------------------------------------------ Hindi Devanagari (12)
    ("मुझे पायथन प्रोग्रामिंग डेटासेट चाहिए",
     {"topic_has": "python", "lang": "python", "dt": "programming",
      "il": "hi"}),
    ("हिंदी सामान्य ज्ञान प्रश्न और उत्तर डेटासेट बनाओ",
     {"dt": "gk", "il": "hi", "langs_contains": ("hi",),
      "rt_contains": ("qa",)}),
    ("भारतीय इतिहास का डेटासेट बनाइए",
     {"dt": "history", "il": "hi", "region": "IN"}),
    ("मुझे गणित के प्रश्न चाहिए बच्चों के लिए",
     {"dt": "math_science", "il": "hi", "topic_has": "math"}),
    ("पायथन कोड उदाहरण डेटासेट एआई प्रशिक्षण के लिए",
     {"lang": "python", "il": "hi", "pur": "AI training"}),
    ("मुझे जावा का डेटासेट चाहिए शुरुआत से उन्नत तक",
     {"lang": "java", "il": "hi", "diff": BI_TO_ADV}),
    ("हिंदी व्याकरण डेटासेट बनाओ",
     {"il": "hi", "topic_has": "hindi"}),
    ("भूगोल के प्रश्न उत्तर चाहिए",
     {"il": "hi", "topic_has": "geography", "rt_contains": ("qa",)}),
    ("मुझे रस्ट प्रोग्रामिंग डेटासेट चाहिए",
     {"lang": "rust", "il": "hi", "dt": "programming"}),
    ("विज्ञान के तथ्य डेटासेट बनाओ",
     {"il": "hi", "dt": "gk", "topic_has": "science"}),
    ("मुझे हिंदी कहानी का डेटासेट चाहिए",
     {"il": "hi", "langs_contains": ("hi",)}),
    ("पायथन शुरुआती डेटासेट",
     {"lang": "python", "il": "hi", "diff": ("beginner",)}),

    # ------------------------------------------------- Hinglish roman (14)
    ("mujhe python ka dataset beginner se advanced tak chahiye",
     {"lang": "python", "diff": BI_TO_ADV, "dt": "programming",
      "il": "hi"}),
    ("hindi gk ka dataset banao AI training ke liye",
     {"dt": "gk", "il": "hi", "langs_contains": ("hi",),
      "pur": "AI training"}),
    ("python ke sawal jawab chahiye beginner level ke",
     {"lang": "python", "diff": ("beginner",), "rt_contains": ("qa",),
      "il": "hi"}),
    ("mujhe hindi stories ka dataset chahiye",
     {"il": "hi", "langs_contains": ("hi",), "topic_has": "hindi"}),
    ("python ke tutorials aur examples chahiye",
     {"lang": "python", "dt": "educational", "il": "hi"}),
    ("bharat ki rajniti ka dataset banao",
     {"dt": "history", "region": "IN", "il": "hi"}),
    ("mujhe c plus plus ka dataset beginner se expert tak chahiye",
     {"lang": "c++", "diff": B_TO_E, "il": "hi"}),
    ("hindi gk questions answers dataset banao 20 mb",
     {"dt": "gk", "il": "hi", "size": "20 MB", "rt_contains": ("qa",)}),
    ("mujhe java programming ka dataset chahiye AI ke liye",
     {"lang": "java", "il": "hi", "dt": "programming"}),
    ("rust ka beginner dataset banao",
     {"lang": "rust", "diff": ("beginner",), "il": "hi"}),
    ("mujhe geography ke questions chahiye",
     {"il": "hi", "topic_has": "geography", "rt_contains": ("qa",)}),
    ("hindi vocabulary dataset chahiye mujhe",
     {"il": "hi", "langs_contains": ("hi",)}),
    ("python ka advanced dataset banao",
     {"lang": "python", "diff": ("advanced",), "il": "hi"}),
    ("indian history ke sawal jawab chahiye",
     {"dt": "history", "region": "IN", "il": "hi", "rt_contains": ("qa",)}),

    # ---------------------------------------------- spelling variants (14)
    ("Create a pyton dataset for beginers",
     {"lang": "python", "aud": "beginners", "dt": "programming"}),
    ("I want a pyhton dataset with advnaced coding questions",
     {"lang": "python", "diff": ("advanced",),
      "rt_contains": ("coding_qa", "qa")}),
    ("javascrip dataset for intermidiate devs",
     {"lang": "javascript", "diff": ("intermediate",)}),
    ("a dataset about programing in rust",
     {"lang": "rust", "dt": "programming"}),
    ("Create a javascript beginer dataset",
     {"lang": "javascript", "diff": ("beginner",)}),
    ("golan dataset for beginers",
     {"lang": "golang", "aud": "beginners"}),
    ("pyhton programing dataset",
     {"lang": "python", "dt": "programming"}),
    ("I need an advnaced dataset about java",
     {"lang": "java", "diff": ("advanced",)}),
    ("create a rust dataset for novice programers",
     {"lang": "rust", "diff": ("beginner",)}),
    ("c plus plus dataset for beginers with exmples",
     {"lang": "c++", "aud": "beginners"}),
    ("typescrip dataset with tutorials",
     {"lang": "typescript", "rt_contains": ("tutorial",)}),
    ("hindi gk qustions dataset",
     {"dt": "gk", "langs_contains": ("hi",)}),
    ("a dataset about ancient histry of india",
     {"dt": "history", "region": "IN"}),
    ("world geograpy questions dataset",
     {"topic_has": "geography", "rt_contains": ("qa",)}),

    # ------------------------------------------- ambiguous / incomplete (10)
    ("make me a dataset", {"amb": ("missing_topic",)}),
    ("make me something", {"amb": ("missing_topic",)}),
    ("I want a dataset", {"amb": ("missing_topic",)}),
    ("give me data please", {"amb": ("missing_topic",)}),
    ("Create a 10 MB dataset", {"amb": ("missing_topic",)}),
    ("something about python", {"topic_has": "python", "lang": "python"}),
    ("I want Python data", {"lang": "python", "dt": "programming"}),
    ("dataset 100 MB", {"amb": ("missing_topic",), "size": "100 MB"}),
    ("a dataset for AI training", {"pur": "AI training"}),
    ("make it good", {"amb": ("missing_topic",)}),

    # ------------------------------------------ sizes / formats / misc (11)
    ("Create a 5 KB python dataset", {"lang": "python", "size": "5 KB"}),
    ("python dataset 1.5 GB", {"lang": "python", "size": "1.5 GB"}),
    ("Create a 750 MB Java dataset", {"lang": "java", "size": "750 MB"}),
    ("Create a high quality Python dataset",
     {"lang": "python", "quality": "strict"}),
    ("Create a best quality rust dataset with verified answers",
     {"lang": "rust", "quality": "strict", "rt_contains": ("qa",)}),
    ("python dataset as jsonl and parquet",
     {"lang": "python", "formats": ("jsonl", "parquet")}),
    ("Create a 2 TB dataset about python programming",
     {"lang": "python", "size": "2 TB", "dt": "programming"}),
    ("hindi dataset for kids",
     {"langs_contains": ("hi",), "aud": "kids"}),
    ("Create a python dataset for education",
     {"lang": "python", "pur": "education"}),
    ("spanish learning dataset with exercises for students",
     {"langs_contains": ("es",), "aud": "students"}),
    ("Create a python dataset for RAG",
     {"lang": "python", "pur": "RAG"}),
]


# --------------------------------------------------------------- scoring
def _check_case(plan, expected) -> list[str]:
    """Return the list of FAILED field checks for one case."""
    failures: list[str] = []
    if "topic_has" in expected and expected["topic_has"] not in \
            plan.topic.lower():
        failures.append("topic_has")
    if "lang" in expected and plan.language != expected["lang"]:
        failures.append("lang")
    if "diff" in expected and tuple(plan.difficulty_levels) != \
            expected["diff"]:
        failures.append("diff")
    if "dt" in expected and plan.dataset_type != expected["dt"]:
        failures.append("dt")
    if "rt_contains" in expected and not set(expected["rt_contains"]) \
            .issubset(set(plan.record_types)):
        failures.append("rt_contains")
    if "aud" in expected and expected["aud"] not in (plan.audience or ""):
        failures.append("aud")
    if "pur" in expected and expected["pur"] != (plan.purpose or ""):
        failures.append("pur")
    if "quality" in expected and plan.quality_profile != expected["quality"]:
        failures.append("quality")
    if "size" in expected and plan.target_size != expected["size"]:
        failures.append("size")
    if "region" in expected and plan.region != expected["region"]:
        failures.append("region")
    if "il" in expected and plan.instruction_language != expected["il"]:
        failures.append("il")
    if "langs_contains" in expected:
        have = {x.strip() for x in (plan.languages or "").split(",") if x}
        if not set(expected["langs_contains"]).issubset(have):
            failures.append("langs_contains")
    if "formats" in expected and not set(expected["formats"]).issubset(
            set(plan.export_formats)):
        failures.append("formats")
    if "amb" in expected:
        codes = {a["code"] for a in plan.ambiguities}
        if not set(expected["amb"]).issubset(codes):
            failures.append("amb")
    return failures


INTENT_FIELDS = ("dt", "lang", "diff")


def evaluate_corpus(cfg: Config | None = None) -> dict:
    """Run the whole corpus; returns the honest metric dict."""
    cfg = cfg or Config()
    total = len(CORPUS)
    field_checks = 0
    field_hits = 0
    intent_cases = 0
    intent_hits = 0
    crashed = 0
    per_field: dict[str, list[int]] = {}
    category_results: dict[str, list[bool]] = {}
    failures: list[dict] = []

    for i, (instruction, expected) in enumerate(CORPUS):
        cat = _category(i, instruction)
        category_results.setdefault(cat, [])
        try:
            plan = parse_instruction(instruction, cfg)
        except Exception:  # noqa: BLE001 — the eval counts crashes
            crashed += 1
            category_results[cat].append(False)
            failures.append({"i": i, "instruction": instruction,
                             "error": "crashed"})
            continue
        missed = _check_case(plan, expected)
        category_results[cat].append(not missed)
        if missed:
            failures.append({"i": i, "instruction": instruction,
                             "missed": missed})
        field_checks += len(expected)
        field_hits += len(expected) - len(missed)
        for k in expected:
            per_field.setdefault(k, [0, 0])
            per_field[k][1] += 1
            if k not in missed:
                per_field[k][0] += 1
        intent_expected = [k for k in INTENT_FIELDS if k in expected]
        if intent_expected:
            intent_cases += 1
            if not [k for k in intent_expected if k in missed]:
                intent_hits += 1

    return {
        "cases": total,
        "crashed": crashed,
        "intent_cases": intent_cases,
        "intent_accuracy": round(intent_hits / max(1, intent_cases), 4),
        "field_checks": field_checks,
        "field_accuracy": round(field_hits / max(1, field_checks), 4),
        "per_field": {k: round(h / n, 4) for k, (h, n) in
                      per_field.items()},
        "per_category": {k: round(sum(v) / len(v), 4) for k, v in
                         category_results.items()},
        "failures": failures,
    }


def _category(i: int, instruction: str) -> str:
    if any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in instruction):
        return "hindi_devanagari"
    if i < 26:
        return "english_programming"
    if i < 42:
        return "difficulty_variants"
    if i < 56:
        return "content_types"
    if i < 71:
        return "gk_geography_india"
    if i < 85:
        return "hinglish_roman"
    if i < 99:
        return "spelling_variants"
    if i < 109:
        return "ambiguous_incomplete"
    return "sizes_formats_misc"


# ------------------------------------------------------------------ tests
def test_corpus_size_requirement():
    assert len(CORPUS) >= 100


def test_every_instruction_produces_a_valid_plan():
    cfg = Config()
    for instruction, _ in CORPUS:
        plan = parse_instruction(instruction, cfg)
        assert plan.planner_meta.get("mode"), instruction
        assert plan.dataset_type, instruction
        assert plan.topic is not None, instruction


def test_intent_accuracy_threshold():
    result = evaluate_corpus()
    assert result["crashed"] == 0, result["failures"]
    assert result["intent_accuracy"] >= 0.85, result
    assert result["field_accuracy"] >= 0.85, result


def test_hindi_and_hinglish_subsets_are_understood():
    """Hindi/Hinglish requests must at least be detected as such (il=hi)
    and produce a usable plan — the non-negotiable multilingual floor."""
    result = evaluate_corpus()
    for cat in ("hindi_devanagari", "hinglish_roman"):
        assert result["per_category"].get(cat, 0) >= 0.6, (cat, result)


def test_spelling_variant_intents_recovered():
    result = evaluate_corpus()
    assert result["per_category"].get("spelling_variants", 0) >= 0.8


def test_ambiguous_requests_are_flagged_not_invented():
    """Ambiguous requests must raise missing_topic — the system never
    silently invents a subject."""
    for instruction, expected in CORPUS:
        if "amb" not in expected:
            continue
        plan = parse_instruction(instruction, Config())
        codes = {a["code"] for a in plan.ambiguities}
        assert set(expected["amb"]).issubset(codes), (instruction, codes)


# ------------------------------------------- AI mapping layer (scripted)
def _nlu_json_for(instruction: str) -> str:
    """A scripted *mock* model: correct contract JSON for representative
    cases.  Measures the apply_nlu_to_plan mapping layer only — this is
    NOT a claim that a real model produced these."""
    table = {
        "I want Python data beginner to advanced.": {
            "topic": "Python programming", "domain": "programming",
            "programming_language": "python",
            "difficulty": ["beginner_to_advanced"],
            "subtopics": ["Fundamentals", "Data types", "Control flow",
                          "Functions", "OOP", "Modules", "Exceptions",
                          "Files", "Testing", "Concurrency", "Advanced",
                          "Best practices"],
            "content_types": ["explanations", "coding_examples",
                              "coding_questions", "answers", "exercises"],
            "purpose": "AI training", "natural_languages": ["en"],
            "quality_profile": "high", "confidence": 0.95,
            "needs_clarification": False, "assumptions": []},
        "I need Indian general knowledge for AI training.": {
            "topic": "Indian general knowledge", "domain": "gk",
            "programming_language": "", "difficulty": [],
            "subtopics": ["Geography", "History", "Polity", "Economy",
                          "Science", "Culture"],
            "content_types": ["facts", "questions", "answers"],
            "purpose": "AI training", "region": "IN",
            "natural_languages": ["hi", "en"], "quality_profile": "",
            "confidence": 0.9, "needs_clarification": False,
            "assumptions": []},
        "mujhe python ka dataset beginner se advanced tak chahiye": {
            "topic": "Python programming", "domain": "programming",
            "programming_language": "python",
            "difficulty": ["beginner_to_advanced"],
            "subtopics": ["Fundamentals", "OOP", "Exceptions"],
            "content_types": ["explanations"], "purpose": "",
            "natural_languages": ["en"], "quality_profile": "",
            "confidence": 0.9, "needs_clarification": False,
            "assumptions": []},
        "Create a 10 MB Rust dataset with coding problems and solutions": {
            "topic": "Rust programming", "domain": "programming",
            "programming_language": "rust", "difficulty": [],
            "subtopics": ["Ownership", "Borrowing", "Lifetimes"],
            "content_types": ["coding_questions", "answers"], "purpose": "",
            "target_size": "10 MB", "natural_languages": ["en"],
            "quality_profile": "", "confidence": 0.9,
            "needs_clarification": False, "assumptions": []},
        "make me a dataset": {
            "topic": "", "domain": "general", "programming_language": "",
            "difficulty": [], "subtopics": [], "content_types": [],
            "purpose": "", "natural_languages": [], "quality_profile": "",
            "confidence": 0.9, "needs_clarification": True,
            "clarification_question":
                "Which subject should the dataset cover?",
            "assumptions": []},
    }
    obj = table[instruction]
    return json.dumps(obj)


@pytest.mark.parametrize("instruction", [
    "I want Python data beginner to advanced.",
    "I need Indian general knowledge for AI training.",
    "mujhe python ka dataset beginner se advanced tak chahiye",
    "Create a 10 MB Rust dataset with coding problems and solutions",
])
def test_ai_mapping_layer_on_representative_cases(instruction, tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    ncfg = NLUConfig(enabled=True, provider="scripted_mock",
                     model="mock-cases")

    class ScriptedProvider(NLUProvider):
        name = "scripted_mock"

        async def complete_json(self, system: str, user: str) \
                -> ProviderResult:
            return ProviderResult(ok=True,
                                  text=_nlu_json_for(instruction),
                                  provider=self.name, model="mock-cases",
                                  latency_ms=1.0, attempts=1)

    planner = AIPlanner(cfg, ncfg, provider=ScriptedProvider(ncfg))
    outcome = asyncio.run(planner.plan(instruction))
    asyncio.run(planner.close())
    assert outcome.mode == "ai", outcome.fallback_reason
    plan = outcome.plan
    assert plan.planner_meta["mode"] == "ai"
    assert plan.planner_meta["fallback_reason"] == ""

    if "Python" in instruction or "python" in instruction:
        assert plan.topic == "Python programming"
        assert plan.difficulty_levels == ["beginner", "intermediate",
                                          "advanced"]
    if "general knowledge" in instruction:
        assert plan.region == "IN"
        assert "hi" in (plan.languages or "")
        assert plan.dataset_type == "gk"
    if "Rust" in instruction:
        assert plan.target_size == "10 MB"
        assert plan.target_bytes > 0
    assert any(s.get("queries") for s in plan.subtopic_details), \
        "mechanics (queries) must regenerate from the AI topic"


def test_ai_mapping_layer_asks_for_clarification_on_ambiguous(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path)
    ncfg = NLUConfig(enabled=True, provider="scripted_mock",
                     model="mock-cases")

    class ScriptedProvider(NLUProvider):
        name = "scripted_mock"

        async def complete_json(self, system: str, user: str) \
                -> ProviderResult:
            return ProviderResult(ok=True, text=_nlu_json_for("make me a "
                                                              "dataset"),
                                  provider=self.name, model="mock-cases",
                                  latency_ms=1.0, attempts=1)

    planner = AIPlanner(cfg, ncfg, provider=ScriptedProvider(ncfg))
    outcome = asyncio.run(planner.plan("make me a dataset"))
    asyncio.run(planner.close())
    assert outcome.mode == "clarified"
    assert outcome.plan is None
    assert "Which subject" in outcome.clarification_question
