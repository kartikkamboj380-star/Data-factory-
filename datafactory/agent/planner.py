"""Requirement understanding & planning.

Turns a free-form instruction such as

    "Create a 100 GB Python dataset containing beginner-to-advanced
     programming knowledge, source code, tutorials, questions and answers"

into a concrete, executable ``Plan``: topic, dataset type, target size,
provider strategy with per-provider options, budgets and export formats.

The parser is deterministic and always works (no model required).  When an
LLM backend is configured, the plan is *refined* through real tool/function
calling (see tools.py) — the engines stay the source of truth either way.

v0.6 planner upgrades (mission §1):

* every extracted field carries evidence + confidence (``field_evidence``)
* defaults are disclosed as machine-readable ``assumptions``, never silent
* genuinely ambiguous high-impact requirements become ``ambiguities`` entries
* difficulty ranges ("beginner-to-expert") expand to the full level list
* polite/first-person phrasing ("I want a Python dataset") is normalized
* Hindi/Devanagari requests are transliterated word-by-word, so a Hindi
  request still yields a Python dataset; the *instruction* language is
  recorded separately from the requested *programming* language
* "coding questions and answers" maps to coding_qa record types while
  keeping the programming dataset type
* every subtopic gets a deterministic, deduplicated query plan
* the full plan validates against the versioned contract in
  :mod:`datafactory.agent.plan_schema`
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from ..config import Config
from ..discovery.base import topic_keywords
from ..discovery.reference_sources import matching_sources
from ..util import parse_size
from .plan_schema import DIFFICULTY_LEVELS, PLAN_VERSION, validate_structured_plan

TAXONOMY_VERSION = "2026.12"

_SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(tb|tib|gb|gib|mb|mib|kb|kib|b)\b", re.IGNORECASE)

# priority order: the SUBJECT words (gk/programming/math/history) win over
# the record-shape words (qa/instruction/...) — "physics questions" is a
# physics dataset, "indian history sawal jawab" a history dataset
_TYPE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("gk", re.compile(r"\b(gk|general knowledge|world knowledge|"
                      r"facts? (dataset|corpus)|trivia)\b", re.IGNORECASE)),
    ("programming", re.compile(r"\b(programm(ing|er)|cod(e|ing)|software|"
                               r"developer|source code|snippet(s)?|"
                               r"development)\b", re.IGNORECASE)),
    ("math_science", re.compile(r"\b(math(s|ematics)?|physics|chemistry|"
                                r"biology|scientific|algebra|calculus|"
                                r"geometry|statistics)\b", re.IGNORECASE)),
    ("history", re.compile(r"\b(history|historical|world war|civil war|"
                           r"ancient|medieval|empire(s)?|dynasty|"
                           r"polity|constitution)\b", re.IGNORECASE)),
    ("qa", re.compile(r"\b(question[s]?[ -]answers?|q&a|quiz|faq|trivia|"
                      r"questions and answers)\b", re.IGNORECASE)),
    ("instruction", re.compile(r"\b(instruction(s)?[ -]following|"
                               r"instruct(g|ion)?|prompts?|finetun(e|ing)|"
                               r"fine[- ]tuning)\b", re.IGNORECASE)),
    ("conversational", re.compile(r"\b(conversation(s|al)?|dialog(ue)?|"
                                  r"chat(ting)?)\b", re.IGNORECASE)),
    ("reasoning", re.compile(r"\b(reasoning|chain[ -]of[ -]thought|"
                             r"step[ -]by[ -]step|logic(al)?)\b", re.IGNORECASE)),
    ("educational", re.compile(r"\b(educat(e|ion|ional)|tutorial(s)?|"
                               r"course(s)?|lesson(s)?|curriculum|learn(ing)?)\b",
                               re.IGNORECASE)),
    ("technical_docs", re.compile(r"\b(documentation|docs|api reference|"
                                  r"manual|handbook|specification)s?\b", re.IGNORECASE)),
]

_LANG_RE = re.compile(
    r"(?<![\w])(c\s+sharp|c\s+plus\s+plus|python|javascript|typescript|"
    r"js|ts|c#|csharp|"
    r"c\+\+|cpp|java|golang|(?-i:Go)(?![a-z])|(?i:go)(?=\s+programming)|"
    r"rust|ruby|php|swift|kotlin|"
    r"scala|sql|html|css|perl|r|matlab|\.net|dotnet|node(?:\.js)?|react|"
    r"django|flutter)(?![\w+#])", re.IGNORECASE)

# natural (human) language scope: "in Hindi and English", "multilingual", ...
_NATLANG_MAP = {"hindi": "hi", "english": "en", "bengali": "bn",
                "tamil": "ta", "telugu": "te", "marathi": "mr",
                "spanish": "es", "french": "fr", "german": "de",
                "arabic": "ar", "chinese": "zh", "japanese": "ja",
                "portuguese": "pt", "russian": "ru", "urdu": "ur",
                "gujarati": "gu", "kannada": "kn", "malayalam": "ml",
                "punjabi": "pa", "odia": "or", "assamese": "as"}
_NATLANG_RE = re.compile(
    r"\b(" + "|".join(_NATLANG_MAP) + r")\b", re.IGNORECASE)
_ANY_LANGUAGE_RE = re.compile(
    r"\b(multi-?lingual|(all|any) (natural )?languages?)\b", re.IGNORECASE)
_ENGLISH_REQUEST_RE = re.compile(
    r"\b(create|make|build|collect|generate|gather|prepare|get|give|want|"
    r"need|plan)\b", re.IGNORECASE)
_INDIAN_CONTEXT_RE = re.compile(
    r"\b(india(n)?|bharat|indian gk|hindustan)\b", re.IGNORECASE)

# --------------------------------------------------------------- v0.6 extras
# polite / first-person phrasing that must never leak into the topic
_POLITE_RE = re.compile(
    r"(?i)\b(i\s+(want|need|would\s+like)|we\s+(want|need)|"
    r"(can|could|will)\s+you\s+(please)?|please|kindly|"
    r"(make|build|give)\s+me)\b")
_PRONOUN_RE = re.compile(r"(?i)\b(i|me|my|mine|us|our|you|your)\b")
_INTENT_RE = re.compile(
    r"(?i)\b(create|make|build|collect|generate|produce|gather|prepare|"
    r"get|give|want|need|plan|design)\b")

# difficulty levels and ordered ranges ("beginner-to-expert"); "basics",
# "fundamentals", "novice" map to beginner (synonyms people actually write)
_DIFF_WORD = r"(beginners?|intermediate|advanced|expert|fundamentals?|basics?"\
              r"|novice)"
_DIFF_SYNONYMS = {"fundamental": "beginner", "fundamentals": "beginner",
                  "basic": "beginner", "basics": "beginner",
                  "beginners": "beginner", "novice": "beginner"}
_DIFF_RANGE_RE = re.compile(
    r"(?i)\b" + _DIFF_WORD + r"\s*(?:-\s*to\s*-|-\s*to\b|\s*to\b|-|–|→|"
    r"\s*(?:through|till|until|then)\b)\s*(?:the\s+)?(?:" + _DIFF_WORD
    + r"(?:\s+level)?)", )
_DIFF_RANGE_RE2 = re.compile(
    r"(?i)\b(?:from\s+)?(?:" + _DIFF_WORD + r"(?:\s+level)?)\s*"
    r"(?:-\s*to\b|\s*to\b|-\s*|\s*(?:through|till|until|then)\b)\s*" + _DIFF_WORD, )
_DIFF_EXPLICIT_RE = re.compile(
    r"(?i)\bdifficulty\s*[:=]\s*((?:beginner|intermediate|advanced|expert)"
    r"(?:\s*[,&/]\s*(?:beginner|intermediate|advanced|expert))*)")
_DIFF_ADJ_RE = re.compile(r"(?i)(?<![\w-])" + _DIFF_WORD + r"(?![\w-])")
_DIFF_FOCUS_RE = re.compile(
    r"(?i)\b(beginner|intermediate|advanced|expert|novice)\s+difficulty")
_DIFFICULTY_ORDER = {"beginner": 0, "intermediate": 1, "advanced": 2,
                     "expert": 3}
_DIFFICULTY_SEQ = ("beginner", "intermediate", "advanced", "expert")

# ---------------------------------------------------------------- fuzzy vocab
# deterministic spelling correction for the fallback planner: tokens close
# (>= 0.86 similarity, length >= 3) to a known term map onto it.  Every
# correction is disclosed in plan.notes — never a silent rewrite.
_FUZZY_VOCAB: dict[str, str] = {
    # languages + common aliases (canonical)
    "python": "python", "javascript": "javascript", "typescript":
        "typescript", "java": "java", "rust": "rust", "ruby": "ruby",
    "php": "php", "swift": "swift", "kotlin": "kotlin", "scala": "scala",
    "perl": "perl", "matlab": "matlab", "golang": "golang", "sql": "sql",
    "html": "html", "css": "css",
    # difficulty
    "pyhton": "python", "pyton": "python", "beginners": "beginners",
    "programing": "programming", "programin": "programming",
    "beginner": "beginner",
    "intermediate": "intermediate",
    "advanced": "advanced", "expert": "expert", "expert": "expert",
    "novice": "beginner",
    "fundamentals": "fundamentals", "basics": "basics",
    # domains / common request nouns
    "machine": "machine", "learning": "learning", "knowledge": "knowledge",
    "programming": "programming", "cybersecurity": "cybersecurity",
    "dataset": "dataset", "history": "history", "geography": "geography",
}
_FUZZY_RATIO = 0.86
_TOKEN_RE = re.compile(r"[A-Za-z]{3,}")
# words that must never be corrected (too risky / meaningless similarity)
_FUZZY_NEVER = frozenset({
    "rest", "test", "most", "case", "post", "fast", "cost", "host", "list",
    "this", "that", "with", "from", "make", "make", "want", "need", "some",
    "give", "full", "plus", "ras", "ask", "use", "set", "sets", "also",
})


def correct_spelling(text: str) -> tuple[str, list[str]]:
    """Deterministically correct near-miss vocabulary in the request.

    Returns the corrected text and the list of corrections (disclosed by the
    caller in plan.notes).  Only whole-word tokens against the curated
    vocabulary are considered, at a conservative similarity threshold.
    """
    corrections: list[str] = []
    seen: set[str] = set()

    def _fix(match: re.Match) -> str:
        tok = match.group(0)
        low = tok.lower()
        if low in _FUZZY_NEVER:
            return tok
        # curated exact entries (including recorded common misspellings)
        # map onto their canonical form
        target = _FUZZY_VOCAB.get(low)
        if target is not None:
            if target != low:
                seen.add(target)
                if f"{tok}→{target}" not in corrections:
                    corrections.append(f"{tok}→{target}")
                return target
            return tok
        best, best_ratio = "", 0.0
        for cand in _FUZZY_VOCAB:
            if cand == low:
                continue
            r = difflib.SequenceMatcher(None, low, cand).ratio()
            if r > best_ratio:
                best, best_ratio = cand, r
        if best_ratio >= _FUZZY_RATIO and best not in seen:
            seen.add(best)
            corrections.append(f"{tok}→{best}")
            return best
        return tok

    return _TOKEN_RE.sub(_fix, text), corrections

# purpose ("for AI training") and audience ("for beginners")
_PURPOSE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("AI training", re.compile(
        r"(?i)\bfor\s+(?:ai|llm|model|machine\s+learning|ml)\s+training\b")),
    ("AI training", re.compile(
        r"(?i)\bfor\s+(?:fine[- ]?tuning|sft|instruction\s+tuning)\b")),
    ("AI training", re.compile(r"(?i)\b(?:ai|llm)\s+training\b")),
    ("fine-tuning", re.compile(r"(?i)\bfine[- ]?tun(e|ing)\b")),
    ("education", re.compile(
        r"(?i)\bfor\s+(education|teaching|learning|course(s)?)\b")),
    ("evaluation", re.compile(r"(?i)\bfor\s+(evaluation|benchmarking)\b")),
    ("RAG", re.compile(r"(?i)\bfor\s+(rag|retrieval)\b")),
]
_AUDIENCE_RE = re.compile(
    r"(?i)\bfor\s+(beginners?|students?|kids?|children|developers?|devs?|"
    r"programmers?|engineers?|professionals?|interview\s+preparation|"
    r"exam\s+preparation|exams?)\b")
# intensifiers are never topic material
_INTENSIFIERS_RE = re.compile(
    r"(?i)\b(highly|very|really|extremely|super|complete|proper|good|"
    r"great|whole|entire|full)\b")

# record-type phrases (extends the generic record-type scan below)
_CODING_QA_RE = re.compile(
    r"(?i)\b((coding|programming|code)\s+"
    r"(questions?\s*(and|with)?\s*(answers?)?|problems?"
    r"(\s*(and|with)\s+((detailed\s+)?(answers?|solutions?)))?"
    r"|tasks?|exercises?|challenges?(\s*(and|with)\s+solutions?)?"
    r"|q\s*&\s*a|qa)|(questions?\s+and\s+answers?)\s+about\s+code)\b")
_CODING_SOLUTIONS_RE = re.compile(r"(?i)\b(detailed\s+)?solutions?\b")
_MCQ_RE = re.compile(r"(?i)\bmcqs?\b|\bmultiple[- ]choice\b")
# "high quality" phrasing maps to the strict verification profile
_HIGH_QUALITY_RE = re.compile(
    r"(?i)\b(high(est)?|top|best)[- ]quality\b|\bcarefully\s+verified\b")

# export format phrases: "in jsonl", "as jsonl and csv", "export as parquet"
_FORMAT_WORD = r"(jsonl|json|csv|txt|parquet|arrow)"
_FORMATS_RE = re.compile(
    r"(?i)\b(?:as|in|export\s+(?:as|to))\s+"
    r"((?:" + _FORMAT_WORD + r")(?:\s*[,&]?\s+(?:and\s+)?(?:" + _FORMAT_WORD
    + r"))*)\b(?!\s*(?:records?|format\s*only))")

# Hinglish / Devanagari support -------------------------------------------
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_RE = re.compile(
    r"(?i)\b(mujhe|chahiye|banao|bana|chahiye|karo|kar|de|do|dedo|"
    r"chaiye|banaye|banana|hai)\b")
_SCRIPT_LANGUAGES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[\u0900-\u097F]"), "hi"),      # Devanagari
    (re.compile(r"[\u0980-\u09FF]"), "bn"),
    (re.compile(r"[\u0B80-\u0BFF]"), "ta"),
    (re.compile(r"[\u0C00-\u0C7F]"), "te"),
    (re.compile(r"[\u0600-\u06FF]"), "ar"),
    (re.compile(r"[\u4E00-\u9FFF]"), "zh"),
    (re.compile(r"[\u3040-\u30FF]"), "ja"),
    (re.compile(r"[\u0400-\u04FF]"), "ru"),
]

# word-by-word transliteration of common Hindi dataset-request vocabulary.
# Applied BEFORE parsing so the whole English pipeline works unchanged; the
# original request is preserved in `original_request`, and the instruction
# language is recorded separately (script evidence, never a guess).
_HI_TRANSLIT: dict[str, str] = {
    "मुझे": "i want", "चाहिए": "want", "चाहीए": "want", "बनाओ": "create",
    "बनाइए": "create", "बनाना": "create", "बनाएं": "create", "करो": "make",
    "का": "of", "की": "of", "के": "of", "एक": "a",
    "डेटासेट": "dataset",
    "डाटासेट": "dataset", "डेटा": "data", "सेट": "set",
    "प्रोग्रामिंग": "programming", "प्रोग्राम": "program",
    "पायथन": "python", "पाइथन": "python", "रस्ट": "rust",
    "जावा": "java", "जावास्क्रिप्ट": "javascript", "जावास्क्रीप्ट": "javascript",
    "टाइपस्क्रिप्ट": "typescript", "सीपीपी": "c++", "सी++": "c++",
    "सीशार्प": "c#", "सी#": "c#", "एसक्यूएल": "sql", "एचटीएमएल": "html",
    "सीएसएस": "css", "पीएचपी": "php", "रूबी": "ruby", "कोटलिन": "kotlin",
    "स्विफ्ट": "swift", "गोलंग": "golang", "जीओ": "go", "मैटलैब": "matlab",
    "पर्ल": "perl",
    "सामान्य": "general", "ज्ञान": "knowledge", "गेनरल": "general",
    "भारतीय": "indian", "भारत": "india", "इंडियन": "indian",
    "इतिहास": "history", "भूगोल": "geography", "विज्ञान": "science",
    "राजनीति": "polity", "संविधान": "constitution", "अर्थव्यवस्था": "economy",
    "संस्कृति": "culture", "खेल": "sports", "गणित": "math",
    "प्रश्न": "questions", "सवाल": "questions", "उत्तर": "answers",
    "जवाब": "answers", "कोड": "code", "उदाहरण": "examples",
    "उदाहरणों": "examples", "ट्यूटोरियल": "tutorials",
    "शुरुआती": "beginner", "शुरुआत": "beginner", "मध्यम": "intermediate",
    "उन्नत": "advanced", "विशेषज्ञ": "expert", "कठिनाई": "difficulty",
    "हिंदी": "hindi", "अंग्रेज़ी": "english", "अंग्रेजी": "english",
    "उन्नत": "advanced", "प्रश्नोत्तरी": "quiz", "परीक्षा": "exam",
    "तथ्य": "facts", "विश्व": "world", "करें": "make", "लिए": "for",
    "के लिए": "for", "एआई": "ai", "प्रशिक्षण": "training",
    "ट्रेनिंग": "training", "फाइन": "fine", "ट्यूनिंग": "tuning",
    "शिक्षा": "education", "सीखना": "learning", "सीखने": "learning",
    "पर": "on", "में": "in", "से": "to", "कहानी": "stories",
    "और": "and", "बच्चों": "children", "बच्चे": "children",
    "कहानियाँ": "stories", "पढ़ने": "reading",
}

_HI_TRANSLIT_RE = re.compile(
    "|".join(re.escape(w) for w in
             sorted(_HI_TRANSLIT, key=len, reverse=True)))

# romanized (non-Devanagari) Hinglish request vocabulary
_HINGLISH_ROMAN = {
    "mujhe": "i want", "chahiye": "want", "chaiye": "want", "chahiye":
    "want", "banao": "create", "banaye": "create", "banao": "create",
    "karo": "make", "dedo": "give", "dijiye": "give", "chahiye": "want",
    "se": "to", "tak": "till", "ka": "of", "ki": "of", "ke": "of",
    "ek": "a", "hai": "", "se": "to", "hindi": "hindi",
    "bharatiya": "indian",
    "samanya": "general", "gyan": "knowledge", "gyan": "knowledge",
    "prashn": "questions", "sawal": "questions", "uttar": "answers",
    "jawab": "answers", "shuruaat": "beginner", "unnat": "advanced",
    "madhyam": "intermediate", "ai": "ai", "training": "training",
    "ke_liye": "for", "liye": "for", "itihas": "history",
    "prashikshan": "training", "bhugol": "geography", "vigyan": "science",
    "rajniti": "polity", "samvidhan": "constitution",
    "arthvyavastha": "economy", "sanskriti": "culture", "ganit": "math",
    "banana": "create", "banake": "create", "bharat": "india",
    "kahani": "stories", "padhne": "reading", "chiye": "want",
    "aur": "and",
}
_HINGLISH_ROMAN_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _HINGLISH_ROMAN) + r")\b",
    re.IGNORECASE)

# ---------------------------------------------------------------- taxonomies
TOPIC_TAXONOMIES: dict[str, list[str]] = {
    "python": [
        "syntax and fundamentals", "data types and control flow",
        "functions and modules", "classes and OOP", "exceptions",
        "files and serialization", "iterators and generators",
        "standard library", "testing and debugging",
        "packaging and environments", "typing and async", "performance",
        "security", "frameworks and practical projects",
    ],
    "rust": [
        "ownership and borrowing", "lifetimes", "types and traits",
        "error handling", "collections", "iterators", "concurrency",
        "async", "cargo", "testing", "unsafe rust", "performance",
        "ffi and systems programming",
    ],
    "c#": [
        "language basics", "linq", "asp.net", "oop and interfaces",
        "generics", "async/await", "exception handling", "entity framework",
        "unit testing", "debugging and diagnostics", "net apis",
    ],
    ".net": [
        "language basics", "linq", "asp.net", "oop and interfaces",
        "generics", "async/await", "exception handling", "entity framework",
        "unit testing", "debugging and diagnostics", "net apis",
    ],
    "javascript": [
        "syntax and fundamentals", "dom and browser apis", "async and promises",
        "es6+ features", "node.js", "typescript", "react", "testing",
        "error handling", "modules and tooling",
    ],
    "java": [
        "syntax and fundamentals", "oop", "collections", "generics",
        "streams and lambdas", "concurrency", "jvm and memory",
        "spring framework", "unit testing", "build tools",
    ],
    "c++": [
        "syntax and fundamentals", "pointers and memory", "classes and RAII",
        "templates", "stl", "concurrency", "move semantics", "modern c++",
        "testing", "performance",
    ],
    "sql": [
        "select basics", "joins", "aggregations", "subqueries", "indexes",
        "transactions", "window functions", "database design", "optimization",
    ],
    "math": [
        "arithmetic", "pre-algebra", "algebra", "geometry", "trigonometry",
        "precalculus", "calculus", "linear algebra", "probability",
        "statistics", "discrete mathematics", "proofs",
    ],
    "gk": [
        "geography", "history", "constitution and polity", "economy",
        "science and technology", "culture", "environment", "sports",
        "current affairs", "world affairs",
    ],
    "indian gk": [
        "indian geography", "indian history", "constitution and polity",
        "indian economy", "science and technology", "indian culture",
        "environment", "sports", "current affairs",
    ],
    "cybersecurity": [
        "network fundamentals", "threat models", "web security",
        "authentication and authorization", "cryptography basics",
        "secure coding", "incident response", "defensive monitoring",
        "vulnerability management", "security operations",
    ],
    "blender": [
        "interface and navigation", "mesh modelling", "materials and shading",
        "lighting", "animation", "modifiers", "sculpting", "rendering",
        "geometry nodes", "game asset workflow",
    ],
    "3d": [
        "interface and navigation", "mesh modelling", "materials and shading",
        "lighting", "animation", "modifiers", "sculpting", "rendering",
        "geometry nodes", "game asset workflow",
    ],
    "game development": [
        "game loops and architecture", "physics", "sprite and asset pipeline",
        "input handling", "level design", "audio", "optimization",
        "engines and frameworks", "shaders basics", "prototyping",
    ],
    "history": [
        "ancient history", "medieval history", "early modern history",
        "modern history", "political history", "social and economic history",
        "historiography", "primary sources",
    ],
    "machine learning": [
        "fundamentals and notation", "data preprocessing",
        "supervised learning", "regression", "classification",
        "clustering and unsupervised learning", "neural networks",
        "evaluation and metrics", "feature engineering",
        "model selection and tuning", "deep learning",
        "deployment and mlops",
    ],
}

# keyword buckets for topics without a curated taxonomy: map instruction
# nouns to generic-but-useful coverage axes
_GENERIC_TAXONOMY = [
    "fundamentals and concepts", "core techniques", "tools and workflow",
    "examples and practice", "common problems and solutions",
    "reference and terminology", "intermediate topics", "advanced topics",
]


@dataclass
class ProviderPlan:
    name: str
    options: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


@dataclass
class Plan:
    instruction: str
    dataset_name: str
    topic: str
    keywords: list[str]
    dataset_type: str
    language: str
    target_size: str
    target_bytes: int
    providers: list[ProviderPlan] = field(default_factory=list)
    export_formats: list[str] = field(default_factory=lambda: ["jsonl"])
    budgets: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # short human/topic label placed on records (NEVER the whole prompt)
    topic_label: str = ""
    # subtopic coverage plan with per-subtopic byte budgets
    subtopics: list[str] = field(default_factory=list)
    subtopic_budgets: dict[str, int] = field(default_factory=dict)
    # requested record types ("mixed" = all the type planner produces) and
    # difficulty focus; empty/unspecified means no filtering
    record_types: list[str] = field(default_factory=list)
    difficulty: str = ""            # beginner|intermediate|advanced|expert|mixed|""
    # natural-language scope ("hi,en") and regional context ("IN")
    languages: str = ""
    region: str = ""
    quality_profile: str = "balanced"
    # ------------------------------------------------------- v0.6 plan fields
    plan_version: str = PLAN_VERSION
    normalized_request: str = ""
    intent: str = "create_dataset"
    domain: str = ""                # programming | gk | general | ...
    programming_language: str = ""  # the dataset's code language (if any)
    instruction_language: str = ""  # language the request itself was written in
    difficulty_levels: list[str] = field(default_factory=list)
    audience: str = ""
    purpose: str = ""
    constraints: list[str] = field(default_factory=list)
    ambiguities: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    field_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    subtopic_details: list[dict[str, Any]] = field(default_factory=list)
    planner_meta: dict[str, Any] = field(default_factory=dict)
    trusted_source_policy: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.programming_language:
            self.programming_language = self.language
        if not self.domain:
            self.domain = self.dataset_type
        if not self.planner_meta:
            self.planner_meta = {"mode": "deterministic", "confidence": 0.0,
                                 "taxonomy_version": TAXONOMY_VERSION,
                                 "llm_assisted": False}
        if not self.normalized_request:
            self.normalized_request = self.instruction

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "dataset_name": self.dataset_name,
            "topic": self.topic,
            "keywords": self.keywords,
            "dataset_type": self.dataset_type,
            "language": self.language,
            "target_size": self.target_size,
            "target_bytes": self.target_bytes,
            "providers": [{"name": p.name, "options": p.options,
                           "rationale": p.rationale}
                          for p in self.providers],
            "export_formats": self.export_formats,
            "budgets": self.budgets,
            "notes": self.notes,
            "topic_label": self.topic_label,
            "subtopics": self.subtopics,
            "subtopic_budgets": self.subtopic_budgets,
            "record_types": self.record_types,
            "difficulty": self.difficulty,
            "languages": self.languages,
            "region": self.region,
            "quality_profile": self.quality_profile,
            # v0.6 structured-plan fields
            "plan_version": self.plan_version,
            "normalized_request": self.normalized_request,
            "intent": self.intent,
            "domain": self.domain,
            "programming_language": self.programming_language,
            "instruction_language": self.instruction_language,
            "difficulty_levels": self.difficulty_levels,
            "audience": self.audience,
            "purpose": self.purpose,
            "constraints": self.constraints,
            "ambiguities": self.ambiguities,
            "assumptions": self.assumptions,
            "field_evidence": self.field_evidence,
            "subtopic_details": self.subtopic_details,
            "planner_meta": self.planner_meta,
            "trusted_source_policy": self.trusted_source_policy,
        }

    def structured(self) -> dict[str, Any]:
        """The versioned structured-plan contract (see plan_schema)."""
        from .plan_schema import structured_plan
        return structured_plan(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Plan:
        providers = [ProviderPlan(**p) for p in d.get("providers", [])]
        return cls(
            instruction=d.get("instruction", ""),
            dataset_name=d.get("dataset_name", "dataset"),
            topic=d.get("topic", ""),
            keywords=d.get("keywords", []),
            dataset_type=d.get("dataset_type", "general"),
            language=d.get("language", ""),
            target_size=d.get("target_size", "100 MB"),
            target_bytes=int(d.get("target_bytes", 100_000_000)),
            providers=providers,
            export_formats=d.get("export_formats", ["jsonl"]),
            budgets=d.get("budgets", {}),
            notes=d.get("notes", []),
            topic_label=d.get("topic_label", ""),
            subtopics=list(d.get("subtopics", [])),
            subtopic_budgets=dict(d.get("subtopic_budgets", {})),
            record_types=list(d.get("record_types", [])),
            difficulty=d.get("difficulty", ""),
            languages=d.get("languages", ""),
            region=d.get("region", ""),
            quality_profile=d.get("quality_profile", "balanced"),
            plan_version=d.get("plan_version", PLAN_VERSION),
            normalized_request=d.get("normalized_request", ""),
            intent=d.get("intent", "create_dataset"),
            domain=d.get("domain", d.get("dataset_type", "general")),
            programming_language=d.get("programming_language",
                                       d.get("language", "")),
            instruction_language=d.get("instruction_language", ""),
            difficulty_levels=list(d.get("difficulty_levels", [])),
            audience=d.get("audience", ""),
            purpose=d.get("purpose", ""),
            constraints=list(d.get("constraints", [])),
            ambiguities=list(d.get("ambiguities", [])),
            assumptions=list(d.get("assumptions", [])),
            field_evidence=dict(d.get("field_evidence", {})),
            subtopic_details=list(d.get("subtopic_details", [])),
            planner_meta=dict(d.get("planner_meta", {})),
            trusted_source_policy=dict(d.get("trusted_source_policy", {})),
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "dataset"


def _evidence(value: Any, confidence: float, source: str,
              matched: str = "") -> dict[str, Any]:
    ev: dict[str, Any] = {"value": value, "confidence": round(confidence, 3),
                          "source": source}
    if matched:
        ev["matched"] = matched[:120]
    return ev


# --------------------------------------------------------------------------
# extraction helpers (v0.6)
def _normalize_request(text: str) -> str:
    """Normalize the request *and* transliterate Devanagari vocabulary.

    Returns ``(normalized_text, instruction_language, transliterated)``.
    """
    raw = re.sub(r"\s+", " ", text).strip()
    instruction_language = ""
    for pattern, code in _SCRIPT_LANGUAGES:
        if pattern.search(raw):
            instruction_language = code
            break
    if not instruction_language and _HINGLISH_RE.search(raw):
        instruction_language = "hi"
    translit = raw
    if _DEVANAGARI_RE.search(raw):
        translit = _HI_TRANSLIT_RE.sub(
            lambda m: " " + _HI_TRANSLIT[m.group(0)] + " ", raw)
    # romanized Hinglish ("mujhe python ka dataset beginner se advanced tak
    # chahiye") maps onto the English request shape; applied only when a
    # Hinglish marker is present so English text is never distorted
    if _HINGLISH_RE.search(translit):
        translit = _HINGLISH_ROMAN_RE.sub(
            lambda m: " " + _HINGLISH_ROMAN[m.group(0).lower()] + " ",
            translit)
    translit = re.sub(r"\s+", " ", translit).strip()
    # deterministic spelling correction for near-miss vocabulary
    corrected, fixes = correct_spelling(translit)
    return raw, instruction_language, corrected, fixes


def _expand_difficulty_range(lo: str, hi: str) -> list[str]:
    lo = _DIFF_SYNONYMS.get(lo.lower(), lo.lower())
    hi = _DIFF_SYNONYMS.get(hi.lower(), hi.lower())
    i, j = _DIFFICULTY_ORDER[lo], _DIFFICULTY_ORDER[hi]
    if i > j:
        i, j = j, i
    return list(_DIFFICULTY_SEQ[i:j + 1])


def _extract_difficulties(text: str) -> tuple[list[str], str]:
    """Difficulty levels + the evidence phrase that produced them."""
    m = _DIFF_RANGE_RE.search(text) or _DIFF_RANGE_RE2.search(text)
    if m:
        lo = m.group(1) or m.group(3)
        hi = m.group(2) or m.group(4)
        return _expand_difficulty_range(lo, hi), m.group(0)
    m = _DIFF_EXPLICIT_RE.search(text)
    if m:
        words = re.findall(_DIFF_WORD, m.group(1), re.IGNORECASE)
        seen: list[str] = []
        for w in words:
            w = _DIFF_SYNONYMS.get(w.lower(), w.lower())
            if w in _DIFFICULTY_ORDER and w not in seen:
                seen.append(w)
        return seen, m.group(0)
    m = _DIFF_FOCUS_RE.search(text)
    if m:
        w = _DIFF_SYNONYMS.get(m.group(1).lower(), m.group(1).lower())
        return [w], m.group(0)
    # bare adjectives ("an advanced C++ programming dataset"); skip words
    # that are part of an already-matched range phrase
    covered = _DIFF_RANGE_RE.search(text) or _DIFF_RANGE_RE2.search(text)
    levels: list[str] = []
    for m in _DIFF_ADJ_RE.finditer(text):
        if covered and covered.group(0).lower() in text[max(
                0, m.start() - 30):m.end() + 30].lower():
            continue
        w = _DIFF_SYNONYMS.get(m.group(1).lower(), m.group(1).lower())
        if w in _DIFFICULTY_ORDER and w not in levels:
            levels.append(w)
    if len(levels) > 1 and levels == sorted(
            levels, key=_DIFFICULTY_ORDER.get):
        pass  # a natural ascending list like "beginner, intermediate"
    return levels, (levels[0] if levels else "")


def _extract_record_types(text: str) -> list[str]:
    """Explicit record-type requests, including coding-QA phrasing."""
    types: list[str] = []
    # priority 1: an explicit record-type spec ("with qa and code records")
    m = re.search(r"(?i)\brecord\s*types?\b[:\s]*([a-z_,\s]+)", text)
    if not m:
        m = re.search(r"(?i)\bwith\s+([a-z_,\s]+?)\s+records?\b", text)
    if m:
        known = {"qa", "question", "answering", "code", "coding", "explanation",
                 "explanations", "tutorial", "tutorials", "document",
                 "documents", "docs", "gk", "math", "reasoning",
                 "instruction", "instructions", "conversation", "summary",
                 "summaries", "coding_qa", "mcq"}
        aliases = {"question": "qa", "answering": "qa", "coding": "code",
                   "explanations": "explanation", "tutorials": "tutorial",
                   "documents": "document", "docs": "document",
                   "instructions": "instruction", "summaries": "summary"}
        requested = [t.strip() for t in re.split(r"[,\s]+", m.group(1))
                     if t.strip() and t.strip() in known]
        requested = [aliases.get(t, t) for t in requested]
        for t in requested:
            if t not in types:
                types.append(t)
    # priority 2: coding-phrases ("coding questions and answers",
    # "coding problems with detailed solutions")
    if _CODING_QA_RE.search(text):
        if "coding_qa" not in types:
            types.append("coding_qa")
        if "qa" not in types:
            types.append("qa")
        if _CODING_SOLUTIONS_RE.search(text) and "explanation" not in types:
            types.append("explanation")
        if (re.search(r"(?i)\b(problems?|tasks?|exercises?|challenges?)\b",
                      text) and "code" not in types):
            types.append("code")
    # priority 3: enumerate known content words after a collection verb
    # ("Collect Python tutorials, examples, documentation ...")
    m_enum = re.search(
        r"(?i)\b(collect|gather|including|containing|covering|with)\s+"
        r"([a-z0-9+,\s\-]+)", text)
    if m_enum:
        known_words = {
            "tutorial": "tutorial", "tutorials": "tutorial",
            "example": "code", "examples": "code",
            "documentation": "document", "docs": "document",
            "document": "document", "documents": "document",
            "explanation": "explanation", "explanations": "explanation",
            "question": "qa", "questions": "qa", "answer": "qa",
            "answers": "qa", "exercise": "coding_qa",
            "exercises": "coding_qa", "task": "coding_qa",
            "tasks": "coding_qa", "quiz": "qa", "code": "code",
            "qa": "qa", "gk": "gk", "mcq": "mcq",
            "facts": "gk", "quizzes": "qa", "summary": "summary",
                "summaries": "summary",
        }
        for tok in re.split(r"[,\s]+", m_enum.group(2)):
            rt = known_words.get(tok.lower())
            if rt and rt not in types:
                types.append(rt)
    if _MCQ_RE.search(text) and "mcq" not in types:
        types.append("mcq")
    if (not types and re.search(r"(?i)\bquestions?\s+(and\s+)?answers?\b",
                                text)):
        types.append("qa")
    # priority 4: bare content nouns with no collection verb
    # ("Java tutorials dataset", "python code snippets dataset")
    if not types:
        _noun_scan = [
            (re.compile(r"(?i)\btutorials?\b"), "tutorial"),
            (re.compile(r"(?i)\bsnippets?\b"), "code"),
            (re.compile(r"(?i)\bexplanations?\b"), "explanation"),
            (re.compile(r"(?i)\b(trivia|faq)\b"), "qa"),
            (re.compile(r"(?i)\b(questions?|quizzes?)\b"), "qa"),
            (re.compile(r"(?i)\bfacts?\b"), "gk"),
        ]
        for pattern, rt in _noun_scan:
            if pattern.search(text):
                types.append(rt)
                break
    return types


def _extract_purpose(text: str) -> tuple[str, str]:
    for purpose, pattern in _PURPOSE_PATTERNS:
        m = pattern.search(text)
        if m:
            return purpose, m.group(0)
    return "", ""


def _extract_audience(text: str) -> tuple[str, str]:
    m = _AUDIENCE_RE.search(text)
    if m:
        return m.group(1).lower(), m.group(0)
    return "", ""


def _extract_constraints(text: str) -> list[str]:
    """Explicit user constraints worth preserving verbatim."""
    out: list[str] = []
    m = re.search(
        r"(?i)\b(no|without|avoid|exclude|don'?t\s+include|must\s+not\s+"
        r"include)\s+([a-z0-9\s,]{3,60})", text)
    if m:
        out.append(f"exclude: {m.group(2).strip(' .,')}")
    m = re.search(r"(?i)\b(only|just)\s+(include\s+)?([a-z0-9\s,]{3,60})\b",
                  text)
    if m and "dataset" not in m.group(3):
        out.append(f"only: {m.group(3).strip(' .,')}")
    m = re.search(r"(?i)\blicense[d]?\s+(?:under\s+)?(mit|apache|bsd|gpl|"
                  r"lgpl|mpl|mpl|cc[\s-]by[a-z\s-]*|public domain)\b", text)
    if m:
        lic = re.sub(r"\s+", "", m.group(1))
        out.append(f"license: {lic}")
    return out


# ---------------------------------------------------------- query generation
_QUERY_TEMPLATES: dict[str, list[str]] = {
    # domain -> templates with {topic} {subtopic} {lang} {difficulty} slots
    "programming": [
        "{lang} {subtopic} tutorial",
        "{lang} {subtopic} examples with explanations",
        "{lang} {subtopic} exercises and solutions",
        "{lang} {subtopic} best practices",
        "{lang} {subtopic} {difficulty} guide",
    ],
    "qa": [
        "{subtopic} questions and answers",
        "{subtopic} {difficulty} questions with solutions",
        "{subtopic} facts explained",
        "{subtopic} interview questions",
    ],
    "gk": [
        "{subtopic} questions and answers",
        "{subtopic} facts and information",
        "{subtopic} quiz questions with answers",
        "{region} {subtopic} general knowledge",
    ],
    "general": [
        "{subtopic} explained with examples",
        "{subtopic} guide",
        "{subtopic} common questions and answers",
        "{subtopic} reference and terminology",
    ],
}


def generate_subtopic_queries(subtopic: str, domain: str, language: str,
                              difficulty_levels: list[str] | None = None,
                              region: str = "") -> list[str]:
    """Deterministic, deduplicated query set for one subtopic.

    Queries combine the subtopic with the language/region/difficulty context
    so each one targets a different slice of the topic; they are ranked by
    expected source quality (tutorials/examples first) and never include the
    literal user sentence.
    """
    domain = domain if domain in _QUERY_TEMPLATES else (
        "programming" if language else
        "gk" if domain == "gk" else
        "qa" if domain in ("qa", "math_science", "educational") else
        "general")
    tmpl = _QUERY_TEMPLATES[domain]
    difficulty = (difficulty_levels or [""])[0] or ""
    subs = [subtopic]
    # general axes like "advanced topics" already encode difficulty
    if difficulty and not re.search(r"(?i)\b(beginner|advanced)\b", subtopic):
        subs.append(f"{difficulty} {subtopic}")
    queries: list[str] = []
    for s in subs:
        for t in tmpl:
            q = t.format(topic="", subtopic=s,
                         lang=language or "", difficulty=difficulty,
                         region=region or "").strip()
            q = re.sub(r"\s+", " ", q).strip()
            if q and q not in queries:
                queries.append(q)
    # quality ranking: templates were ordered by expected source quality;
    # cap to keep queries focused (6 per subtopic)
    return queries[:6]


# --------------------------------------------------------------------
def _subtopic_plan(topic: str, dataset_type: str,
                   language: str) -> list[str]:
    """Coverage plan for a topic: curated taxonomy > explicit list > generic.

    Explicit "covering X, Y and Z" lists in the instruction always win.
    """
    text = topic.lower()
    # 1) explicit list in the instruction — but "covering fundamentals to
    # expert level" is a difficulty range, not a subtopic list
    m = re.search(r"(?:cover(?:ing|s)?|includes?|containing)\s+(.+)$", text)
    if m:
        tail = m.group(1)
        is_range = bool(re.search(
            r"(?i)\b(beginner|intermediate|advanced|expert|fundamentals?"
            r"|basics?|novice)\b\s*(?:-|–|to|through|till|until|→)", tail))
        if not is_range:
            explicit = [s.strip(" .,") for s in re.split(r",| and |/",
                                                         tail)
                        if 2 < len(s.strip(" .,")) < 40]
            if explicit:
                return explicit[:12]
    # 2) curated taxonomy by best keyword overlap with the topic
    best_key, best_hits = "", 0
    for key, subs in TOPIC_TAXONOMIES.items():
        hits = sum(1 for w in key.split() if w in text)
        if hits > best_hits:
            best_key, best_hits = key, hits
    if best_hits:
        return list(TOPIC_TAXONOMIES[best_key])
    # 3) generic coverage axes scaled to the topic's noun phrases
    nouns = [w for w in re.findall(r"[a-z][a-z+#.]{2,}", text)
             if w not in {"dataset", "create", "high", "quality", "about",
                          "with", "from", "beginner", "advanced", "covering",
                          "containing", "includes", "expert"}][:4]
    subs: list[str] = list(nouns)
    subs += [axis for axis in _GENERIC_TAXONOMY
             if len(subs) < 8]
    return subs[:8]


def allocate_subtopic_budgets(subtopics: list[str],
                              target_bytes: int) -> dict[str, int]:
    """Split the target byte budget across subtopics (equal shares).

    Over-collection in one subtopic is prevented by reporting coverage vs
    budget during the run; the split is a planning heuristic, not a hard
    cap (never discard good records just to enforce a quota).
    """
    if not subtopics:
        return {}
    share = max(1, int(target_bytes / len(subtopics)))
    return {s: share for s in subtopics}


def parse_instruction(instruction: str,
                      cfg: Config | None = None) -> Plan:
    """Deterministic instruction -> Plan parsing (with evidence)."""
    cfg = cfg or Config()
    original = instruction.strip()
    notes: list[str] = []
    assumptions: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []
    evidence: dict[str, dict[str, Any]] = {}

    def _assume(field_name: str, value: Any, reason: str) -> None:
        assumptions.append({"field": field_name, "value": value,
                            "reason": reason})

    # ------------------------------------------------------------- normalize
    raw, instruction_language, text, spelling_fixes = _normalize_request(
        original)
    for fix in spelling_fixes:
        notes.append(f"spelling corrected: {fix} "
                     "(deterministic fuzzy match)")

    # ------------------------------------------------------- target size
    target_size = cfg.target_size
    m = _SIZE_RE.search(text)
    size_source = "config"
    if m:
        target_size = f"{m.group(1)} {m.group(2).upper()}"
        size_source = "instruction"
    try:
        target_bytes = parse_size(target_size)
    except ValueError:
        target_bytes = parse_size("100 MB")
        target_size = "100 MB"
        notes.append(f"could not parse size {target_size!r}; using 100 MB")
    evidence["target_size"] = _evidence(
        target_size, 0.95 if size_source == "instruction" else 0.6,
        size_source, m.group(0) if m else "")
    if size_source == "config":
        _assume("target_size", target_size,
                "no size in the request; using the configured default")

    # ------------------------------------------------------------- intent
    intent = "create_dataset"
    if re.search(r"(?i)\b(plan|preview|dry[- ]?run)\b", raw) and not _INTENT_RE.search(
            re.sub(r"(?i)\b(plan|preview|dry[- ]?run)\b", "", raw)):
        intent = "plan_only"

    # ------------------------------------------------------- dataset type
    dataset_type = "general"
    type_matched = ""
    for dtype, pattern in _TYPE_PATTERNS:
        tm = pattern.search(text)
        if tm:
            dataset_type = dtype
            type_matched = tm.group(0)
            break

    # ------------------------------------------------------------ language
    language = ""
    lm = _LANG_RE.search(text)
    if lm:
        # common abbreviations fold to their canonical language name
        lang_alias = {"js": "javascript", "ts": "typescript",
                      "golang": "golang", "csharp": "c#", "cpp": "c++",
                      "c sharp": "c#", "c plus plus": "c++",
                      "go": "golang", "dotnet": ".net"}
        language = lang_alias.get(lm.group(0).lower(), lm.group(0).lower())
        # a programming language without an explicit type means programming
        if dataset_type == "general" and language in (
                "python", "javascript", "typescript", "c#", "csharp", "c++",
                "cpp", "java", "golang", "rust", "ruby", "php", "swift",
                "kotlin", "scala", "perl", "matlab", "go"):
            dataset_type = "programming"
            type_matched = type_matched or language
    if language:
        evidence["programming_language"] = _evidence(
            language, 0.9, "instruction", lm.group(0) if lm else language)
    all_langs = [m.group(0).lower() for m in _LANG_RE.finditer(text)]
    if len({a for a in all_langs} ) > 1:
        notes.append("multiple programming languages named: "
                     + ", ".join(dict.fromkeys(all_langs))
                     + " (subtopics cover each)")
    if instruction_language:
        evidence["instruction_language"] = _evidence(
            instruction_language, 0.9, "script",
            "request text script/vocabulary")

    # --------------------------------------------------------------- topic
    topic = text
    topic = _SIZE_RE.sub("", topic)
    topic = _POLITE_RE.sub(" ", topic)
    # purpose/audience/difficulty-range/record-type phrases are context,
    # not topic
    purpose, purpose_m = _extract_purpose(text)
    audience, audience_m = _extract_audience(text)
    diff_levels_probe, diff_m_probe = _extract_difficulties(text)
    if diff_m_probe:
        topic = topic.replace(diff_m_probe, " ")
        # "covering fundamentals to expert level": the range verb becomes
        # a leftover once the range itself is removed
        topic = re.sub(r"(?i)\b(cover(?:ing|s)?|including|containing|"
                       r"spanning)\b[\s.,;:]*$", " ", topic)
    topic = _INTENSIFIERS_RE.sub(" ", topic)
    if purpose_m:
        topic = topic.replace(purpose_m, " ")
    if audience_m:
        topic = topic.replace(audience_m, " ")
    if _CODING_QA_RE.search(text):
        topic = _CODING_QA_RE.sub(" ", topic)
    elif re.search(r"(?i)\bquestions?\s+and\s+answers?\b", text):
        topic = re.sub(r"(?i)\bwith\s+questions?\s+and\s+answers?\b", " ",
                       topic)
    topic = re.sub(r"(?i)\b(create|build|make|generate|produce|a|an|the|"
                   r"collect|gather|prepare|want|need|give|me|with|dataset|"
                   r"data\s*set|data|corpus|of|size[d]?|till|until|for|"
                   r"level|about|something|anything|regarding|please|"
                   r"detailed|solutions?|on|in)\b", " ", topic)
    topic = re.sub(r"\s+", " ", topic).strip(" .,-")
    if not topic:
        topic = language or dataset_type.replace("_", " ")
        if topic == language:
            ambiguities.append({
                "code": "topic_from_language",
                "message": "no explicit topic beyond the language name; "
                           "using the language as the topic",
                "impact": "low",
                "suggestion": "name the subject, e.g. 'Python web "
                              "programming dataset'",
            })
    generic_topic = (topic.lower() == dataset_type.replace("_", " ")
                     and dataset_type == "general" and not language)
    if topic.lower() in ("something", "anything", "me something", "it") \
            or generic_topic:
        ambiguities.append({
            "code": "missing_topic",
            "message": "the request names no usable topic",
            "impact": "high",
            "suggestion": "state the subject, e.g. 'a Python dataset' or "
                          "'Indian GK questions'",
        })
    keywords = topic_keywords(topic, dataset_type)
    if language and language not in keywords:
        keywords.insert(0, language)
    evidence["topic"] = _evidence(topic, 0.85 if topic else 0.3,
                                  "instruction", topic[:80])

    # --------------------------------------- natural language / region
    languages = list(cfg.languages.split(",")) if cfg.languages else []
    seen_lang: set[str] = set()
    languages = [lang for lang in languages
                 if lang.strip() and not (lang.strip().lower() in seen_lang
                                          or seen_lang.add(
                                              lang.strip().lower()))]
    for m in _NATLANG_RE.finditer(text):
        code = _NATLANG_MAP[m.group(1).lower()]
        if code not in seen_lang:
            seen_lang.add(code)
            languages.append(code)
    region = cfg.region or ""
    indian_context = bool(_INDIAN_CONTEXT_RE.search(text)) or region == "IN"
    if indian_context and not region:
        region = "IN"
    if indian_context and "en" not in languages:
        languages.append("en")
    if (_ANY_LANGUAGE_RE.search(text)
            or cfg.languages.strip().lower() in ("any", "all")):
        languages = []
    elif (not languages and text.isascii()
          and _ENGLISH_REQUEST_RE.search(text)):
        languages = ["en"]
        notes.append("no natural language named: keeping English text "
                     "(set languages: any to keep every language)")
        _assume("natural_language_scope", "en",
                "English request naming no language; restrict to English "
                "(languages: any collects every language)")
    language_cfg = ",".join(languages)

    # --------------------------------------------------- record types
    record_types = list(cfg.record_types)
    extracted_types = _extract_record_types(text)
    if extracted_types and "mixed" not in record_types:
        record_types = [t for t in extracted_types
                        if t not in record_types] or record_types
        notes.append("record types from instruction: "
                     + ", ".join(extracted_types))
        evidence["record_types"] = _evidence(extracted_types, 0.9,
                                             "instruction")
    # a programming language + QA phrasing stays a programming dataset
    if (language and dataset_type == "qa"
            and re.search(r"(?i)\b(programm|cod(e|ing))\b", text)):
        dataset_type = "programming"

    # --------------------------------------------------- difficulty
    difficulty_levels, diff_m = _extract_difficulties(text)
    difficulty = (",".join(difficulty_levels) if difficulty_levels
                  else cfg.difficulty)
    if diff_m:
        evidence["difficulty"] = _evidence(difficulty_levels, 0.9,
                                           "instruction", diff_m)
    elif not difficulty_levels and not cfg.difficulty:
        _assume("difficulty", "unrestricted",
                "no difficulty named; records of every level are kept "
                "(each record's own difficulty is still labelled)")

    # --------------------------------------------------- purpose / audience
    if purpose:
        evidence["purpose"] = _evidence(purpose, 0.9, "instruction",
                                        purpose_m)
    if audience:
        evidence["audience"] = _evidence(audience, 0.85, "instruction",
                                         audience_m)

    # --------------------------------------------------- constraints
    constraints = _extract_constraints(text)
    if constraints:
        evidence["constraints"] = _evidence(constraints, 0.8, "instruction")

    # --------------------------------------------------- export formats
    export_formats = list(cfg.export.formats)
    fm = _FORMATS_RE.search(text)
    if fm:
        fmts = [t.strip() for t in re.split(r"[,\s]+and[,\s]+|[,\s]+",
                                            fm.group(1)) if t.strip()]
        fmts = [f for f in fmts
                if f in ("jsonl", "json", "csv", "txt", "parquet", "arrow")]
        if fmts and "records" not in fmts:
            export_formats = fmts
            notes.append("export formats from instruction: "
                         + ", ".join(fmts))
            evidence["export_formats"] = _evidence(fmts, 0.9, "instruction",
                                                   fm.group(0))
        else:
            fm = None
    if fm is None and cfg.export.formats == ["jsonl"] and not any(
            a["field"] == "export_formats" for a in assumptions):
        _assume("export_formats", ["jsonl"],
                "no format named; jsonl is the default export format")
    if target_bytes >= 1_000_000_000 and "parquet" not in export_formats:
        export_formats.append("parquet")  # columnar for large datasets
        notes.append("large target: added parquet export format")
        _assume("export_formats_parquet", True,
                "targets >= 1 GB get a parquet export for columnar access")

    # ----------------------------------------------------- topic label
    topic_label = _topic_label(topic)
    subtopics = _subtopic_plan(topic, dataset_type, language)
    subtopic_budgets = allocate_subtopic_budgets(subtopics, target_bytes)

    # --------------------------------------------- hierarchical subtopics
    subtopic_details: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    for i, s in enumerate(subtopics):
        queries = generate_subtopic_queries(
            s, dataset_type, language, difficulty_levels, region)
        seen_queries.update(queries)
        share = subtopic_budgets.get(s, 0)
        subtopic_details.append({
            "name": s,
            "parent": topic or dataset_type,
            "difficulty": list(difficulty_levels),
            "budget": {"records": None, "bytes": share,
                       "weight": round(1.0 / len(subtopics), 4)
                       if subtopics else 1.0},
            "queries": queries,
        })

    # ----------------------------------------------------------- providers
    base_list = list(_PROVIDER_BY_TYPE.get(dataset_type,
                                           _PROVIDER_BY_TYPE["general"]))
    if language:
        # drop registries that belong to a different language ecosystem
        lang_aliases = {"csharp": "c#", "cpp": "c++", "dotnet": ".net",
                        "golang": "go"}
        lang_norm = lang_aliases.get(language, language)
        base_list = [
            x for x in base_list
            if x not in _REGISTRY_LANGUAGES
            or lang_norm in _REGISTRY_LANGUAGES[x]
            or language in _REGISTRY_LANGUAGES[x]
        ]
        # language ecosystems map to preferred sources (present or added)
        prefs = ["github", "docs", "web"]
        if language == "python":
            prefs = ["pypi", "github", "docs", "web"]
        elif language in ("javascript", "typescript", "node", "react"):
            prefs = ["npm", "github", "docs", "web"]
        base_list = _ordered(base_list, prefs)
    curated = matching_sources(topic, language)
    if curated:
        base_list = _ordered(base_list, ["reference"])
        if any(s.get("extended") for s in curated):
            base_list.append("reference_library")
    if re.search(r"(?i)common\s*crawl|web\s*archive", text):
        base_list.insert(0, "commoncrawl")
    if re.search(r"(?i)hugging\s*face|open[- ]source datasets", text):
        if "huggingface" not in base_list:
            base_list.append("huggingface")

    # ---------------------------------------------------- budget allocation
    # v0.4: ONE global raw-collection budget (target x raw_factor, capped by
    # a sane ceiling) split across providers with explicit weights — never a
    # full target per provider (which multiplied the total budget silently).
    raw_factor = 3
    global_budget = min(target_bytes * raw_factor, 20 * 1024**3)
    weights = {"pypi": 1.5, "npm": 1.5, "crates": 1.5, "nuget": 1.5,
               "maven": 1.5, "github": 1.5, "gitlab": 1.0, "huggingface": 1.0,
               "docs": 1.0, "web": 1.0, "commoncrawl": 1.0, "local": 1.0,
               "reference": 1.0, "reference_library": 1.0}
    wsum = sum(weights.get(n, 1.0) for n in base_list) or 1.0
    providers: list[ProviderPlan] = []
    budget_allocation: dict[str, int] = {}
    # collection tiers: curated references first, then search providers, then
    # long reference manuals, and package registries last unless packages or
    # APIs were asked for (they pick packages by name, so a learning dataset
    # built from them fills up with install notes).  Each tier runs only
    # while the byte target is not met.
    packages_wanted = (dataset_type == "technical_docs"
                       or bool(_PACKAGES_WANTED_RE.search(text)))
    for name in base_list:
        share = int(global_budget * weights.get(name, 1.0) / wsum)
        budget_allocation[name] = share
        tier = (0 if name == "reference" else
                2 if name == "reference_library" else
                3 if name in _REGISTRY_LANGUAGES and not packages_wanted
                else 1)
        p_opts: dict[str, Any] = {"budget_bytes": share, "tier": tier,
                                  "language": language}
        # search-driven providers receive the planner's query plan so the
        # subtopic coverage is actually executed, not just documented
        if name in ("web", "docs") and seen_queries:
            p_opts["queries"] = list(seen_queries)[:40]
        # v0.8: the docs provider only crawls seed_urls it is given, and this
        # planner never used to provide any — which is why the reported run
        # logged "docs: no seed URLs configured; skipping" and exported 0.
        # Authoritative, license-checked seeds now come from the source
        # registry, restricted by the operator's own domain policy.
        if name == "docs":
            seeds_meta = authoritative_seeds(language=language, text=text,
                                             cfg=cfg)
            if seeds_meta["seed_urls"]:
                p_opts["seed_urls"] = seeds_meta["seed_urls"]
                p_opts["source_ids"] = seeds_meta["source_ids"]
                p_opts["max_pages"] = max(int(p_opts.get("max_pages", 0)),
                                          40)
                notes.append(
                    "docs seeds: " + ", ".join(seeds_meta["source_ids"])
                    + f" ({len(seeds_meta['seed_urls'])} URLs, "
                      "license-checked allowlist)")
            else:
                notes.append(
                    "docs: no allowlisted authoritative sources for "
                    f"language={language!r}; provider will report "
                    "'misconfigured' instead of silently yielding 0")
                p_opts["no_seeds_reason"] = (
                    f"source registry has no entry for language={language!r}"
                    " (or operator domain policy excluded them all)")
        if name == "reference":
            p_opts.setdefault("license_policy", "known_licenses_only")
        providers.append(ProviderPlan(
            name=name, options=p_opts,
            rationale=_rationale(name, dataset_type, language)))

    dataset_name = _slugify(language or topic) or "dataset"
    if dataset_type not in ("general",):
        dataset_name = f"{dataset_name}-{dataset_type}"

    # --------------------------------------------------------- confidence
    # fraction of the high-value fields with confident instruction evidence
    core_fields = ("topic", "programming_language", "difficulty",
                   "record_types", "target_size", "export_formats")
    conf_vals = [evidence[f]["confidence"] for f in core_fields
                 if f in evidence]
    base_conf = (sum(conf_vals) / len(conf_vals)) if conf_vals else 0.45
    if purpose:
        base_conf = min(1.0, base_conf + 0.03)
    if region:
        base_conf = min(1.0, base_conf + 0.03)
    planner_meta = {"mode": "deterministic", "confidence": round(base_conf, 3),
                    "taxonomy_version": TAXONOMY_VERSION,
                    "llm_assisted": False}
    trusted_source_policy = {
        "license": "known_licenses_only",
        "robots": "respect",
        "quarantine_unknown_license": True,
    }

    # explicit quality wording ("high quality dataset") lifts balanced to
    # strict; disclosed in notes — never a silent change
    plan_quality = cfg.quality_profile
    if _HIGH_QUALITY_RE.search(text) and plan_quality == "balanced":
        plan_quality = "strict"
        notes.append('"high quality" requested: using strict verification '
                     'profile')

    plan = Plan(
        instruction=raw,
        dataset_name=dataset_name,
        topic=topic,
        keywords=keywords,
        dataset_type=dataset_type,
        language=language,
        target_size=target_size,
        target_bytes=target_bytes,
        providers=providers,
        export_formats=export_formats,
        budgets={"max_records": cfg.collect.max_records,
                 "provider_count": len(providers),
                 "global_raw_budget_bytes": global_budget,
                 "raw_factor": raw_factor,
                 "provider_allocation_bytes": budget_allocation},
        notes=notes,
        topic_label=topic_label,
        subtopics=subtopics,
        subtopic_budgets=subtopic_budgets,
        record_types=record_types,
        difficulty=difficulty,
        languages=language_cfg,
        region=region,
        quality_profile=plan_quality,
        plan_version=PLAN_VERSION,
        normalized_request=text,
        intent=intent,
        domain=dataset_type,
        programming_language=language,
        instruction_language=instruction_language,
        difficulty_levels=difficulty_levels,
        audience=audience,
        purpose=purpose,
        constraints=constraints,
        ambiguities=ambiguities,
        assumptions=assumptions,
        field_evidence=evidence,
        subtopic_details=subtopic_details,
        planner_meta=planner_meta,
        trusted_source_policy=trusted_source_policy,
    )
    # ------------------------------------------- plan self-validation
    # The planner never blocks dataset creation on a schema complaint; it
    # logs the violations so a broken field is visible, not silent.
    violations = validate_structured_plan(plan.structured())
    if violations:
        plan.notes.append("plan schema warnings: " + "; ".join(violations))
    return plan


def _ordered(items: list[str], order: list[str]) -> list[str]:
    """Preferred providers first (kept even if new), then the rest."""
    out = list(order)
    out += [x for x in items if x not in out]
    return out


def _rationale(provider: str, dataset_type: str, language: str) -> str:
    reasons = {
        "github": "README/docs search via GitHub API (code samples, docs)",
        "gitlab": "GitLab project search + READMEs (docs & examples)",
        "pypi": "PyPI package long descriptions (Python docs/tutorials)",
        "npm": "npm package READMEs (JS/TS docs & examples)",
        "crates": "crates.io metadata & descriptions (Rust ecosystem)",
        "nuget": "NuGet search metadata & descriptions (.NET ecosystem)",
        "maven": "Maven Central artifact metadata (JVM ecosystem)",
        "docs": "deep crawl of documentation-shaped pages (sitemap-first)",
        "web": "search-driven open web crawl for tutorials/QA content",
        "huggingface": "open dataset discovery, cards & STREAMING rows",
        "commoncrawl": "large web archive (CDX + WARC) for scale",
        "local": "user-provided local files (offline)",
        "reference": "curated, license-checked official tutorials and guides",
        "reference_library": "curated reference manuals, to fill what is left",
    }
    return reasons.get(provider, "")


def _topic_label(topic: str) -> str:
    """A short content-derived topic label (records never carry the prompt)."""
    words = [w for w in re.findall(r"[a-zA-Z0-9+#.]+", topic)
             if w.lower() not in {"containing", "includes", "including",
                                  "covers", "cover", "from", "through",
                                  "with", "examples", "knowledge"}]
    label = " ".join(words[:6]).strip()
    return (label[:60] or "general")


# package registries only make sense for their own ecosystems
_REGISTRY_LANGUAGES = {"pypi": {"python"}, "npm": {"javascript", "typescript",
                                                    "node", "react"},
                       "crates": {"rust"}, "nuget": {"c#", "csharp", ".net",
                                                     "dotnet", "f#"},
                       "maven": {"java", "kotlin", "scala", "jvm"}}
# asking for one of these makes package pages wanted, not just filler
_PACKAGES_WANTED_RE = re.compile(
    r"\b(packages?|librar(y|ies)|apis?|sdks?|frameworks?|ecosystem|pypi|"
    r"npm|crates?|nuget|maven)\b", re.IGNORECASE)

_PROVIDER_BY_TYPE: dict[str, list[str]] = {
    "programming": ["github", "gitlab", "pypi", "npm", "crates", "nuget",
                    "maven", "docs", "web"],
    "qa": ["github", "web", "huggingface", "npm"],
    "instruction": ["huggingface", "github", "web", "npm"],
    "conversational": ["huggingface", "web", "github"],
    "reasoning": ["huggingface", "web", "github"],
    "educational": ["docs", "web", "github", "huggingface"],
    "math_science": ["web", "huggingface", "docs", "github"],
    "technical_docs": ["docs", "github", "web", "pypi", "npm"],
    "general": ["web", "huggingface", "github", "npm"],
}


def apply_config_overrides(plan: Plan, cfg: Config) -> Plan:
    """Re-apply operator configuration onto a plan.

    Called both when building a fresh plan and when restoring a persisted
    plan on resume, so config changes (provider list, per-provider options,
    explicit target size) take effect on resumed jobs too.
    """
    if cfg.topic:
        plan.topic = cfg.topic
        plan.topic_label = _topic_label(cfg.topic)
        plan.keywords = topic_keywords(plan.topic, plan.dataset_type)
        # re-derive the query plan for the (possibly overridden) topic
        plan.subtopics = _subtopic_plan(plan.topic, plan.dataset_type,
                                        plan.language)
        plan.subtopic_budgets = allocate_subtopic_budgets(
            plan.subtopics, plan.target_bytes)
        _rebuild_subtopic_details(plan)
    if cfg.languages:
        plan.languages = ("" if cfg.languages.strip().lower() in ("any", "all")
                          else cfg.languages)
    if cfg.region:
        plan.region = cfg.region
    if cfg.record_types:
        plan.record_types = list(cfg.record_types)
    if cfg.difficulty:
        plan.difficulty = cfg.difficulty
        plan.difficulty_levels = [d for d in
                                  re.split(r"[,\s]+", cfg.difficulty) if d]
    if cfg.dataset_name and cfg.dataset_name != "dataset":
        plan.dataset_name = cfg.dataset_name
    if cfg.providers:
        plan.providers = [ProviderPlan(name=p) for p in cfg.providers]
    for p in plan.providers:
        extra = cfg.provider_options.get(p.name)
        if isinstance(extra, dict):
            p.options.update(extra)
    if cfg.target_size and getattr(cfg, "target_size_explicit", False):
        # explicit operator override beats an instruction-mentioned size
        try:
            plan.target_size = cfg.target_size
            plan.target_bytes = parse_size(cfg.target_size)
        except ValueError:
            pass
    return plan


def _rebuild_subtopic_details(plan: Plan) -> None:
    """Refresh subtopic_details after an override changed the subtopics."""
    difficulty = plan.difficulty_levels or [
        d for d in re.split(r"[,\s]+", plan.difficulty) if d]
    details: list[dict[str, Any]] = []
    for s in plan.subtopics:
        queries = generate_subtopic_queries(
            s, plan.dataset_type, plan.language, difficulty, plan.region)
        details.append({
            "name": s,
            "parent": plan.topic or plan.dataset_type,
            "difficulty": difficulty,
            "budget": {"records": None,
                       "bytes": plan.subtopic_budgets.get(s, 0),
                       "weight": round(1.0 / len(plan.subtopics), 4)
                       if plan.subtopics else 1.0},
            "queries": queries,
        })
    plan.subtopic_details = details


# ----------------------------------------------------------------------
# Authoritative source seeding (v0.8)
# ----------------------------------------------------------------------
def _explicit_projects(text: str) -> set[str]:
    """Ecosystem project names the *request itself* mentions.

    Used so third-party docs (pytest, mypy) can only enter the Python-language
    dataset when the user actually scoped them — package docs must not
    dominate a language curriculum.
    """
    from ..discovery.source_registry import SOURCES, _project_tokens
    low = (text or "").lower()
    names: set[str] = set()
    for src_def in SOURCES:
        for tok in _project_tokens(src_def):
            if re.search(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])",
                         low):
                names.add(tok)
    return names


def authoritative_seeds(*, language: str = "", text: str = "",
                        cfg: Config | None = None, cap: int = 40) -> dict:
    """Seed URLs for the docs provider from the license-checked registry."""
    from ..discovery.source_registry import (SCOPE_ECOSYSTEM, SCOPE_LANGUAGE,
                                             SCOPE_STDLIB, allowed_domains_for,
                                             seed_urls, sources_for)
    empty = {"seed_urls": [], "source_ids": [], "allowed_domains": []}
    lang = (language or "").strip().lower()
    if lang not in {"python", "cpython", "python3"}:
        # the registry currently curates Python sources only; other languages
        # must not silently inherit Python seeds
        return empty
    projects = _explicit_projects(text)
    scopes = [SCOPE_LANGUAGE, SCOPE_STDLIB]
    if projects:
        scopes.append(SCOPE_ECOSYSTEM)
    sources = sources_for(scopes=scopes, language="python",
                          explicit_projects=projects)
    allow = list(getattr(cfg.crawl, "allowed_domains", []) or []) if cfg else []
    deny = list(getattr(cfg.crawl, "blocked_domains", []) or []) if cfg else []
    urls = seed_urls(sources, cap=cap, allow_domains=allow, deny_domains=deny)
    return {"seed_urls": urls,
            "source_ids": [s.source_id for s in sources],
            "allowed_domains": allowed_domains_for(sources),
            "explicit_projects": sorted(projects)}


def build_plan(instruction: str, cfg: Config) -> Plan:
    plan = parse_instruction(instruction, cfg)
    return apply_config_overrides(plan, cfg)
