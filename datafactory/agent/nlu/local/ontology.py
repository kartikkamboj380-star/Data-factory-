"""Layer 3 — topic/subtopic ontology + synonym dictionary (versioned).

A maintained ontology, not a learned classifier: request understanding needs
explicit intent/slot vocabulary and labelled examples (mission Part A).  Every
match carries the surface form that produced it, so the plan can show evidence.

``ONTOLOGY_VERSION`` is part of the plan's identity: fixtures and caches are
keyed on it, so changing the ontology invalidates cached plans instead of
quietly serving stale understanding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .tokens import closest, normalize, phrase_hits, tokenize

ONTOLOGY_VERSION = "2026.12.1"


@dataclass(frozen=True)
class Topic:
    """One canonical subject with aliases, language binding and exclusions."""

    topic_id: str
    label: str
    domain: str
    aliases: tuple[str, ...] = ()
    programming_language: str = ""
    subtopics: tuple[str, ...] = ()
    excluded_phrases: tuple[str, ...] = ()
    #: subtopics that are *not* implied unless the request says so
    needs_explicit_scope: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def all_aliases(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.label, *self.aliases)))


# --------------------------------------------------------------------------
# programming-language topics: the alias lists are what stop "C#" requests
# being answered with Python material.
# --------------------------------------------------------------------------
PYTHON = Topic(
    topic_id="python",
    label="Python programming",
    domain="programming",
    programming_language="python",
    aliases=("python", "cpython", "python 3", "python3", "python language",
             "paythan", "paithon",
             "the python programming language", "python programming",
             "\u092a\u093e\u092f\u0925\u0928",
             "async python", "python asyncio", "type hints", "typing",
             "decorators", "generators", "comprehensions", "dataclasses",
             "virtualenv", "virtual environment", "pip", "poetry", "pytest",
             "mypy", "duck typing", "gil", "metaclasses", "context manager"),
    subtopics=("syntax and fundamentals", "data types and operators",
               "control flow", "functions", "collections", "strings",
               "modules and imports", "exceptions", "file handling",
               "comprehensions", "iterators and generators", "decorators",
               "oop and inheritance", "dataclasses", "dunder methods",
               "type hints and generics", "virtual environments", "packaging",
               "testing", "debugging and logging", "asyncio and concurrency",
               "metaclasses and descriptors", "standard library",
               "performance and memory", "security"),
    excluded_phrases=("pypi package marketing", "package download counts",
                      "unrelated business data", "job postings",
                      "python 2 only", "python the snake"),
    needs_explicit_scope=("packaging",),
    tags=("language",),
)

CSHARP = Topic(
    topic_id="csharp",
    label="C# programming",
    domain="programming",
    programming_language="c#",
    aliases=("c#", "c sharp", "csharp", "c-sharp", "cs", ".net", "dotnet",
             "\u0938\u0940#",
             "asp.net", "entity framework", "linq", "nuget"),
    subtopics=("language basics", "types and variables", "control flow",
               "methods", "classes and objects", "interfaces", "generics",
               "collections", "linq", "async and await", "exception handling",
               "dependency injection", "asp.net core", "entity framework",
               "unit testing", "nuget and packaging"),
    tags=("language",),
)

RUST = Topic(
    topic_id="rust",
    label="Rust programming",
    domain="programming",
    programming_language="rust",
    aliases=("rust", "rustlang", "rust language", "cargo", "crates",
             "\u0930\u0938\u094d\u091f",
             "ownership", "borrowing", "lifetimes", "traits",
             "unsafe rust"),
    subtopics=("syntax and basics", "ownership and borrowing", "lifetimes",
               "structs and enums", "traits", "error handling", "generics",
               "collections", "iterators", "concurrency", "async rust",
               "cargo and crates.io", "macros", "unsafe rust", "testing"),
    excluded_phrases=("rust news", "rust newsletter", "rust conference",
                      "rust jobs", "crates.io marketing"),
    tags=("language",),
)

CPP = Topic(
    topic_id="cpp",
    label="C++ programming",
    domain="programming",
    programming_language="c++",
    aliases=("c++", "cpp", "c plus plus", "cplusplus", "std", "stl",
             "smart pointers", "raii"),
    subtopics=("syntax and basics", "pointers and memory", "classes and raii",
               "templates", "stl containers", "move semantics",
               "concurrency", "modern c++", "testing", "performance"),
    tags=("language",),
)

JAVA = Topic(
    topic_id="java",
    label="Java programming",
    domain="programming",
    programming_language="java",
    aliases=("java", "spring boot", "jvm", "maven", "gradle",
             "\u091c\u093e\u0935\u093e"),
    subtopics=("syntax and basics", "oop", "collections", "generics",
               "streams and lambdas", "concurrency", "jvm and memory",
               "spring framework", "unit testing", "build tools"),
    tags=("language",),
)

JAVASCRIPT = Topic(
    topic_id="javascript",
    label="JavaScript programming",
    domain="programming",
    programming_language="javascript",
    aliases=("javascript", "js", "ecmascript", "node.js", "nodejs", "react",
             "typescript", "ts", "npm"),
    subtopics=("syntax and fundamentals", "dom and browser apis",
               "async and promises", "es6+ features", "node.js", "modules",
               "testing", "tooling"),
    tags=("language",),
)

TYPESCRIPT = Topic(
    topic_id="typescript",
    label="TypeScript programming",
    domain="programming",
    programming_language="typescript",
    aliases=("typescript", "ts", "type system", "tsconfig"),
    subtopics=("basics", "types and inference", "generics", "utilities",
               "modules", "decorators", "testing", "tooling"),
    tags=("language",),
)

GO = Topic(
    topic_id="go",
    label="Go programming",
    domain="programming",
    programming_language="go",
    aliases=("golang", "go", "go language", "go programming", "goroutine",
             "channels", "go data", "go dataset", "go corpus", "go tutorial",
             "go tutorials", "go course", "go examples", "go concepts",
             "learn go", "go code", "go concurrency", "go modules"),
    subtopics=("syntax and basics", "types and structs", "interfaces",
               "errors", "goroutines", "channels", "context", "modules",
               "testing", "concurrency patterns"),
    tags=("language",),
)

SQL = Topic(
    topic_id="sql",
    label="SQL and relational databases",
    domain="programming",
    programming_language="sql",
    aliases=("sql", "postgres", "postgresql", "mysql", "sqlite", "database",
             "dbms", "queries", "joins"),
    subtopics=("select basics", "joins", "aggregations", "subqueries",
               "indexes", "transactions", "window functions",
               "database design", "query optimization"),
    tags=("language",),
)

MACHINE_LEARNING = Topic(
    topic_id="machine-learning",
    label="Machine learning",
    domain="programming",
    aliases=("machine learning", "ml", "deep learning", "neural network",
             "pytorch", "tensorflow", "scikit-learn", "nlp", "llm",
             "fine-tuning", "supervised learning", "reinforcement learning"),
    subtopics=("linear models", "tree ensembles", "neural networks", "cnn",
               "rnn and transformers", "training and evaluation",
               "feature engineering", "model deployment", "nlp",
               "computer vision", "reinforcement learning"),
    tags=("field",),
)

DATA_SCIENCE = Topic(
    topic_id="data-science",
    label="Data science",
    domain="programming",
    aliases=("data science", "data analysis", "pandas", "numpy",
             "matplotlib", "jupyter", "statistics", "data wrangling"),
    subtopics=("data cleaning", "exploratory analysis", "statistics",
               "visualisation", "pandas", "sql for analysts",
               "reproducible notebooks"),
    tags=("field",),
)

CYBERSECURITY = Topic(
    topic_id="cybersecurity",
    label="Cybersecurity",
    domain="technical_docs",
    aliases=("cybersecurity", "cyber security", "information security",
             "penetration testing", "ethical hacking", "appsec",
             "vulnerability", "cryptography"),
    subtopics=("network fundamentals", "threat models", "web security",
               "authentication and authorization", "cryptography basics",
               "secure coding", "incident response", "vulnerability management"),
    tags=("field",),
)

WEB_DEV = Topic(
    topic_id="web-development",
    label="Web development",
    domain="programming",
    aliases=("web development", "web dev", "frontend", "backend", "html",
             "css", "rest api", "http", "django", "flask", "fastapi"),
    subtopics=("html and css", "javascript in the browser", "http and rest",
               "server-side rendering", "authentication", "databases",
               "deployment", "testing"),
    tags=("field",),
)

INDIAN_GK = Topic(
    topic_id="indian-gk",
    label="Indian general knowledge",
    domain="gk",
    aliases=("indian gk", "india gk", "general knowledge india",
             "indian general knowledge", "bharat", "indian geography",
             "indian history", "indian constitution", "indian polity",
             "indian economy"),
    subtopics=("indian geography", "indian history", "constitution and polity",
               "indian economy", "science and technology", "indian culture",
               "environment", "sports", "current affairs"),
    tags=("knowledge",),
)

GENERAL_KNOWLEDGE = Topic(
    topic_id="general-knowledge",
    label="General knowledge",
    domain="gk",
    aliases=("gk", "general knowledge", "world knowledge", "trivia",
             "facts", "current affairs"),
    subtopics=("geography", "history", "civics", "economy",
               "science and technology", "culture", "sports",
               "world affairs"),
    tags=("knowledge",),
)

MATH = Topic(
    topic_id="math",
    label="Mathematics",
    domain="math_science",
    aliases=("math", "maths", "mathematics", "algebra", "calculus",
             "geometry", "trigonometry", "statistics", "probability",
             "linear algebra", "discrete math"),
    subtopics=("arithmetic", "pre-algebra", "algebra", "geometry",
               "trigonometry", "calculus", "linear algebra", "probability",
               "statistics", "discrete mathematics", "proofs"),
    tags=("field",),
)

HISTORY = Topic(
    topic_id="history",
    label="History",
    domain="history",
    aliases=("history", "ancient history", "medieval history",
             "modern history", "world war"),
    subtopics=("ancient history", "medieval history", "early modern history",
               "modern history", "political history",
               "social and economic history", "historiography"),
    tags=("field",),
)

PHYSICS = Topic(
    topic_id="physics", label="Physics", domain="math_science",
    aliases=("physics", "mechanics", "thermodynamics", "quantum",
             "electromagnetism"),
    subtopics=("kinematics", "forces and motion", "energy", "thermodynamics",
               "waves and optics", "electricity and magnetism", "modern physics"),
    tags=("field",),
)

BIOLOGY = Topic(
    topic_id="biology", label="Biology", domain="math_science",
    aliases=("biology", "cell biology", "genetics", "ecology",
             "photosynthesis", "human anatomy"),
    subtopics=("cell structure", "genetics", "evolution", "ecology",
               "human anatomy", "plant biology"),
    tags=("field",),
)

ENGLISH = Topic(
    topic_id="english", label="English language and grammar",
    domain="educational",
    aliases=("english grammar", "english language", "english vocabulary",
             "english comprehension", "english"),
    subtopics=("parts of speech", "tenses", "sentence structure",
               "vocabulary", "comprehension", "writing"),
    tags=("field",),
)

INTERVIEW = Topic(
    topic_id="interview-prep", label="Interview preparation",
    domain="educational",
    aliases=("interview questions", "interview prep", "interview preparation",
             "placement questions", "hr questions"),
    subtopics=("data structures", "algorithms", "system design",
               "aptitude", "behavioural questions"),
    tags=("knowledge",),
)

COMPETITIVE_EXAMS = Topic(
    topic_id="competitive-exams", label="Competitive exam preparation",
    domain="educational",
    aliases=("upsc", "ssc", "banking exam", "cat exam", "gate", "jee", "neet",
             "government exam", "competitive exam", "reasoning"),
    subtopics=("quantitative aptitude", "logical reasoning",
               "general awareness", "english comprehension",
               "previous year questions"),
    tags=("knowledge",),
)

TOPICS: tuple[Topic, ...] = (
    PYTHON, CSHARP, RUST, CPP, JAVA, JAVASCRIPT, TYPESCRIPT, GO, SQL,
    MACHINE_LEARNING, DATA_SCIENCE, CYBERSECURITY, WEB_DEV, INDIAN_GK,
    GENERAL_KNOWLEDGE, MATH, HISTORY, PHYSICS, BIOLOGY, ENGLISH, INTERVIEW,
    COMPETITIVE_EXAMS,
)

BY_ID = {t.topic_id: t for t in TOPICS}

#: vocabulary used for disclosed whole-word spelling correction
CORRECTABLE = tuple(sorted({
    "python", "rust", "java", "javascript", "typescript", "golang",
    "dataset", "data", "beginner", "beginners", "advanced", "intermediate",
    "expert", "examples", "exercise", "exercises", "tutorial", "tutorials",
    "questions", "answers", "programming", "collection", "collect",
    "concepts", "documentation", "code", "coding", "asyncio", "generators",
    "decorators", "metaclasses", "typing", "packaging", "history",
    "geography", "physics", "biology", "mathematics", "statistics",
    "cybersecurity", "machine", "learning", "interview", "practice",
    "general", "knowledge", "curriculum", "solution", "solutions",
}))

# --------------------------------------------------------------------------
# slot vocabularies
# --------------------------------------------------------------------------
DIFFICULTY_WORDS: dict[str, tuple[str, ...]] = {
    "beginner": ("beginner", "beginners", "basic", "basics", "foundation",
                 "foundations", "intro", "introduction", "introductory",
                 "start", "starting", "scratch", "zero", "newbie", "novice",
                 "101", "step by step", "basic se", "basic", "shuru",
                 "nothing", "never coded",
                 "bunyaadi", "\u092c\u0941\u0928\u093f\u092f\u093e\u0926\u0940",
                 "nviin", "\u0928\u0935\u0940\u0928",
                 "\u092a\u094d\u0930\u093e\u0930\u0902\u092d\u093f\u0915"),
    "intermediate": ("intermediate", "intermedia", "medium", "moderate",
                     "mid-level", "mid level", "practitioner", "madhyam"),
    "advanced": ("advanced", "advance", "expert", "experts", "mastery",
                 "master", "deep", "deep dive", "senior", "pro",
                 "professional", "guru", "power user", "adhunatam",
                 "उन्नत"),
}

#: range expressions that mean "every level"
DIFFICULTY_RANGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("zero to expert", ("beginner", "intermediate", "advanced", "expert")),
    ("beginner to expert", ("beginner", "intermediate", "advanced", "expert")),
    ("beginner to advanced", ("beginner", "intermediate", "advanced")),
    ("beginners to advanced", ("beginner", "intermediate", "advanced")),
    ("basic to advanced", ("beginner", "intermediate", "advanced")),
    ("beginner through advanced", ("beginner", "intermediate", "advanced")),
    ("beginner se advanced", ("beginner", "intermediate", "advanced")),
    ("basic se advanced", ("beginner", "intermediate", "advanced")),
    ("basic se advance", ("beginner", "intermediate", "advanced")),
    ("shuru se advanced", ("beginner", "intermediate", "advanced")),
    ("zero se expert", ("beginner", "intermediate", "advanced", "expert")),
    ("from scratch to advanced", ("beginner", "intermediate", "advanced")),
    ("intro to advanced", ("beginner", "intermediate", "advanced")),
    ("naye se advanced", ("beginner", "intermediate", "advanced")),
)

CONTENT_TYPE_WORDS: dict[str, tuple[str, ...]] = {
    "explanations": ("explanation", "explanations", "explained", "explain",
                     "concept", "concepts", "theory", "why", "samjhao",
                     "samjhaye", "explanations"),
    "tutorials": ("tutorial", "tutorials", "guide", "guides", "course",
                  "courses", "lesson", "lessons", "walkthrough",
                  "step by step", "curriculum", "syllabus"),
    "coding_examples": ("example", "examples", "code example", "code samples",
                        "sample code", "snippet", "snippets", "demo",
                        "demos", "program", "programs", "programme"),
    "coding_questions": ("coding question", "coding questions",
                         "practice problem", "practice problems",
                         "coding challenge", "problems", "questions",
                         "solve", "solutions", "solved examples"),
    "exercises": ("exercise", "exercises", "practice", "drill", "drills",
                  "homework", "assignment", "assignments", "tasks",
                  "hands on", "lab", "labs", "workshop"),
    "documentation": ("documentation", "docs", "reference", "manual",
                      "specification", "api reference", "cheatsheet",
                      "cheat sheet"),
    "qa": ("q&a", "qa", "question and answer", "questions and answers",
           "faq", "faqs", "interview questions"),
    "mcq": ("mcq", "mcqs", "multiple choice", "multi choice", "quiz",
            "objective questions"),
    "facts": ("facts", "trivia", "gk", "general knowledge", "one liner"),
    "projects": ("project", "projects", "mini project", "capstone",
                 "build an app", "practical project"),
}

TASK_WORDS: dict[str, tuple[str, ...]] = {
    "create_dataset": ("create", "build", "make", "generate", "collect",
                       "gather", "prepare", "compile", "banao", "banaye",
                       "banaiye", "create karo", "collect karo",
                       "इकट्ठा", "संग्रह"),
    "expand_dataset": ("more", "additional", "expand", "extend", "top up",
                       "add to"),
    "audit_dataset": ("audit", "validate", "check quality", "inspect",
                      "deduplicate", "clean up"),
}

QUALITY_WORDS: dict[str, tuple[str, ...]] = {
    "high": ("high quality", "quality data", "verified", "carefully reviewed",
             "accurate", "clean data", "best quality", "acchi quality",
             "high-quality"),
    "low": ("fast", "quick", "rough", "as much as possible", "bulk",
             "any quality", "jaldi"),
}

#: scope exclusions a request may state ("not general Rust news")
EXCLUSION_MARKERS = ("not ", "no ", "without ", "exclude", "avoid",
                     "skip", "ignore", "only ", "strictly ", "nahi",
                     "mat karo", "ke alawa")

PURPOSE_WORDS: dict[str, tuple[str, ...]] = {
    "ai_training": ("ai training", "llm training", "model training",
                    "fine-tuning", "finetune", "rag", "embedding",
                    "train a model"),
    "learning": ("learn", "learning", "study", "practice", "prepare",
                 "exam", "interview", "seekhna", "padhai"),
    "teaching": ("teach", "teaching", "course material", "classroom",
                 "syllabus", "curriculum"),
    "benchmarking": ("benchmark", "evaluation", "eval set", "test set"),
}


@dataclass
class TopicMatch:
    """A resolved topic plus the evidence that resolved it."""

    topic: Topic
    score: float
    method: str
    surface: str
    subtopic_hits: list[str] = field(default_factory=list)
    competing: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"topic_id": self.topic.topic_id, "label": self.topic.label,
                "score": round(self.score, 3), "method": self.method,
                "surface": self.surface,
                "subtopic_hits": self.subtopic_hits[:6],
                "competing": [[c, round(s, 3)] for c, s in self.competing[:3]]}


def _alias_surface(text: str, topic: Topic) -> tuple[float, str]:
    """Exact/whole-word alias evidence for a topic."""
    hits = phrase_hits(text, topic.all_aliases())
    if not hits:
        return 0.0, ""
    longest = max(hits, key=len)
    # multi-word aliases and language names are strong evidence
    weight = 1.0 if " " in longest else 0.92
    if longest in ("c", "go", "r", "ml", "ts", "js", "sql"):
        weight = 0.75            # short/ambiguous tokens need context
    return weight, longest


#: words that describe the *shape* of the deliverable, never the subject:
#: they must not create topic evidence ("dataset" ~ "database")
_SHAPE_WORDS = frozenset("""
data dataset datasets corpus collection examples sample samples questions
question answers answer tutorial tutorials exercise exercises code coding
material materials content topics topic level levels beginner beginners
advanced intermediate expert guide guides docs documentation reference
""".split())


def _fuzzy_topic(text: str, topic: Topic) -> tuple[float, str]:
    """Typo-tolerant alias match against *single-word* aliases only.

    Deliberately narrow: multi-word aliases give partial-ratio matches their
    score ("concepts" loosely resembling "javascript programming"), which would
    let a runner-up topic masquerade as an answer.  Strict global alignment on
    single words only, and the result stays below any exact alias hit.
    """
    singletons = [a for a in topic.all_aliases()
                  if " " not in a and len(a) >= 4]
    best, best_surface = 0.0, ""
    for tok in tokenize(text):
        if len(tok) < 5 or not tok.isascii() or tok in _SHAPE_WORDS:
            continue
        near = closest(tok, singletons, cutoff=0.86, strict=True)
        if near and near[0][1] > best:
            best, best_surface = near[0][1] * 0.85, tok
    return best, best_surface


def match_topics(text: str, *, allow_fuzzy: bool = True,
                 limit: int = 3) -> list[TopicMatch]:
    """Rank topics by evidence; ambiguity is preserved, not suppressed.

    ``competing`` carries the runner-up so the caller can decide whether the
    topic is certain enough to collect against.
    """
    scored: list[TopicMatch] = []
    for topic in TOPICS:
        score, surface = _alias_surface(text, topic)
        method = "alias"
        if score == 0.0 and allow_fuzzy:
            score, surface = _fuzzy_topic(text, topic)
            method = "fuzzy"
        if score <= 0:
            continue
        hits = phrase_hits(text, topic.subtopics)
        scored.append(TopicMatch(topic=topic, score=min(1.0, score),
                                method=method, surface=surface,
                                subtopic_hits=hits))
    scored.sort(key=lambda m: (-m.score, m.topic.topic_id))
    if len(scored) > 1:
        runner = [(m.topic.topic_id, m.score) for m in scored[1:limit]]
        for m in scored[:limit]:
            m.competing = runner
    return scored[:limit]


def topics_with_language() -> dict[str, Topic]:
    return {t.programming_language: t for t in TOPICS
            if t.programming_language}


def subtopics_for(topic_id: str) -> tuple[str, ...]:
    topic = BY_ID.get(topic_id)
    return topic.subtopics if topic else ()


def exclusions_for(topic_id: str) -> tuple[str, ...]:
    topic = BY_ID.get(topic_id)
    return topic.excluded_phrases if topic else ()


def domain_of(topic_id: str) -> str:
    topic = BY_ID.get(topic_id)
    return topic.domain if topic else "general"


def expand_difficulty_words(text: str) -> Sequence[str]:
    """Ordered difficulty vocabulary (ranges first, so they win)."""
    return [p for p, _ in DIFFICULTY_RANGES] + [
        w for ws in DIFFICULTY_WORDS.values() for w in ws]
