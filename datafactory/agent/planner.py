"""Requirement understanding & planning.

Turns a free-form instruction such as

    "Create a 100 GB Python dataset containing beginner-to-advanced
     programming knowledge, source code, tutorials, questions and answers"

into a concrete, executable ``Plan``: topic, dataset type, target size,
provider strategy with per-provider options, budgets and export formats.

The parser is deterministic and always works (no model required).  When an
LLM backend is configured, the plan is *refined* through real tool/function
calling (see tools.py) — the engines stay the source of truth either way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..config import Config
from ..discovery.base import topic_keywords
from ..discovery.reference_sources import matching_sources
from ..util import parse_size

_SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(tb|tib|gb|gib|mb|mib|kb|kib|b)\b", re.IGNORECASE)

_TYPE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("gk", re.compile(r"\b(gk|general knowledge|world knowledge|"
                      r"facts? (dataset|corpus)|trivia)\b", re.IGNORECASE)),
    ("qa", re.compile(r"\b(question[s]?[ -]answers?|q&a|quiz|faq|"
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
    ("math_science", re.compile(r"\b(math(s|ematics)?|physics|chemistry|"
                                r"biology|scientific|algebra|calculus|"
                                r"geometry|statistics)\b", re.IGNORECASE)),
    ("technical_docs", re.compile(r"\b(documentation|docs|api reference|"
                                  r"manual|handbook|specification)s?\b", re.IGNORECASE)),
    ("programming", re.compile(r"\b(programm(ing|er)|cod(e|ing)|software|"
                               r"developer|source code|snippet(s)?|"
                               r"development)\b", re.IGNORECASE)),
]

_LANG_RE = re.compile(
    r"(?<![\w])(python|javascript|typescript|c#|csharp|c\+\+|cpp|java|"
    r"golang|rust|ruby|php|swift|kotlin|scala|sql|html|css|perl|r|matlab|"
    r"\.net|dotnet|node(?:\.js)?|react|django|flutter)(?![\w+#])", re.IGNORECASE)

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
    r"\b(create|make|build|collect|generate|gather|prepare|get|give)\b", re.IGNORECASE)
_INDIAN_CONTEXT_RE = re.compile(
    r"\b(india(n)?|bharat|indian gk|hindustan)\b", re.IGNORECASE)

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
        }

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
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "dataset"


def parse_instruction(instruction: str,
                      cfg: Config | None = None) -> Plan:
    """Deterministic instruction -> Plan parsing."""
    cfg = cfg or Config()
    text = instruction.strip()
    notes: list[str] = []

    # ------------------------------------------------------- target size
    target_size = cfg.target_size
    m = _SIZE_RE.search(text)
    if m:
        target_size = f"{m.group(1)} {m.group(2).upper()}"
    try:
        target_bytes = parse_size(target_size)
    except ValueError:
        target_bytes = parse_size("100 MB")
        notes.append(f"could not parse size {target_size!r}; using 100 MB")

    # ------------------------------------------------------- dataset type
    dataset_type = "general"
    for dtype, pattern in _TYPE_PATTERNS:
        if pattern.search(text):
            dataset_type = dtype
            break

    # ------------------------------------------------------------ language
    language = ""
    lm = _LANG_RE.search(text)
    if lm:
        language = lm.group(0).lower()
        # a programming language without an explicit type means programming
        if dataset_type == "general" and language in (
                "python", "javascript", "typescript", "c#", "csharp", "c++",
                "cpp", "java", "golang", "rust", "ruby", "php", "swift",
                "kotlin", "scala", "perl", "matlab"):
            dataset_type = "programming"

    # --------------------------------------------------------------- topic
    topic = text
    topic = _SIZE_RE.sub("", topic)
    topic = re.sub(r"(?i)\b(create|build|make|generate|produce|a|an|the|"
                   r"dataset|data\s*set|corpus|of|size[d]?)\b", " ", topic)
    topic = re.sub(r"\s+", " ", topic).strip(" .,-")
    if not topic:
        topic = language or dataset_type.replace("_", " ")
    keywords = topic_keywords(topic, dataset_type)
    if language and language not in keywords:
        keywords.insert(0, language)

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
    language_cfg = ",".join(languages)

    # ----------------------------------------------------- topic label
    topic_label = _topic_label(topic)
    subtopics = _subtopic_plan(topic, dataset_type, language)
    subtopic_budgets = allocate_subtopic_budgets(subtopics, target_bytes)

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
        providers.append(ProviderPlan(
            name=name, options={"budget_bytes": share, "tier": tier,
                                "language": language},
            rationale=_rationale(name, dataset_type, language)))

    # ------------------------------------------------------------- export
    # -------------------------------------- record types / difficulty / formats
    record_types = list(cfg.record_types)
    m = re.search(r"(?i)\brecord\s*types?\b[:\s]*([a-z_,\s]+)", text)
    if not m:
        m = re.search(r"(?i)\bwith\s+([a-z_,\s]+?)\s+records?\b", text)
    if m:
        known = {"qa", "question", "answering", "code", "coding", "explanation",
                 "explanations", "tutorial", "tutorials", "document",
                 "documents", "docs", "gk", "math", "reasoning",
                 "instruction", "instructions", "conversation", "summary",
                 "summaries"}
        aliases = {"question": "qa", "answering": "qa", "coding": "code",
                   "explanations": "explanation", "tutorials": "tutorial",
                   "documents": "document", "docs": "document",
                   "instructions": "instruction", "summaries": "summary"}
        requested = [t.strip() for t in re.split(r"[,\s]+", m.group(1))
                     if t.strip() and t.strip() in known]
        requested = [aliases.get(t, t) for t in requested]
        if requested and "mixed" not in record_types:
            record_types = requested
            notes.append("record types from instruction: "
                         + ", ".join(record_types))
    difficulty = cfg.difficulty
    dm = re.search(r"(?i)\b(beginner|intermediate|advanced|expert)\s+"
                   r"difficulty", text) or \
        re.search(r"(?i)difficulty\s*[:=]\s*(beginner|intermediate|advanced|"
                   r"expert)", text)
    if dm:
        difficulty = (dm.group(1) or dm.group(2) or "").lower()

    export_formats = list(cfg.export.formats)
    fm = re.search(r"(?i)\bas\s+((?:jsonl|json|csv|txt|parquet|arrow)"
                   r"(?:[\s,]+and[\s,]+(?:jsonl|json|csv|txt|parquet|arrow))*)"
                   r"\b", text)
    if fm:
        fmts = [t.strip() for t in re.split(r"[\s,]+and[\s,]+|[\s,]+",
                                            fm.group(1)) if t.strip()]
        if fmts:
            export_formats = fmts
            notes.append("export formats from instruction: "
                         + ", ".join(fmts))
    if target_bytes >= 1_000_000_000 and "parquet" not in export_formats:
        export_formats.append("parquet")  # columnar for large datasets
        notes.append("large target: added parquet export format")

    dataset_name = _slugify(language or topic) or "dataset"
    if dataset_type not in ("general",):
        dataset_name = f"{dataset_name}-{dataset_type}"

    return Plan(
        instruction=text,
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
        quality_profile=cfg.quality_profile,
    )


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


# --------------------------------------------------------------------
# Subtopic taxonomies.  Examples of the planner adapting to a subject — the
# generic planner below handles ANY topic not listed here (explicit
# "covering X, Y" lists and keyword buckets always win over these defaults).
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
}

# keyword buckets for topics without a curated taxonomy: map instruction
# nouns to generic-but-useful coverage axes
_GENERIC_TAXONOMY = [
    "fundamentals and concepts", "core techniques", "tools and workflow",
    "examples and practice", "common problems and solutions",
    "reference and terminology", "intermediate topics", "advanced topics",
]


def _subtopic_plan(topic: str, dataset_type: str,
                   language: str) -> list[str]:
    """Coverage plan for a topic: curated taxonomy > explicit list > generic.

    Explicit "covering X, Y and Z" lists in the instruction always win.
    """
    text = topic.lower()
    # 1) explicit list in the instruction
    m = re.search(r"(?:cover(?:ing|s)?|includes?|containing)\s+(.+)$", text)
    if m:
        explicit = [s.strip(" .,") for s in re.split(r",| and |/",
                                                     m.group(1))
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
    if cfg.languages:
        plan.languages = ("" if cfg.languages.strip().lower() in ("any", "all")
                          else cfg.languages)
    if cfg.region:
        plan.region = cfg.region
    if cfg.record_types:
        plan.record_types = list(cfg.record_types)
    if cfg.difficulty:
        plan.difficulty = cfg.difficulty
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


def build_plan(instruction: str, cfg: Config) -> Plan:
    plan = parse_instruction(instruction, cfg)
    return apply_config_overrides(plan, cfg)
