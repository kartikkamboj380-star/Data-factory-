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
from ..util import parse_size
from ..discovery.base import topic_keywords

_SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(tb|tib|gb|gib|mb|mib|kb|kib|b)\b", re.I)

_TYPE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("gk", re.compile(r"\b(gk|general knowledge|world knowledge|"
                      r"facts? (dataset|corpus)|trivia)\b", re.I)),
    ("qa", re.compile(r"\b(question[s]?[ -]answers?|q&a|quiz|faq|"
                      r"questions and answers)\b", re.I)),
    ("instruction", re.compile(r"\b(instruction(s)?[ -]following|"
                               r"instruct(g|ion)?|prompts?|finetun(e|ing)|"
                               r"fine[- ]tuning)\b", re.I)),
    ("conversational", re.compile(r"\b(conversation(s|al)?|dialog(ue)?|"
                                  r"chat(ting)?)\b", re.I)),
    ("reasoning", re.compile(r"\b(reasoning|chain[ -]of[ -]thought|"
                             r"step[ -]by[ -]step|logic(al)?)\b", re.I)),
    ("educational", re.compile(r"\b(educat(e|ion|ional)|tutorial(s)?|"
                               r"course(s)?|lesson(s)?|curriculum|learn(ing)?)\b",
                               re.I)),
    ("math_science", re.compile(r"\b(math(s|ematics)?|physics|chemistry|"
                                r"biology|scientific|algebra|calculus|"
                                r"geometry|statistics)\b", re.I)),
    ("technical_docs", re.compile(r"\b(documentation|docs|api reference|"
                                  r"manual|handbook|specification)s?\b", re.I)),
    ("programming", re.compile(r"\b(programm(ing|er)|cod(e|ing)|software|"
                               r"developer|source code|snippet(s)?|"
                               r"development)\b", re.I)),
]

_LANG_RE = re.compile(
    r"(?<![\w])(python|javascript|typescript|c#|csharp|c\+\+|cpp|java|"
    r"golang|rust|ruby|php|swift|kotlin|scala|sql|html|css|perl|r|matlab|"
    r"\.net|dotnet|node(?:\.js)?|react|django|flutter)(?![\w+#])", re.I)

# natural (human) language scope: "in Hindi and English", "multilingual", ...
_NATLANG_MAP = {"hindi": "hi", "english": "en", "bengali": "bn",
                "tamil": "ta", "telugu": "te", "marathi": "mr",
                "spanish": "es", "french": "fr", "german": "de",
                "arabic": "ar", "chinese": "zh", "japanese": "ja",
                "portuguese": "pt", "russian": "ru", "urdu": "ur",
                "gujarati": "gu", "kannada": "kn", "malayalam": "ml",
                "punjabi": "pa", "odia": "or", "assamese": "as"}
_NATLANG_RE = re.compile(
    r"\b(" + "|".join(_NATLANG_MAP) + r")\b", re.I)
_INDIAN_CONTEXT_RE = re.compile(
    r"\b(india(n)?|bharat|indian gk|hindustan)\b", re.I)

# package registries only make sense for their own ecosystems
_REGISTRY_LANGUAGES = {"pypi": {"python"}, "npm": {"javascript", "typescript",
                                                    "node", "react"}}

_PROVIDER_BY_TYPE: dict[str, list[str]] = {
    "programming": ["github", "pypi", "npm", "docs", "web"],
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
    # subtopic coverage plan (e.g. ["linked lists", "sorting", ...])
    subtopics: list[str] = field(default_factory=list)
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
            "languages": self.languages,
            "region": self.region,
            "quality_profile": self.quality_profile,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Plan":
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
    language_cfg = ",".join(languages)

    # ----------------------------------------------------- topic label
    topic_label = _topic_label(topic)
    subtopics = _subtopic_plan(topic, dataset_type, language)

    # ----------------------------------------------------------- providers
    base_list = list(_PROVIDER_BY_TYPE.get(dataset_type,
                                           _PROVIDER_BY_TYPE["general"]))
    if language:
        # drop registries that belong to a different language ecosystem
        base_list = [
            x for x in base_list
            if x not in _REGISTRY_LANGUAGES
            or language in _REGISTRY_LANGUAGES[x]
        ]
        # language ecosystems map to preferred sources (present or added)
        prefs = ["github", "docs", "web"]
        if language == "python":
            prefs = ["pypi", "github", "docs", "web"]
        elif language in ("javascript", "typescript", "node", "react"):
            prefs = ["npm", "github", "docs", "web"]
        base_list = _ordered(base_list, prefs)
    if re.search(r"(?i)common\s*crawl|web\s*archive", text):
        base_list.insert(0, "commoncrawl")
    if re.search(r"(?i)hugging\s*face|open[- ]source datasets", text):
        if "huggingface" not in base_list:
            base_list.append("huggingface")

    # budget sizing per provider: aim so providers together comfortably
    # exceed the target (raw shrinks through extract/clean stages).
    per_provider: dict[str, Any] = {}
    providers = []
    provider_target = max(target_bytes // 2, min(target_bytes, 50 * 1024**2))
    for name in base_list:
        opts = dict(per_provider.get(name, {}))
        opts.setdefault("budget_bytes", provider_target)
        providers.append(ProviderPlan(
            name=name, options=opts,
            rationale=_rationale(name, dataset_type, language)))

    # ------------------------------------------------------------- export
    export_formats = list(cfg.export.formats)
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
                 "provider_count": len(providers)},
        notes=notes,
        topic_label=topic_label,
        subtopics=subtopics,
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
        "pypi": "PyPI package long descriptions (Python docs/tutorials)",
        "npm": "npm package READMEs (JS/TS docs & examples)",
        "docs": "deep crawl of documentation-shaped pages (sitemap-first)",
        "web": "search-driven open web crawl for tutorials/QA content",
        "huggingface": "open dataset discovery & dataset cards",
        "commoncrawl": "large web archive (CDX + WARC) for scale",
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


def _subtopic_plan(topic: str, dataset_type: str,
                   language: str) -> list[str]:
    """A small coverage plan: subtopics inferred from the instruction."""
    text = topic.lower()
    known: dict[str, list[str]] = {
        "programming": ["data structures", "algorithms", "functions",
                        "classes and objects", "error handling",
                        "standard library", "debugging", "best practices"],
        "gk": ["history", "geography", "polity", "science", "culture",
               "current affairs"],
        "math_science": ["arithmetic", "algebra", "geometry", "calculus",
                         "statistics"],
        "qa": ["factual questions", "explanations", "comparisons",
               "how-to"],
        "general": ["tutorials", "concepts", "examples", "reference"],
    }
    subs = list(known.get(dataset_type, known["general"]))
    # explicit "covering X, Y and Z" lists
    m = re.search(r"(?:cover(?:ing|s)?|includes?|containing)\s+(.+)$", text)
    if m:
        explicit = [s.strip(" .,") for s in re.split(r",| and |/", m.group(1))
                    if 3 < len(s.strip(" .,")) < 40]
        subs = explicit[:8] or subs
    return subs[:8]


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
        plan.languages = cfg.languages
    if cfg.region:
        plan.region = cfg.region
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
