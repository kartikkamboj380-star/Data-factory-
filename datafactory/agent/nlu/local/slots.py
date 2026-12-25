"""Layer 4 — intent + slot extraction with per-field confidence.

Every slot is a :class:`Slot` carrying ``value``, ``confidence`` and the
``evidence`` surface forms that produced it.  A slot with no evidence is
returned empty with confidence 0.0 — the understander then either asks a
clarifying question or records the value as an explicit assumption.  Silently
guessing is the failure mode this module exists to prevent (mission Part A).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .ontology import (CONTENT_TYPE_WORDS, DIFFICULTY_RANGES,
                       DIFFICULTY_WORDS, EXCLUSION_MARKERS, ONTOLOGY_VERSION,
                       PURPOSE_WORDS, QUALITY_WORDS, TASK_WORDS, BY_ID,
                       TopicMatch, match_topics)
from .tokens import correct_tokens, normalize, phrase_hits, tokenize

SLOT_EXTRACTOR_VERSION = ONTOLOGY_VERSION

_SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(tb|gb|mb|kb|b|gib|mib|kib)\b", re.IGNORECASE)
_SIZE_SUFFIX = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3,
                "tb": 1024**4, "kib": 1024, "mib": 1024**2, "gib": 1024**3,
                "tib": 1024**4}
_RECORD_COUNT_RE = re.compile(
    r"(\d[\d,]*)\s*(?:records?|rows?|samples?|examples?|qns?|questions?)\b",
    re.IGNORECASE)
_NUMBER_ONLY_RE = re.compile(r"\b(\d[\d,]{2,})\b")

#: requests written in a specific natural language for the *content*
CONTENT_LANG_WORDS = {
    "hindi": "hi", "हिंदी": "hi", "hindi me": "hi", "hindi mein": "hi",
    "hindi mai": "hi", " hindi": "hi", "urdu": "ur", "english": "en",
    "अंग्रेज़ी": "en", "marathi": "mr", "bengali": "bn", "tamil": "ta",
    "telugu": "te", "gujarati": "gu", "kannada": "kn", "malayalam": "ml",
    "punjabi": "pa", "spanish": "es", "french": "fr", "german": "de",
    "japanese": "ja", "chinese": "zh", "arabic": "ar", "sanskrit": "sa",
}
_ANY_LANG = re.compile(r"\b(multi-?lingual|any language|all languages)\b",
                       re.IGNORECASE)
_REGION_WORDS = {
    "india": "IN", "indian": "IN", "bharat": "IN", "भारत": "IN",
    "usa": "US", "united states": "US", "us gk": "US", "uk": "GB",
    "britain": "GB", "europe": "EU", "china": "CN", "japan": "JP",
    "world": "GLOBAL", "global": "GLOBAL", "international": "GLOBAL",
}
_SOURCE_PREF_WORDS = {
    "official docs": "docs", "official documentation": "docs",
    "documentation": "docs", "python docs": "docs", "github": "github",
    "gitlab": "gitlab", "pypi": "pypi", "npm": "npm", "crates": "crates",
    "hugging face": "huggingface", "huggingface": "huggingface",
    "pep": "docs", "peps": "docs", "textbook": "docs",
    "research paper": "web", "stack overflow": "web",
    "curated": "reference", "reviewed": "reference",
}
_CLARIFY_MARKERS = ("something", "anything", "random", "whatever",
                    "not sure", "topics", "stuff")
_EXCLUDE_RE = re.compile(
    r"(?i)\b(?:not|no|without|exclude|avoid|skip|ignore)\s+"
    r"([a-z0-9#+.][a-z0-9#+.,\- ]{2,40})")
_ONLY_RE = re.compile(r"(?i)\b(?:only|strictly|sirf|keyal)\s+"
                      r"([a-z0-9#+.][a-z0-9#+.,\- ]{2,40})")


@dataclass
class Slot:
    """One extracted field with honest confidence and evidence."""

    name: str
    value: Any = None
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    method: str = ""
    #: true when the value came from a documented default, not the request
    assumed: bool = False

    @property
    def filled(self) -> bool:
        v = self.value
        return bool(v) if not isinstance(v, (int,)) else v > 0

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value,
                "confidence": round(self.confidence, 3),
                "evidence": self.evidence[:6], "method": self.method,
                "assumed": self.assumed}


def extract_task(text: str) -> Slot:
    low = normalize(text)
    hits = {task: phrase_hits(low, words) for task, words in TASK_WORDS.items()}
    for task in ("create_dataset", "audit_dataset", "expand_dataset"):
        if hits[task]:
            return Slot("task", task, 0.95, [str(h) for h in hits[task]],
                        "intent_lexicon")
    # a bare topic mention ("python data") still implies building a dataset
    if re.search(r"(?i)\b(data|dataset|corpus|set)\b", low):
        return Slot("task", "create_dataset", 0.6, ["data/dataset keyword"],
                    "implicit")
    return Slot("task", "create_dataset", 0.35, [], "default", assumed=True)


def extract_topic(text: str, *, allow_fuzzy: bool = True) -> tuple[
        Slot, list[TopicMatch]]:
    """Best-supported topic; ambiguity is reported as competing candidates."""
    matches = match_topics(text, allow_fuzzy=allow_fuzzy)
    if not matches:
        return (Slot("topic", "", 0.0, [], "none"), [])
    top = matches[0]
    runner = matches[1].score if len(matches) > 1 else 0.0
    conf = top.score
    # a near-tie between two real topics must not be silently broken
    if runner and runner >= top.score - 0.04 and \
            top.topic.topic_id != matches[1].topic.topic_id:
        conf = max(0.35, top.score - 0.25)
    evidence = [f"{top.surface}:{top.method}"] + \
        [f"competing:{m.topic.topic_id}({m.score:.2f})" for m in
         matches[1:3]]
    return (Slot("topic", top.topic.topic_id, round(conf, 3), evidence,
                 top.method), matches)


def extract_language(topic_match: TopicMatch | None,
                     text: str) -> Slot:
    """The *programming* language of the dataset (distinct from instruction)."""
    if topic_match and topic_match.topic.programming_language:
        return Slot("programming_language",
                    topic_match.topic.programming_language, 0.97,
                    [topic_match.surface], "topic_binding")
    low = normalize(text)
    direct = {"python": "python", "c++": "c++", "c sharp": "c#",
              "c#": "c#", "rust": "rust", "golang": "go", "go lang": "go",
              "java": "java", "javascript": "javascript",
              "typescript": "typescript", "sql": "sql"}
    for word, lang in direct.items():
        if re.search(r"(?<![a-z0-9+#])" + re.escape(word) + r"(?![a-z0-9+#])",
                     low):
            return Slot("programming_language", lang, 0.85, [word], "alias")
    return Slot("programming_language", "", 0.0, [], "none")


#: ordered level vocabulary, so "X to Y" can be expanded to the whole span
LEVEL_ORDER = ("beginner", "intermediate", "advanced", "expert")
LEVEL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "beginner": ("beginner", "beginners", "basic", "basics", "fundamental",
                 "fundamentals", "foundation", "foundations", "intro",
                 "introduction", "introductory", "zero", "scratch", "start",
                 "newbie", "novice", "101", "naye", "shuru", "nothing",
                 "never coded", "never programmed", "bunyaadi",
                 "\u092c\u0941\u0928\u093f\u092f\u093e\u0926\u0940",
                 "\u092a\u094d\u0930\u093e\u0930\u0902\u092d\u093f\u0915"),
    "intermediate": ("intermediate", "intermedia", "medium", "mid-level",
                     "mid level", "moderate", "practitioner", "madhyam"),
    "advanced": ("advanced", "advance", "advenced", "adhunatam",
                 "\u0909\u0928\u094d\u0928\u0924", "deep", "deep dive"),
    "expert": ("expert", "experts", "mastery", "master", "pro",
               "professional", "guru", "power user"),
}
_CONNECTOR = r"(?:to|through|upto|up to|till|until|-|\u2192|se|aur|and|"
_CONNECTOR += r"\u0938\u0947)"
_SPAN_RE = re.compile(
    r"(?<![a-z])([a-z\u0900-\u097F0-9 ]{0,12}?)\b(" +
    "|".join(LEVEL_SYNONYMS["beginner"] + LEVEL_SYNONYMS["intermediate"]) +
    r")\b\s*" + _CONNECTOR + r"\s*\b(" +
    "|".join(LEVEL_SYNONYMS["advanced"] + LEVEL_SYNONYMS["expert"]) +
    r")\b")


def _levels_in_span(low: str, high: str) -> list[str] | None:
    """Map two level words onto the ordered span they delimit."""
    def _level(word: str) -> int:
        for idx, name in enumerate(LEVEL_ORDER):
            if word in LEVEL_SYNONYMS[name]:
                return idx
        return -1
    a, b = _level(low), _level(high)
    if a < 0 or b < 0 or b < a:
        return None
    return list(LEVEL_ORDER[a:b + 1])


def extract_difficulty(text: str) -> Slot:
    """Difficulty *ranges* beat isolated level words ("zero to expert")."""
    low = normalize(text)
    for phrase, levels in DIFFICULTY_RANGES:
        if phrase in low:
            return Slot("difficulty", list(levels), 0.97, [phrase],
                        "range_expression")
    # generic "X to/through Y" span parsing: no need to enumerate every phrasing
    for m in _SPAN_RE.finditer(low):
        lo, hi = m.group(2), m.group(3)
        span = _levels_in_span(lo, hi)
        if span:
            return Slot("difficulty", span, 0.93,
                        [f"{lo} .. {hi}"], "range_span")
    found: dict[str, list[str]] = {}
    for level, words in DIFFICULTY_WORDS.items():
        hits = phrase_hits(low, words)
        if hits:
            found[level] = [str(h) for h in hits]
    if found:
        order = ["beginner", "intermediate", "advanced", "expert"]
        levels = [l for l in order if l in found]
        evidence = [f"{l}:{','.join(found[l][:2])}" for l in levels]
        conf = 0.9 if len(levels) == 1 else 0.86
        # an isolated "advanced" says nothing about beginner coverage
        if levels == ["advanced"]:
            conf = 0.82
        return Slot("difficulty", levels, conf, evidence, "level_words")
    if re.search(r"(?i)\b(complete|full|everything|all levels?|poora)\b", low):
        return Slot("difficulty", ["beginner", "intermediate", "advanced"],
                    0.6, ["all-levels wording"], "implicit")
    return Slot("difficulty", [], 0.0, [], "none")


def extract_content_types(text: str, topic_id: str = "") -> Slot:
    low = normalize(text)
    hits: dict[str, list[str]] = {}
    for ctype, words in CONTENT_TYPE_WORDS.items():
        found = phrase_hits(low, words)
        if found:
            hits[ctype] = [str(f) for f in found]
    if hits:
        evidence = [f"{c}:{','.join(v[:2])}" for c, v in hits.items()]
        return Slot("content_types", list(hits), 0.9, evidence,
                    "content_lexicon")
    # topic-appropriate defaults are assumptions, never facts
    defaults = (["explanations", "coding_examples"]
                if topic_id in {"python", "csharp", "rust", "cpp", "java",
                                "javascript", "typescript", "go", "sql"} else
                ["explanations", "facts"]
                if topic_id in {"general-knowledge", "indian-gk"} else [])
    return Slot("content_types", defaults, 0.3 if defaults else 0.0,
                [f"default-for-topic:{topic_id}"] if defaults else [],
                "topic_default", assumed=bool(defaults))


def extract_size(text: str) -> Slot:
    m = _SIZE_RE.search(text or "")
    if m:
        num = float(m.group(1).replace(",", ""))
        unit = m.group(2).lower()
        return Slot("target_size", f"{num:g} {unit.upper()}", 0.95,
                    [m.group(0).strip()], "size_pattern", )
    m = _RECORD_COUNT_RE.search(text or "")
    if m:
        return Slot("record_count",
                    int(m.group(1).replace(",", "")), 0.9,
                    [m.group(0).strip()], "count_pattern")
    m = _NUMBER_ONLY_RE.search(text or "")
    if m and re.search(r"(?i)\b(records?|rows?|examples?|samples?)\b",
                       normalize(text)):
        return Slot("record_count", int(m.group(1).replace(",", "")), 0.6,
                    [m.group(0)], "loose_number")
    return Slot("target_size", "", 0.0, [], "none")


def extract_natural_languages(text: str) -> Slot:
    low = normalize(text)
    codes: list[str] = []
    evidence: list[str] = []
    for word, code in CONTENT_LANG_WORDS.items():
        if re.search(r"(?<![a-z\u0900-\u097F])" + re.escape(word)
                     + r"(?![a-z\u0900-\u097F])", low):
            if code not in codes:
                codes.append(code)
                evidence.append(word)
    if _ANY_LANG.search(low):
        return Slot("natural_languages", ["any"], 0.7,
                    ["multilingual wording"], "explicit_any")
    if codes:
        return Slot("natural_languages", codes, 0.9, evidence, "language_words")
    return Slot("natural_languages", [], 0.0, [], "none")


def extract_region(text: str) -> Slot:
    low = normalize(text)
    for word, code in _REGION_WORDS.items():
        if re.search(r"(?<![a-z\u0900-\u097F])" + re.escape(word)
                     + r"(?![a-z\u0900-\u097F])", low):
            return Slot("region", code, 0.88, [word], "region_words")
    return Slot("region", "", 0.0, [], "none")


def extract_quality(text: str) -> Slot:
    low = normalize(text)
    for profile in ("high", "low"):
        hits = phrase_hits(low, QUALITY_WORDS[profile])
        if hits:
            return Slot("quality_profile", profile, 0.9,
                        [str(h) for h in hits], "quality_words")
    return Slot("quality_profile", "balanced", 0.35,
                ["no quality wording"], "default", assumed=True)


def extract_purpose(text: str) -> Slot:
    low = normalize(text)
    for purpose, words in PURPOSE_WORDS.items():
        hits = phrase_hits(low, words)
        if hits:
            return Slot("purpose", purpose, 0.8,
                        [str(h) for h in hits[:2]], "purpose_words")
    return Slot("purpose", "", 0.0, [], "none")


def extract_exclusions(text: str) -> Slot:
    """Explicit scope exclusions: "not general Rust news", "no marketing".

    Also attaches the topic's own documented exclusions when the request
    touches them, so the collection plan can filter them out.
    """
    low = normalize(text)
    items: list[str] = []
    for m in _EXCLUDE_RE.finditer(low):
        frag = m.group(1).split(",")[0].strip(" .")
        frag = re.split(r"\b(?:and|but|also)\b", frag)[0].strip()
        if 2 < len(frag) <= 40:
            items.append(frag)
    for marker in ("ke alawa", "nahi chahiye", "mat do"):
        if marker in low:
            items.append(marker)
    return Slot("exclusions", items, 0.9 if items else 0.0, items[:4],
                "exclusion_phrases")


def extract_only_constraints(text: str) -> Slot:
    low = normalize(text)
    items = []
    for m in _ONLY_RE.finditer(low):
        frag = m.group(1).split(",")[0].strip(" .")
        if 2 < len(frag) <= 40:
            items.append(frag)
    return Slot("only", items, 0.85 if items else 0.0, items[:4],
                "only_phrases")


def extract_source_prefs(text: str) -> Slot:
    low = normalize(text)
    prefs: list[str] = []
    evidence: list[str] = []
    for phrase, provider in _SOURCE_PREF_WORDS.items():
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
            if provider not in prefs:
                prefs.append(provider)
                evidence.append(phrase)
    return Slot("preferred_sources", prefs, 0.8 if prefs else 0.0, evidence,
                "source_words")


def needs_clarification(topic: Slot, task: Slot,
                        text: str) -> tuple[bool, str, list[str]]:
    """Decide whether the request is too ambiguous to collect against.

    Returns (needed, question, ambiguities).  Only a *missing subject* triggers
    a question; missing size/level are recorded as assumptions instead, which
    matches "incomplete but understandable requests" in the mission.
    """
    ambiguities: list[str] = []
    if not topic.filled:
        ambiguities.append("topic unresolved")
        if any(m in normalize(text) for m in _CLARIFY_MARKERS):
            ambiguities.append("vague subject wording")
        return (True,
                "Which subject should the dataset cover "
                "(e.g. Python, C#, Rust, Indian GK)?",
                ambiguities)
    if topic.confidence < 0.5:
        ambiguities.append(
            f"low topic confidence ({topic.confidence:.2f})")
    competing = [e for e in topic.evidence if e.startswith("competing:")]
    if competing:
        ambiguities.append("multiple candidate topics: "
                           + ", ".join(c.split(":", 1)[1] for c in competing))
    return (False, "", ambiguities)


def all_slots(text: str) -> dict[str, Slot]:
    """Convenience: run every extractor and return them keyed by name."""
    topic, matches = extract_topic(text)
    tm = matches[0] if matches else None
    slots = {
        "task": extract_task(text),
        "topic": topic,
        "programming_language": extract_language(tm, text),
        "difficulty": extract_difficulty(text),
        "content_types": extract_content_types(text, topic.value or ""),
        "size": extract_size(text),
        "natural_languages": extract_natural_languages(text),
        "region": extract_region(text),
        "quality_profile": extract_quality(text),
        "purpose": extract_purpose(text),
        "exclusions": extract_exclusions(text),
        "only": extract_only_constraints(text),
        "preferred_sources": extract_source_prefs(text),
    }
    return slots


def spelling_corrections(text: str, vocabulary: Sequence[str]) -> list[str]:
    """Disclosed whole-word corrections against the ontology vocabulary."""
    toks = tokenize(text)
    _, notes = correct_tokens(toks, vocabulary)
    return notes


def topic_by_id(topic_id: str):
    return BY_ID.get(topic_id)
