"""Layer 2 — normalization, tokenization, lemmatization, phrase matching.

spaCy is used automatically when it is installed *and* a model is available;
otherwise the deterministic layers here run.  Every function reports which
backend served the request, so a pipeline can state honestly whether spaCy ran.
Fuzzy matching prefers RapidFuzz (C++ kernels) and falls back to ``difflib``.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, Sequence

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+#.\-]*|[\u0900-\u097F]+|\d+")
_SPLIT_RE = re.compile(r"[^A-Za-z0-9\u0900-\u097F+#.]+")

# --------------------------------------------------------------------------
# optional backends (imported lazily; never required)
# --------------------------------------------------------------------------
_SPACY_CACHE: dict[str, object] = {}


def spacy_backend(model: str = "en_core_web_sm") -> tuple[object | None, str]:
    """Return (nlp, note).  ``nlp`` is None when spaCy/model is unavailable."""
    if "nlp" in _SPACY_CACHE:
        return _SPACY_CACHE["nlp"], _SPACY_CACHE.get("note", "")  # type: ignore
    nlp: object | None = None
    note = "spaCy not installed"
    try:
        import spacy  # type: ignore
        try:
            nlp = spacy.load(model)
            note = f"spaCy {spacy.__version__} + {model}"
        except OSError:
            note = f"spaCy installed but model {model!r} not downloaded"
    except Exception as exc:  # noqa: BLE001 - optional dependency
        note = f"spaCy unavailable ({type(exc).__name__})"
    _SPACY_CACHE["nlp"] = nlp
    _SPACY_CACHE["note"] = note
    return nlp, note


def rapidfuzz_backend() -> tuple[bool, str]:
    """True when RapidFuzz is importable (faster batched similarity)."""
    try:
        import rapidfuzz  # type: ignore
        return True, f"rapidfuzz {getattr(rapidfuzz, '__version__', '?')}"
    except Exception:  # noqa: BLE001
        return False, "rapidfuzz not installed; difflib fallback in use"


# --------------------------------------------------------------------------
# normalization / tokenization
# --------------------------------------------------------------------------
def normalize(text: str) -> str:
    """NFKC + casefold-ish lowercasing, keeping #/+/+ + and Devanagari."""
    out = unicodedata.normalize("NFKC", text or "").strip().lower()
    out = re.sub(r"\s+", " ", out)
    return out


def tokenize(text: str) -> list[str]:
    """Word tokens, preserving language names (C++, C#) and Devanagari."""
    return _WORD_RE.findall(normalize(text))


def ngrams(tokens: Sequence[str], n: int = 3) -> list[str]:
    """Space-joined n-grams up to ``n`` for phrase matching."""
    toks = list(tokens)
    out: list[str] = []
    for size in range(1, max(1, n) + 1):
        out += [" ".join(toks[i:i + size])
                for i in range(0, max(0, len(toks) - size + 1))]
    return out


_IRREGULAR = {
    "studies": "study", "libraries": "library", "entries": "entry",
    "examples": "example", "concepts": "concept", "tutorials": "tutorial",
    "questions": "question", "answers": "answer", "exercises": "exercise",
    "docs": "document", "data": "data", "packages": "package",
    "topics": "topic", "courses": "course", "lessons": "lesson",
    "languages": "language", "ranges": "range", "bases": "base",
    "indexes": "index", "matrices": "matrix", "regexes": "regex",
    "classes": "class", "interfaces": "interface", "protocols": "protocol",
    "factories": "factory", "companies": "company", "policies": "policy",
}
_STOP = frozenset("""
the a an of and or to for in on with i you we they it this that is are was
were be been being do does did doing please want wantd need wants build make
made create dataset data set corpus can could would should will shall about
my our me mine ek karo bana mujhe chahiye se ka ke ki
""".split())


def lemma(token: str) -> str:
    """Deterministic, dependency-free lemmatization for this domain.

    Deliberately conservative: it only undoes regular English inflections and a
    small irregular map.  A wrong lemma is worse than an un-lemmatized token,
    so unknown forms pass through unchanged.
    """
    t = token.lower()
    if t in _IRREGULAR:
        return _IRREGULAR[t]
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("sses"):
        return t[:-2]
    if t.endswith(("shes", "ches", "xes", "zes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    return t


def lemmatize_tokens(tokens: Iterable[str]) -> list[str]:
    return [lemma(t) for t in tokens]


def content_tokens(text: str, *, keep_stop: bool = False) -> list[str]:
    toks = tokenize(text)
    if keep_stop:
        return toks
    return [t for t in toks if t not in _STOP]


def lemmatized_set(text: str) -> set[str]:
    return {lemma(t) for t in content_tokens(text)}


# --------------------------------------------------------------------------
# phrase + fuzzy matching
# --------------------------------------------------------------------------
def phrase_hits(text: str, phrases: Iterable[str]) -> list[str]:
    """Whole-word phrase matches on normalized text (fast, no dependencies)."""
    hay = normalize(text)
    hits: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        needle = normalize(phrase)
        if not needle or needle in seen:
            continue
        seen.add(needle)
        pattern = r"(?<![0-9a-z\u0900-\u097F])" + re.escape(needle) \
            + r"(?![0-9a-z\u0900-\u097F])"
        if re.search(pattern, hay):
            hits.append(phrase)
    return hits


@lru_cache(maxsize=4096)
def similarity(a: str, b: str, *, strict: bool = False) -> float:
    """0..1 similarity.  ``strict`` uses global alignment (no partial boost).

    WRatio inflates short-vs-long comparisons ("concepts" vs "javascript
    programming"), which is fine for fuzzy search of documents but wrong for
    deciding *which topic a request names* — there we demand strict ratio.
    """
    x, y = normalize(a), normalize(b)
    if x == y:
        return 1.0
    if strict:
        ok, _ = rapidfuzz_backend()
        if ok:
            from rapidfuzz import fuzz  # type: ignore
            return float(fuzz.ratio(x, y)) / 100.0
        from difflib import SequenceMatcher
        return SequenceMatcher(None, x, y).ratio()
    ok, _ = rapidfuzz_backend()
    if ok:
        from rapidfuzz import fuzz  # type: ignore
        return float(fuzz.WRatio(x, y)) / 100.0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, x, y).ratio()


def closest(token: str, candidates: Sequence[str], cutoff: float = 0.82,
            *, strict: bool = False) -> list[tuple[str, float]]:
    """Best fuzzy matches for a token (typo / variant tolerant).

    Only used on *content* tokens, never to invent a topic: the caller must
    treat a sub-cutoff result as no evidence.
    """
    scored = [(c, similarity(token, c, strict=strict)) for c in candidates]
    good = [(c, s) for c, s in scored if s >= cutoff]
    return sorted(good, key=lambda cs: -cs[1])


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (used for disclosed spelling correction)."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def correct_tokens(tokens: Sequence[str], vocabulary: Sequence[str],
                   max_distance: int = 1) -> tuple[list[str], list[str]]:
    """Whole-word spelling correction against a known vocabulary.

    Returns (corrected_tokens, disclosures) — every correction is reported,
    because silently "fixing" user text hides what was actually asked.
    """
    vocab = set(vocabulary)
    out: list[str] = []
    notes: list[str] = []
    for tok in tokens:
        if tok in vocab or len(tok) <= 3:
            out.append(tok)
            continue
        near = [v for v in vocab
                if abs(len(v) - len(tok)) <= max_distance
                and edit_distance(v, tok) <= max_distance]
        if len({*near}) == 1:
            out.append(near[0])
            notes.append(f"spelling:{tok}->{near[0]}")
        else:
            out.append(tok)
    return out, notes
