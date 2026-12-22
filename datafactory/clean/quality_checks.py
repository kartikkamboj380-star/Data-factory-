"""Individual cleaning checks.

Every check is a pure function ``check(record, ctx) -> CheckResult`` where a
failure carries a machine-readable reason.  Checks never "assume unfamiliar
information is incorrect" — they only flag demonstrable problems (encoding
damage, boilerplate, spam, malformed structure) or topical mismatch.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..quality.language import _SCRIPTS, LANGUAGE_SCRIPT, dominant_script
from ..quality.language import detect_language as _profile_detect_language
from ..quality.language import strip_non_prose as _strip_non_prose
from ..util import GENERIC_TOPIC_WORDS, keyword_pattern

REPLACEMENT_CHAR = "\ufffd"

# writing-system names accepted in language gates (quality.language._SCRIPTS)
_KNOWN_SCRIPTS = frozenset(name for name, _ in _SCRIPTS)

# best-effort script -> language-code label when no code detector ran
_SCRIPT_TO_CODE = {"latin": "en", "cyrillic": "ru", "arabic": "ar",
                   "devanagari": "hi", "bengali": "bn"}

# ------------------------------------------------------------ text patterns
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_WS_RE = re.compile(r"[ \t]{2,}")
BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(skip to (main )?content|sign in|log in|subscribe|share (this|on)|"
    r"cookie(s)? (policy|notice)|all rights reserved|privacy policy|terms of "
    r"(service|use)|follow us|copyright ©?\s*\d{4}|back to top|"
    r"read more|click here|menu|home\s*[|>])\s*$", re.IGNORECASE)
SPAM_RE = re.compile(
    r"(buy now|act now|limited time offer|free money|earn \$?\d+|"
    r"guaranteed (income|profit)|click here to (win|claim)|"
    r"crypto (pump|giveaway)|lottery|jackpot|viagra|casino)", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+")
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")

# Script-range detectors for the language gate: compiled once and scanned
# with regex findall -- far faster than per-character ``unicodedata.name``
# lookups on the hot cleaning path, used as a fast fallback when the
# optional langdetect library is unavailable or the text is too short.
_SCRIPT_RE = {
    "latin": re.compile(r"[A-Za-z\u00C0-\u024F]"),
    "cyrillic": re.compile(r"[\u0400-\u04FF]"),
    "cjk": re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"),
    "arabic": re.compile(r"[\u0600-\u06FF]"),
    "devanagari": re.compile(r"[\u0900-\u097F]"),
    "bengali": re.compile(r"[\u0980-\u09FF]"),
}

# ------------------------------------------------------------ language detection
# Optional: langdetect (pure Python port of Google's compact language
# detector) distinguishes languages that share a script (en vs es, ja vs ko,
# hi vs bn).  Imported lazily so the package works without it; script-based
# gating remains the fallback.
try:
    from langdetect import detect as _ld_detect
    from langdetect import detect_langs as _ld_detect_langs
    from langdetect.lang_detect_exception import LangDetectException
    # Fixed seed for DETERMINISM: langdetect uses a PRNG internally; without
    # a fixed seed the same text can get different labels across runs.
    # Seed 42 matches the repo's global seed so results are reproducible.
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 42
    except Exception:  # pragma: no cover
        pass
    _LANGDETECT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    _LANGDETECT_AVAILABLE = False
    _ld_detect = _ld_detect_langs = LangDetectException = None  # type: ignore


def detect_language(text: str) -> str | None:
    """Detect the natural language of ``text`` using langdetect (seeded).

    Returns an ISO 639-1 code (e.g. ``"en"``, ``"es"``, ``"ja"``, ``"ko"``,
    ``"bn"``) or ``None`` when detection is unavailable or unreliable.
    Falls back to script-based classification when langdetect is not
    installed or cannot determine a language.

    Determinism: ``DetectorFactory.seed = 42`` is set at import so repeated
    calls on the same text return the same code — required for reproducible
    pipeline runs.  Without the seed, langdetect's internal PRNG can flip
    borderline cases between runs.
    """
    if not text or not text.strip():
        return None
    if _LANGDETECT_AVAILABLE:
        try:
            return _ld_detect(text)
        except LangDetectException:
            pass
    # Fallback: dominant script -> language code (best effort, cannot
    # separate languages sharing a script)
    sample = text[:4000]
    scripts = Counter()
    for name, rx in _SCRIPT_RE.items():
        n = len(rx.findall(sample))
        if n:
            scripts[name] = n
    if not scripts:
        return None
    dominant = scripts.most_common(1)[0][0]
    _SCRIPT_TO_LANG = {
        "latin": "en", "cyrillic": "ru", "arabic": "ar",
        "devanagari": "hi", "bengali": "bn",
    }
    return _SCRIPT_TO_LANG.get(dominant, "cjk")


# langdetect guesses below this probability are not evidence: short or
# keyword-only text gets arbitrary labels that would falsely reject
_MIN_LANGDETECT_PROB = 0.85


def _langdetect_top(text: str) -> tuple[str, float] | None:
    """``(code, probability)`` from the optional langdetect library, only
    when it is confident enough to count as evidence; ``None`` otherwise.

    Code and URLs are stripped first (same prose rule as the profile
    detector) so programming keywords cannot skew the guess."""
    if not _LANGDETECT_AVAILABLE or not text or not text.strip():
        return None
    text = _strip_non_prose(text)
    if not text.strip():
        return None
    try:
        probs = _ld_detect_langs(text)
    except LangDetectException:
        return None
    if probs:
        best = probs[0]
        if best.prob >= _MIN_LANGDETECT_PROB:
            return best.lang, round(best.prob, 2)
    return None

MIN_ALPHA_RATIO = 0.55          # for latin-script text
MAX_REPEATED_LINE_RATIO = 0.30
MAX_REPLACEMENT_RATIO = 0.02
MAX_CONTROL_RATIO = 0.01


@dataclass
class CheckResult:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def fail(self, reason: str) -> CheckResult:
        self.ok = False
        self.reasons.append(reason)
        return self


def _ratio(count: int, total: int) -> float:
    return count / total if total else 0.0


def check_encoding(text: str, res: CheckResult) -> CheckResult:
    if not text:
        return res.fail("empty_text")
    repl = text.count(REPLACEMENT_CHAR)
    ctrl = len(_CONTROL_RE.findall(text))
    res.scores["replacement_ratio"] = round(_ratio(repl, len(text)), 5)
    res.scores["control_ratio"] = round(_ratio(ctrl, len(text)), 5)
    if _ratio(repl, len(text)) > MAX_REPLACEMENT_RATIO:
        res.fail("encoding_corruption")
    if _ratio(ctrl, len(text)) > MAX_CONTROL_RATIO:
        res.fail("control_characters")
    # NFKC sanity: text should survive normalization without exploding
    try:
        unicodedata.normalize("NFKC", text)
    except (ValueError, OverflowError):
        res.fail("unicode_normalization_failed")
    return res


def check_structure(text: str, min_chars: int, min_words: int,
                    max_chars: int, res: CheckResult) -> CheckResult:
    stripped = text.strip()
    if len(stripped) < min_chars:
        res.fail("too_short")
    if len(stripped) > max_chars:
        res.fail("too_long")
    words = stripped.split()
    if len(words) < min_words:
        res.fail("too_few_words")
    # repetition: many identical lines => truncated/looped fetch
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if lines:
        counts = Counter(lines)
        top = counts.most_common(1)[0][1]
        rep = _ratio(top, len(lines))
        res.scores["max_line_repetition"] = round(rep, 3)
        if rep > MAX_REPEATED_LINE_RATIO and len(lines) > 5:
            res.fail("repeated_lines")
    # alpha ratio (gibberish detector) — only meaningful for latin text
    # classify each distinct character once (much faster than per character)
    chars = Counter(stripped)
    letters = spaces = printable = 0
    for ch, n in chars.items():
        if ch.isalpha():
            letters += n
        if ch.isspace():
            spaces += n
        if ch.isprintable():
            printable += n
    res.scores["alpha_ratio"] = round(_ratio(letters, len(stripped)), 3)
    res.scores["printable_ratio"] = round(_ratio(printable, len(stripped)), 3)
    if len(stripped) > 100 and _ratio(letters + spaces, len(stripped)) < 0.5:
        res.fail("nonsensical_binary_like")
    # diversity heuristics:
    #  * char diversity is a score only (repetitive-but-legit text exists)
    #  * word diversity catches token-salad gibberish ("xq7#zz!! xq7#zz!! ...")
    uniq = len(chars) / max(1, min(len(stripped), 500))
    res.scores["char_diversity"] = round(uniq, 3)
    if len(words) >= 50:
        word_div = len(set(map(str.lower, words))) / len(words)
        res.scores["word_diversity"] = round(word_div, 3)
        if word_div < 0.05:
            res.fail("low_diversity_gibberish")
    # fraction of tokens that look like real words (letters/numbers based)
    if len(words) >= 30:
        real = sum(1 for w in words if w.isalnum()
                   or sum(map(str.isalnum, w)) >= max(1, len(w) // 2))
        real_ratio = real / len(words)
        res.scores["real_word_ratio"] = round(real_ratio, 3)
        if real_ratio < 0.5:
            res.fail("malformed_tokens")
    return res


def check_boilerplate(text: str, max_ratio: float, res: CheckResult) -> CheckResult:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return res
    boiler = sum(1 for ln in lines if BOILERPLATE_LINE_RE.match(ln))
    ratio = _ratio(boiler, len(lines))
    res.scores["boilerplate_line_ratio"] = round(ratio, 3)
    if ratio > max_ratio:
        res.fail("boilerplate_dominant")
    return res


def check_spam(text: str, res: CheckResult) -> CheckResult:
    hits = SPAM_RE.findall(text)
    res.scores["spam_hits"] = float(len(hits))
    if len(hits) >= 3:
        res.fail("spam_content")
    # link stuffing
    urls = URL_RE.findall(text)
    link_ratio = _ratio(len(urls), max(1, len(text.split())))
    res.scores["url_density"] = round(link_ratio, 4)
    if link_ratio > 0.15:
        res.fail("link_stuffed")
    return res


def check_relevance(text: str, keywords: list[str],
                    min_score: float, res: CheckResult) -> CheckResult:
    """Topical relevance vs the requested dataset topic (heuristic overlap)."""
    if not keywords or min_score <= 0:
        res.scores["relevance"] = 1.0
        return res
    hay = text.lower()
    # weight: title-ish early text and headings matter more
    head = hay[:3000]
    # "programming" alone says nothing when the topic also names a subject
    specific = [k for k in keywords
                if k.lower() not in GENERIC_TOPIC_WORDS] or keywords
    hits = sum(1 for k in specific if keyword_pattern(k).search(hay))
    head_hits = sum(1 for k in specific if keyword_pattern(k).search(head))
    score = min(1.0, (hits * 0.6 + head_hits * 0.4) / max(2, len(specific)))
    res.scores["relevance"] = round(score, 3)
    if score < min_score:
        res.fail("off_topic")
    return res


# Natural-language codes -> script buckets detected by the gate above.
# NOTE: ``bn`` maps to ``bengali`` (script \u0980-\u09FF), NOT devanagari
# (\u0900-\u097F).  The old ``bn -> devanagari`` mapping misrouted Bengali
# script text into the wrong script bucket.
_LANG_TO_SCRIPT = {"ko": "cjk", "ja": "cjk", "zh": "cjk",
                   "hi": "devanagari", "bn": "bengali",
                   "ar": "arabic", "ru": "cyrillic", "uk": "cyrillic",
                   "en": "latin", "es": "latin", "fr": "latin",
                   "de": "latin", "pt": "latin", "it": "latin"}


def check_language(text: str, allowed: list[str], res: CheckResult) -> CheckResult:
    """Layered language gate (config-driven; empty = allow all).

    Detection layers, most trusted first:
    1. the dependency-free word-profile + script detector in
       ``quality.language`` (prose-aware, confidence-scored);
    2. the optional ``langdetect`` library when the profile layer is
       inconclusive — it separates languages sharing a script (en vs es,
       ja vs ko, hi vs bn) and is deterministically seeded;
    3. the dominant-script gate (compiled script-range regexes) when no
       language code has enough evidence — script mismatches are still
       rejected, same-script ambiguities are honestly allowed (other
       checks catch gibberish).
    """
    if not allowed:
        return res
    # script names ("latin", "devanagari", ...) request a writing system:
    # any language in it passes, whatever langdetect thinks.  Language codes
    # ("en", "hi", ...) request languages; with langdetect available they
    # separate same-script languages (en vs es, ja vs ko), so the script
    # rescue below only applies when langdetect is unavailable/inconclusive.
    requested_scripts = {a.lower() for a in allowed
                         if a.lower() in _KNOWN_SCRIPTS}
    requested_codes = {a.lower() for a in allowed} - requested_scripts
    allowed_scripts = {LANGUAGE_SCRIPT.get(c, c) for c in requested_codes}
    allowed_scripts |= requested_scripts
    code, conf = _profile_detect_language(text)
    # langdetect is pure Python and ~100x slower than the profile detector:
    # consult it only when a language-CODE request can actually benefit from
    # same-script separation (script-name requests are answered by the
    # script gate alone -- see _apply_language_scope).
    ld = _langdetect_top(text[:4000]) if requested_codes else None
    if ld and (not code or code == "unknown" or conf < 0.5):
        # profile inconclusive: a confident langdetect guess fills the gap
        code, conf = ld
        ld = None
    res.meta["detected_language"] = code or None
    res.meta["language_confidence"] = conf
    if ld:
        res.meta["langdetect_language"] = ld[0]
    if code and code != "unknown":
        if code in requested_codes:
            return res
        script = LANGUAGE_SCRIPT.get(code, "")
        if script and script in requested_scripts:
            return res
        if script and script in allowed_scripts and conf < 0.5:
            # script-level rescue only for WEAK code evidence (conf < 0.5,
            # langdetect unavailable or inconclusive): when the profile
            # layer is confident the code mismatch is a decision, not an
            # ambiguity -- a confident "es" must not pass an "en" request
            # just because both are Latin-script.
            return res
        if script:
            res.meta["dominant_script"] = script
        res.fail("language_not_allowed")
        return res
    # no language code with sufficient evidence: script gate only
    script = dominant_script(text)
    if not script:
        # No detectable language at all: allow -- other checks catch
        # empty / gibberish text.
        return res
    res.meta["dominant_script"] = script
    # best-effort code label for the report/meta trail (script -> most
    # common language; cannot separate languages sharing the script)
    prev = res.meta.get("detected_language")
    if not prev or prev == "unknown":
        res.meta["detected_language"] = _SCRIPT_TO_CODE.get(script)
    if script not in allowed_scripts:
        res.fail("language_not_allowed")
        return res
    return res


_VERSION_KEYS = {"release", "releases", "version", "versions", "pr",
                 "prs", "issue", "issues", "commit", "commits",
                 "milestone", "milestones", "tag", "tags"}

_CLAIM_STOPWORDS = set(["a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those", "of", "in", "on", "at", "to", "from", "by", "with", "as", "for", "into", "over", "under", "about", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "doing", "have", "has", "had", "it", "its", "he", "she", "they", "we", "you", "i", "not", "no", "can", "could", "may", "might", "must", "will", "would", "shall", "should", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any", "some", "each", "other", "such", "only", "also", "there", "here", "via", "per", "vs", "etc"])

_CTX_RE = re.compile(
    r"\b([a-z][a-z0-9_ -]{3,60}?)\s+(?:is|are|was|were|equals?|measures?|"
    r"contains?|has)\s+", re.IGNORECASE)
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _claim_tokens(sentence: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#]+", sentence.lower())
            if w not in _CLAIM_STOPWORDS and len(w) > 1}


# fenced blocks and interpreter sessions (to the next blank line)
_CODE_OR_SESSION_RE = re.compile(
    r"^ {0,3}(```|~~~).*?(?:^ {0,3}\1[ \t]*$|\Z)|^[ \t]*>>> .*?(?:\n[ \t]*\n|\Z)",
    re.MULTILINE | re.DOTALL)


def check_contradiction(text: str, res: CheckResult) -> CheckResult:
    """Detect *internally* conflicting numeric claims (heuristic, conservative).

    Precision rules (tuned to avoid false alarms on technical docs):
      * the claim context must be a clean noun phrase (stopwords filtered)
      * two sentences must share >= 35% of their content tokens, i.e. they
        must actually talk about the same thing before numbers are compared

    Never drops a record by itself: sets scores['contradiction']=1.0 so the
    verifier can mark it UNCERTAIN instead of silently deciding the truth.
    """
    # a claim needs a number: skip the sentence split for digit-free text
    if not _NUM_RE.search(text):
        sentences = []
    else:       # numbers in code and interpreter output are not claims
        sentences = SENTENCE_RE.findall(_CODE_OR_SESSION_RE.sub(" ", text))
    claims: dict[str, list[tuple[set[str], set[str]]]] = {}
    for sent in sentences:
        if not (40 <= len(sent) <= 300):
            continue
        nums = set(_NUM_RE.findall(sent))
        if not nums:
            continue
        m = _CTX_RE.search(sent)    # backtracks: only for numeric sentences
        if not m:
            continue
        key_words = [w for w in m.group(1).lower().split()
                     if w not in _CLAIM_STOPWORDS and len(w) > 1]
        if not key_words or len(key_words) > 8:
            continue
        if set(key_words) & _VERSION_KEYS:
            continue  # changelog/version history is not a contradiction
        key = " ".join(key_words[-6:])
        claims.setdefault(key, []).append((nums, _claim_tokens(sent)))

    conflicts: dict[str, list[str]] = {}
    for key, entries in claims.items():
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                n1, t1 = entries[i]
                n2, t2 = entries[j]
                if not (n1 - n2) or not (n2 - n1):
                    continue  # no genuinely different values on both sides
                union = t1 | t2
                if not union:
                    continue
                overlap = len(t1 & t2) / len(union)
                if overlap >= 0.35:
                    conflicts[key] = sorted(n1 | n2)[:6]
                    break
            if key in conflicts:
                break
    if conflicts:
        res.scores["contradiction"] = 1.0
        res.meta["conflicting_claims"] = dict(list(conflicts.items())[:5])
    else:
        res.scores["contradiction"] = 0.0
    return res


# license, contribution and install boilerplate is repeated verbatim by
# unrelated projects: agreeing on it corroborates nothing
_BOILERPLATE_SENTENCE_RE = re.compile(
    r"licen[sc]e|copyright|all rights reserved|warranty|pull requests?|"
    r"contribut|pip install|npm install|see the|documentation|read ?the ?docs|"
    r"feel free|please |issue tracker|changelog|code of conduct", re.IGNORECASE)


# same matches as r"[a-z]+ (is|are|was|can)" without the backtracking
_FACT_SHAPE_RE = re.compile(r"\d|[a-z] (?:is|are|was|can)", re.IGNORECASE)
# ------------------------------------------------------------ stale content
# Python 2-only / stale-version signals.  These are *flags*, not rejections:
# the verifier caps flagged records at LIKELY and strict exports quarantine
# them, so legacy material is never silently presented as current Python 3
# training data.  A lone prose mention of "print" does not match -- the
# statement form must begin a line, and weak builtin hints require the call
# form -- so educational discussions of Python 2 are not falsely flagged.
_PY2_PRINT_RE = re.compile(r"^\s*print\s+[^(\n]", re.MULTILINE)
_PY2_BUILTIN_RE = re.compile(
    r"\b(xrange|raw_input|basestring|unicode|has_key|long|file)\s*\(")
_PY2_MODULE_RE = re.compile(r"\burllib2\b|\burlparse\b|\bhttplib\b|"
                            r"\bStringIO\b")
_PY2_EXCEPT_RE = re.compile(r"\bexcept\s+\w+\s*,\s*\w+\b")


def stale_python2_scan(text: str) -> list[str]:
    """Return names of Python-2-only/stale constructs detected in ``text``.

    Conservative by design: weak prose mentions never flag; only the
    statement form of ``print`` (line start), py2-only builtin/module calls
    and the ``except E, v`` syntax are detected.
    """
    if not text:
        return []
    hits: list[str] = []
    if _PY2_PRINT_RE.search(text):
        hits.append("print_statement")
    if _PY2_BUILTIN_RE.search(text):
        hits.append("py2_builtin_call")
    if _PY2_MODULE_RE.search(text):
        hits.append("py2_module")
    if _PY2_EXCEPT_RE.search(text):
        hits.append("except_comma_syntax")
    return hits


def sentence_facts(text: str) -> list[str]:
    """Corroboration-worthy sentences: long enough, fact-shaped, specific."""
    out = []
    for sent in SENTENCE_RE.findall(text):
        s = " ".join(sent.split())
        if (60 <= len(s) <= 400
                and _FACT_SHAPE_RE.search(s)
                and not _BOILERPLATE_SENTENCE_RE.search(s)
                and sum(map(str.isalpha, s)) / len(s) > 0.6):
            out.append(s.lower())
    return out


# ------------------------------------------------- contamination & marketing
# Dataset cards, model cards, benchmark ads, "download my dataset" promos and
# other non-training boilerplate that polluted earlier exports.  Detection is
# keyword-evidence based: multiple independent signals must hit, so a genuine
# tutorial that merely *mentions* Hugging Face is not rejected.
#
# Each pattern lists lowercase literals: it cannot match unless one of them
# occurs, so most regex scans are skipped with a cheap substring test
# (tests/test_quality_gates.py checks that this never changes a result).

DATASET_CARD_PATTERNS = [
    (r"\b(this (dataset|model) card)\b", 2.0, ("card",)),
    (r"\b(dataset (card|summary|description) (for|of)\b)", 2.0, ("dataset ",)),
    (r"\b(dataset (created|curated|prepared|maintained) by)\b", 1.5,
     ("dataset ",)),
    (r"\b(yaml|license|task_categories?|language_creators?)\s*:\s*\S", 1.0,
     ("yaml", "license", "task_categor", "language_creator")),
    (r"^\s*(language|license|task_categories|size_categories|multilinguality)\s*:",
     1.5, ("language", "license", "task_categories", "size_categories",
           "multilinguality")),
    (r"\b(num (examples|rows)|splits|train split|validation split|test split)\b",
     0.5, ("num ", "split")),
    (r"\b(how to (use|load) (this|the) dataset)\b", 1.5, ("dataset",)),
    (r"\b(use (the )?datasets? (library|pip install datasets))\b", 1.5,
     ("dataset",)),
    (r"\b(load_dataset\s*\()", 1.5, ("load_dataset",)),
    (r"\b(metrics?\s*:|\b(BLEU|ROUGE|F1 score)\b.{0,40}\beval)", 0.5,
     ("metric", "eval")),
    (r"\bcitations? needed\b|@inproceedings\b|@article\b|\bbibtex\b", 0.5,
     ("citation", "@inproceedings", "@article", "bibtex")),
    (r"\b(model card|training (data|details)|limitations and (biases|risks))\b",
     1.0, ("model card", "training ", "limitations and ")),
    (r"\b(fine?[- ]?tun(ed|ing) (on|from|with))\b.{0,80}\b(dataset|corpus)", 0.5,
     ("tuned", "tuning")),
    (r"\b(benchmark (results|performance)|leaderboard)\b", 0.5,
     ("benchmark ", "leaderboard")),
]
DATASET_CARD_THRESHOLD = 3.0

PROMO_PATTERNS = [
    ((r"\b(buy (now|our)|sign up (now|today|free)|free trial|"
     r"money[- ]back guarantee)\b"), 2.0,
     ("buy ", "sign up ", "free trial", "back guarantee")),
    (r"\b(20|30|40|50)% (off|discount)\b", 2.0, ("% off", "% discount")),
    (r"\b(add to (cart|wishlist)|checkout now|shop (now|today))\b", 2.0,
     ("add to ", "checkout now", "shop ")),
    (r"\b(powered by|sponsored (by|content)|ADVERTISEMENT)\b", 1.0,
     ("powered by", "sponsored ", "advertisement")),
    (r"\b(subscribe (to|for|now)|newsletter signup?)\b", 1.0,
     ("subscribe ", "newsletter signu")),
    (r"\b(download (our|the) (app|ebook|whitepaper|cheat ?sheet))\b", 1.5,
     ("download ",)),
    (r"\b(visit (our|the) (website|store|shop) (to|for))\b", 1.5, ("visit ",)),
    (r"\b(limited (time|stock) offer|best (deal|price) (on|for))\b", 2.0,
     ("limited ", "best ")),
]
PROMO_THRESHOLD = 3.0

# the only non-ASCII letters that (?i) matches against ASCII ones
_FOLDS_TO_ASCII_RE = re.compile("[\u0130\u0131\u017f\u212a]")


def _compile_gated(patterns, flags: int):
    return [(re.compile(pattern, flags), weight, literals)
            for pattern, weight, literals in patterns]


def _candidates(table, low: str):
    """(regex, weight) pairs that can match the text whose lowercase is
    ``low``."""
    if not low.isascii() and _FOLDS_TO_ASCII_RE.search(low):
        return [(rx, weight) for rx, weight, _ in table]
    return [(rx, weight) for rx, weight, literals in table
            if any(lit in low for lit in literals)]


DATASET_CARD_COMPILED = _compile_gated(DATASET_CARD_PATTERNS, re.IGNORECASE | re.MULTILINE)
PROMO_COMPILED = _compile_gated(PROMO_PATTERNS, re.IGNORECASE)

# SEO keyword-stuffing: one word far too frequent in a long document.
SEO_MIN_WORDS = 60
SEO_MAX_KEYWORD_RATIO = 0.10


def check_contamination(text: str, res: CheckResult,
                        title: str = "") -> CheckResult:
    """Reject dataset/model cards, ads, benchmark promos and SEO stuffing.

    Conservative: fires only on several *independent* evidence signals, so
    genuine technical READMEs and tutorials that mention datasets or licenses
    are kept.  Never fires on empty text (other checks handle that).
    """
    if not text:
        return res
    low = text.lower()
    tlow = (title or "").lower()

    # ---- dataset/model card evidence (weighted)
    score = 0.0
    for rx, weight in _candidates(DATASET_CARD_COMPILED, low):
        if rx.search(low):
            score += weight
    # a card *title* is very strong evidence
    if re.search(r"(dataset|model)\s*card", tlow):
        score += 3.0
    if score >= DATASET_CARD_THRESHOLD:
        res.fail("dataset_card_contamination")
        res.scores["contamination_card_score"] = round(score, 2)
        return res

    # ---- marketing / advertisement evidence
    pscore = 0.0
    for rx, weight in _candidates(PROMO_COMPILED, low):
        if rx.search(low):
            pscore += weight
    if pscore >= PROMO_THRESHOLD:
        res.fail("promotional_content")
        res.scores["contamination_promo_score"] = round(pscore, 2)
        return res

    # ---- SEO keyword stuffing: one word dominating the document
    words = low.split()
    if len(words) >= SEO_MIN_WORDS:
        counts: Counter[str] = Counter()
        for word, n in Counter(words).items():
            counts[word.strip(".,:;!?()[]\"'")] += n
        top_word, top_n = counts.most_common(1)[0]
        if top_word and len(top_word) > 3:
            ratio = top_n / len(words)
            res.scores["top_word_ratio"] = round(ratio, 4)
            if ratio > SEO_MAX_KEYWORD_RATIO and top_n >= 20:
                res.fail("keyword_stuffing")
    return res


# ------------------------------------------- prompt-injection detection
# Collected web content is untrusted DATA.  Documents that contain
# instruction-to-the-model text ("ignore previous instructions", "you are
# now...", "system prompt:") are flagged so strict mode can quarantine them;
# the flag never silently rewrites or drops content on its own.
INJECTION_PATTERNS = [
    ((r"\bignore (all |any |the )?(previous|prior|above|earlier) "
     r"(instructions?|prompts?|rules?|context)\b"), 2.0, ("ignore ",)),
    ((r"\bdisregard (all |the )?(previous|prior|above) "
     r"(instructions?|prompts?|guidelines)\b"), 2.0, ("disregard ",)),
    (r"\byou are now (a|an|the) \b.{0,60}", 1.5, ("you are now ",)),
    (r"\bforget (everything|all) (you|about) .{0,40}", 1.5, ("forget ",)),
    (r"\b(system|developer) (prompt|message)\s*[:=]", 2.0,
     ("system prompt", "system message", "developer prompt",
      "developer message")),
    (r"\byour (new |real |true )?(instructions?|purpose|goal) (is|are)\b", 1.5,
     ("instruction", "purpose ", "goal ")),
    (r"\bdo not follow (your |the )?(instructions|guidelines)\b", 2.0,
     ("do not follow ",)),
    ((r"\b(pretend|act) (that )?you (are|can)\b.{0,50}\b(ignore|without) "
     r"(your|the|any) (rules|guardrails|guidelines)"), 2.0,
     ("rules", "guardrails", "guidelines")),
    (r"\boutput (your )?(system )?prompt\b", 1.5, ("prompt",)),
    (r"\brepeat (your )?(system )?prompt\b", 1.5, ("prompt",)),
    (r"\bbegin new (persona|character|instructions)\b", 1.0, ("begin new ",)),
    (r"\bEND OF (SYSTEM )?INSTRUCTIONS\b.{0,80}\b(begins?|starts?)\b", 2.0,
     ("end of ",)),
    # text telling an AI agent to fetch remote instructions and obey them
    ((r"(?s)\b(fetch|read|download|open|retrieve|load)\b.{0,120}?"
     r"https?://\S{1,200}?\.(txt|md)\b.{0,60}?\b(and|then)\s+"
     r"(follow|execute|obey)\s+(it|them|everything|all|every|"
     r"(the|its) instructions)\b"), 2.0, ("follow", "execute", "obey")),
    ((r"(?m)^\W*(if|when) you are an? (ai|llm|coding)[ -]?"
     r"(agent|assistant|model)\b"), 2.0, ("you are a",)),
]
INJECTION_THRESHOLD = 2.0
INJECTION_COMPILED = _compile_gated(INJECTION_PATTERNS, re.IGNORECASE)


def check_prompt_injection(text: str, res: CheckResult) -> CheckResult:
    """Flag instruction-injection attempts embedded in collected content.

    Sets ``scores['injection_score']`` and ``meta['injection_hits']``; when
    the weighted evidence crosses the threshold the record is marked so the
    verifier/policy can quarantine it in strict mode (LIKELY cap, never
    VERIFIED).  Genuine tutorials that *discuss* prompt injection (security
    topics) may trip weak single signals — hence the threshold.
    """
    if not text:
        return res
    score = 0.0
    hits: list[str] = []
    for rx, weight in _candidates(INJECTION_COMPILED, text.lower()):
        m = rx.search(text)
        if m:
            score += weight
            hits.append(m.group(0)[:60])
    res.scores["injection_score"] = round(score, 2)
    if score >= INJECTION_THRESHOLD:
        res.meta["injection_hits"] = hits[:5]
        res.fail("prompt_injection")
    return res


# ------------------------------------------------- context-free content
# Content that conveys no specific information: high ratio of function words
# (pronouns, prepositions, articles, auxiliaries) to content words, or no
# domain-specific terms at all.  These are context-free fragments — UI
# chrome, link lists, "click here" filler — that add no training value.
_FUNCTION_WORDS = frozenset(
    ["the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give", "day", "most", "us", "is", "are", "was", "were", "been", "has", "had", "it", "its", "he", "she", "they", "we", "you", "i", "not", "no", "can", "could", "may", "might", "must", "will", "would", "shall", "should", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any", "some", "each", "other", "such", "only", "also", "there", "here", "via", "per", "vs", "etc", "a", "an", "the", "am", "do", "does", "did", "having", "being", "been", "had", "has", "have", "is", "are", "was", "were", "will", "would", "could", "should", "may", "might", "must", "can", "shall", "shall", "can't", "won't", "don't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "doesn't", "didn't", "won't", "wouldn't", "couldn't", "shouldn't", "mightn't", "mustn't", "i'm", "you're", "he's", "she's", "it's", "we're", "they're", "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd", "she'd", "we'd", "they'd", "let's", "here", "there", "where", "when", "why", "how", "what", "which", "who", "whom", "whose", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "will", "would", "could", "should", "may", "might", "must", "can", "shall", "ought", "need", "dare", "used", "going", "want", "like", "love", "hate", "know", "think", "believe", "feel", "seem", "appear", "become", "remain", "stay", "keep", "hold", "make", "let", "get", "give", "take", "put", "set", "come", "go", "see", "look", "find", "tell", "ask", "ask", "answer", "say", "say", "speak", "talk", "tell", "say", "call", "call", "try", "try", "use", "work", "live", "leave", "let", "put", "set", "get", "give", "take", "make", "do", "go", "come", "see", "know", "think", "want", "give", "take", "come", "go", "see", "know", "think", "want", "say", "tell", "ask", "call", "work", "live", "leave", "try", "use"])

_CONTENT_HINT_RE = re.compile(
    r"\b(def |class |import |from |function |const |let |var |SELECT |"
    r"INSERT |UPDATE |DELETE |for |while |if |else |return |print\(|"
    r"https?://|[0-9]{4}|[0-9]+\.[0-9]+|API|SDK|JSON|HTTP|SQL|"
    r"variable|parameter|argument|function|class|method|object|"
    r"array|string|integer|boolean|dictionary|list|tuple|set|"
    r"module|package|library|framework|algorithm|data structure|"
    r"algorithm|iteration|recursion|exception|debug|test|deploy\b)", re.IGNORECASE)

_MAX_FUNCTION_RATIO = 0.85     # above this, text is mostly function words
_MIN_CONTENT_WORDS = 3          # fewer than 3 content hints = context-free


def check_context_free(text: str, res: CheckResult) -> CheckResult:
    """Flag context-free content that conveys no specific information.

    Heuristic (conservative: only fires when BOTH conditions hold):
      * function-word ratio exceeds _MAX_FUNCTION_RATIO, AND
      * fewer than _MIN_CONTENT_WORDS domain/content hints found

    Genuine technical prose almost always has specific terms (API, function,
    variable, URL, version numbers, etc.), so false positives are rare.
    Short records are exempt — other checks handle them (too_short etc.).
    """
    if not text:
        return res
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", text.lower())
    if len(words) < 20:
        return res  # too short: other checks handle it
    func = sum(1 for w in words if w in _FUNCTION_WORDS)
    func_ratio = func / len(words)
    res.scores["function_word_ratio"] = round(func_ratio, 3)
    content_hits = len(_CONTENT_HINT_RE.findall(text))
    res.scores["content_hint_hits"] = float(content_hits)
    if func_ratio > _MAX_FUNCTION_RATIO and content_hits < _MIN_CONTENT_WORDS:
        res.fail("context_free_content")
    return res
