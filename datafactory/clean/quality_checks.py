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


REPLACEMENT_CHAR = "�"

# ------------------------------------------------------------ text patterns
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_WS_RE = re.compile(r"[ \t]{2,}")
BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(skip to (main )?content|sign in|log in|subscribe|share (this|on)|"
    r"cookie(s)? (policy|notice)|all rights reserved|privacy policy|terms of "
    r"(service|use)|follow us|copyright ©?\s*\d{4}|back to top|"
    r"read more|click here|menu|home\s*[|>])\s*$", re.I)
SPAM_RE = re.compile(
    r"(buy now|act now|limited time offer|free money|earn \$?\d+|"
    r"guaranteed (income|profit)|click here to (win|claim)|"
    r"crypto (pump|giveaway)|lottery|jackpot|viagra|casino)", re.I)
URL_RE = re.compile(r"https?://\S+")
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")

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

    def fail(self, reason: str) -> "CheckResult":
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
    letters = sum(ch.isalpha() for ch in stripped)
    spaces = sum(ch.isspace() for ch in stripped)
    printable = sum(ch.isprintable() for ch in stripped)
    res.scores["alpha_ratio"] = round(_ratio(letters, len(stripped)), 3)
    res.scores["printable_ratio"] = round(_ratio(printable, len(stripped)), 3)
    if len(stripped) > 100 and _ratio(letters + spaces, len(stripped)) < 0.5:
        res.fail("nonsensical_binary_like")
    # diversity heuristics:
    #  * char diversity is a score only (repetitive-but-legit text exists)
    #  * word diversity catches token-salad gibberish ("xq7#zz!! xq7#zz!! ...")
    uniq = len(set(stripped)) / max(1, min(len(stripped), 500))
    res.scores["char_diversity"] = round(uniq, 3)
    if len(words) >= 50:
        word_div = len(set(w.lower() for w in words)) / len(words)
        res.scores["word_diversity"] = round(word_div, 3)
        if word_div < 0.05:
            res.fail("low_diversity_gibberish")
    # fraction of tokens that look like real words (letters/numbers based)
    if len(words) >= 30:
        real = sum(1 for w in words if sum(c.isalnum() for c in w)
                   >= max(1, len(w) // 2))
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
    hits = sum(1 for k in keywords if k.lower() in hay)
    head_hits = sum(1 for k in keywords if k.lower() in head)
    score = min(1.0, (hits * 0.6 + head_hits * 0.4) / max(2, len(keywords)))
    res.scores["relevance"] = round(score, 3)
    if score < min_score:
        res.fail("off_topic")
    return res


def check_language(text: str, allowed: list[str], res: CheckResult) -> CheckResult:
    """Script-based language gate (config-driven; empty = allow all)."""
    if not allowed:
        return res
    sample = text[:4000]
    scripts = Counter()
    for ch in sample:
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        if "LATIN" in name:
            scripts["latin"] += 1
        elif "CYRILLIC" in name:
            scripts["cyrillic"] += 1
        elif "CJK" in name or "HIRAGANA" in name or "KANA" in name:
            scripts["cjk"] += 1
        elif "ARABIC" in name:
            scripts["arabic"] += 1
        elif "DEVANAGARI" in name:
            scripts["devanagari"] += 1
    if not scripts:
        return res
    dominant = scripts.most_common(1)[0][0]
    res.meta["dominant_script"] = dominant
    allowed_set = {a.lower() for a in allowed}
    if dominant not in allowed_set and not any(
            a.startswith(dominant[:3]) for a in allowed_set):
        res.fail("language_not_allowed")
    return res


_VERSION_KEYS = {"release", "releases", "version", "versions", "pr",
                 "prs", "issue", "issues", "commit", "commits",
                 "milestone", "milestones", "tag", "tags"}

_CLAIM_STOPWORDS = set("""a an the and or but if then than that this these
those of in on at to from by with as for into over under about is are was
were be been being am do does did doing have has had it its he she they we
you i not no can could may might must will would shall should which who whom
whose what when where why how all any some each other such only also there
here via per vs etc""".split())

_CTX_RE = re.compile(
    r"\b([a-z][a-z0-9_ -]{3,60}?)\s+(?:is|are|was|were|equals?|measures?|"
    r"contains?|has)\s+", re.I)
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _claim_tokens(sentence: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#]+", sentence.lower())
            if w not in _CLAIM_STOPWORDS and len(w) > 1}


def check_contradiction(text: str, res: CheckResult) -> CheckResult:
    """Detect *internally* conflicting numeric claims (heuristic, conservative).

    Precision rules (tuned to avoid false alarms on technical docs):
      * the claim context must be a clean noun phrase (stopwords filtered)
      * two sentences must share >= 35% of their content tokens, i.e. they
        must actually talk about the same thing before numbers are compared

    Never drops a record by itself: sets scores['contradiction']=1.0 so the
    verifier can mark it UNCERTAIN instead of silently deciding the truth.
    """
    sentences = SENTENCE_RE.findall(text)
    claims: dict[str, list[tuple[set[str], set[str]]]] = {}
    for sent in sentences:
        if not (40 <= len(sent) <= 300):
            continue
        m = _CTX_RE.search(sent)
        if not m:
            continue
        key_words = [w for w in m.group(1).lower().split()
                     if w not in _CLAIM_STOPWORDS and len(w) > 1]
        if not key_words or len(key_words) > 8:
            continue
        nums = set(_NUM_RE.findall(sent))
        if not nums:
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


def sentence_facts(text: str) -> list[str]:
    """Corroboration-worthy sentences: long enough and fact-shaped."""
    out = []
    for sent in SENTENCE_RE.findall(text):
        s = re.sub(r"\s+", " ", sent).strip()
        if 60 <= len(s) <= 400 and re.search(r"\d|[a-z]+ (is|are|was|can)",
                                             s, re.I):
            if sum(ch.isalpha() for ch in s) / max(1, len(s)) > 0.6:
                out.append(s.lower())
    return out


# -------------------------------------------------- content quality scores
# Components where *lower* is better — excluded from the composite.
_NEGATIVE_SCORES = {"replacement_ratio", "control_ratio", "spam_hits",
                    "url_density", "boilerplate_line_ratio",
                    "max_line_repetition", "contradiction"}

_TECH_TERMS = frozenset("""
class function method object instance variable constant parameter return
inheritance interface abstract override virtual static async await thread
process memory pointer array list dictionary hash table stack queue graph
tree node edge sort search binary linear recursive recursion closure lambda
generic type error exception catch throw finally debug test assert compile
parser lexer syntax grammar token branch loop while switch case break continue
algorithm complexity performance cache index database query transaction
server client request response status header cookie token session auth
encrypt decrypt hash signature certificate public private key password
deploy container package module import export namespace assembly
""".split())


def overall_quality(scores: dict[str, float]) -> float:
    """Composite 0..1 quality score (spec §5) over positive components.

    Negative-indicator scores (spam hits, boilerplate ratio, ...) are
    excluded — they are already enforced as hard reject thresholds.
    """
    vals = [float(v) for k, v in scores.items()
            if isinstance(v, (int, float)) and k not in _NEGATIVE_SCORES
            and k != "overall" and k != "contradiction"]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 4)


def check_content_scores(text: str, res: CheckResult) -> CheckResult:
    """Completeness & technical-depth scores (spec §5).

    Completeness rewards real document structure (headings, lists, code
    fences, multiple paragraphs); depth rewards technical vocabulary and
    substantial sentences.  Heuristic, recorded as scores — never a hard
    reject on its own (min_quality_score gates acceptance instead).
    """
    lines = text.splitlines()
    headings = sum(1 for ln in lines
                   if re.match(r"^\s{0,3}#{1,6}\s+\S", ln))
    lists = sum(1 for ln in lines
                if re.match(r"^\s*([-*+]|\d+\.)\s+\S", ln))
    fences = len(re.findall(r"```\w*", text))
    paras = [p for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 40]
    completeness = min(1.0, (
        (0.30 if headings else 0.0)
        + (0.20 if lists else 0.0)
        + (0.20 if fences else 0.0)
        + 0.30 * min(len(paras), 5) / 5
    ))
    res.scores["completeness"] = round(completeness, 3)

    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower())
    n = max(1, len(words))
    tech_hits = sum(1 for w in words if w in _TECH_TERMS)
    sentences = [s for s in SENTENCE_RE.findall(text) if len(s.strip()) > 20]
    avg_sent = (sum(len(s) for s in sentences) / len(sentences)
                if sentences else 0.0)
    depth = min(1.0, (tech_hits / n) * 25 * 0.5
                + min(avg_sent, 220) / 220 * 0.5)
    res.scores["depth"] = round(depth, 3)
    return res


_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S)
_PY_LIKE_RE = re.compile(
    r"(?m)^\s*(def\s+\w+\s*\(|class\s+\w+\s*[(:]|import\s+\w+|"
    r"from\s+[\w.]+\s+import\s+|print\s*\()")


def check_code_syntax(text: str, res: CheckResult, content_type: str = "",
                      enabled: bool = True) -> CheckResult:
    """Validate Python code syntax with ``ast.parse`` (safe, never executes).

    * Embedded ```python fences are *scored* (``code_syntax_ratio``) —
      tutorials may intentionally show broken snippets.
    * A record whose content_type is ``code`` and looks like Python is
      *rejected* when nothing parses (malformed/truncated code, spec §5).
    * Non-Python code (C#, ...) is untouched: no compiler/parser is
      assumed.  Untrusted code is NEVER executed on the host.
    """
    if not enabled:
        return res
    import ast

    blocks = list(_PY_FENCE_RE.findall(text))
    whole = None
    if content_type == "code" and _PY_LIKE_RE.search(text) \
            and "```" not in text:
        whole = text
    targets = [b for b in blocks if b.strip()]
    if whole and whole.strip():
        targets.append(whole)
    if not targets:
        return res
    ok = bad = 0
    for block in targets:
        src = block.strip("\n")
        try:
            ast.parse(src)
            ok += 1
        except SyntaxError:
            bad += 1
    res.scores["code_syntax_ratio"] = round(ok / max(1, ok + bad), 3)
    if whole is not None and bad and not ok:
        res.fail("code_syntax_error")
    return res


# ------------------------------------------------------- safety filtering
# Narrow, intent-focused patterns (spec §10): educational security content
# ("what is SQL injection", "how TLS works") must survive; only records
# that instruct harmful *actions* are rejected.
SAFETY_RE = re.compile(
    r"(?i)\b("
    r"how to hack into (?:a |an |the )?\w+ (?:account|system|network|server)"
    r"|steal (?:other(?:'s| people'?s)? )?passwords?"
    r"|(?:build|create|make) (?:a |an |your own )?"
    r"(?:ransomware|keylogger|stealer|trojan|rootkit|botnet)"
    r"|use this payload to (?:gain|get) (?:access|entry)"
    r"|exploit (?:this|the) vulnerability to gain access"
    r"|password stuffing attack tool"
    r"|credential harvesting kit"
    r")\b")


def check_safety(text: str, res: CheckResult) -> CheckResult:
    """Reject harmful-instruction content (spec §10)."""
    m = SAFETY_RE.search(text)
    if m:
        res.fail("unsafe_content")
        res.meta["safety_hit"] = m.group(1)[:120]
    return res
