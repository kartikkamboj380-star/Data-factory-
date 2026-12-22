"""Record-level content analysis — language, difficulty, safety, completeness.

Every function is a pure, single-pass, compiled-regex implementation with no
dependencies (CPU-light; these run per record in the hot cleaning path).
They implement the v0.4 record-level quality contract:

* honest language identification with confidence (unknown when uncertain),
* navigation/marketing detection (badges, link lists, generic headings),
* chunk-completeness detection (mid-sentence starts/ends, unbalanced fences),
* transparent difficulty classification with confidence + reasons,
* dangerous-command/code detection (safety flags; security *education* that
  explicitly contextualizes the danger stays, but is flagged),
* registrable-domain computation for genuinely independent corroboration.

Nothing here mutates record text except the explicit ``trim_incomplete``.
"""

from __future__ import annotations

import re
from typing import Any

# ----------------------------------------------------------------- generic
GENERIC_HEADINGS = {
    "contents", "overview", "usage", "installation", "installing",
    "getting started", "introduction", "examples", "documentation",
    "index", "home", "readme", "about", "requirements", "license",
    "contributing", "changelog", "table of contents", "api", "faq",
    "navigation", "menu", "search", "documentation index", "setup",
}

# ------------------------------------------------------- code-language hints
_SHELL_RE = re.compile(
    r"^\s*(?:sudo\s+|apt(?:-get)?\s|git\s+|cd\s+|chmod\s|chown\s|mkdir\s|"
    r"curl\s|wget\s|export\s+[A-Z_]+=|docker\s|kubectl\s|make\s|npm\s+"
    r"(?:install|run)|yarn\s|brew\s|pip\s+install|source\s|echo\s+\$|"
    r"ls\s+-|rm\s+-|mv\s+|cp\s+|grep\s|cat\s+|tar\s|ssh\s|bash\s)",
    re.M)
_SHELL_OP_RE = re.compile(r"(?:&&|\|\||\|\s|\$\(|`[^`]+`|2>/dev/null|&>)")
_SQL_RE = re.compile(
    r"\b(?:SELECT\s.+\sFROM\s|INSERT\s+INTO\s|UPDATE\s+\w+\s+SET\s|"
    r"DELETE\s+FROM\s|CREATE\s+TABLE\s|ALTER\s+TABLE\s|JOIN\s+\w+\s+ON\s)",
    re.I)
_DOCKERFILE_RE = re.compile(
    r"^\s*(?:FROM\s+\w+|RUN\s+|COPY\s+|ADD\s+|WORKDIR\s|ENTRYPOINT\s|CMD\s)",
    re.M)
_PYTHON_RE = re.compile(
    r"(?:^\s*def\s+\w+\(|^\s*class\s+\w+|^\s*import\s+\w+|^\s*from\s+\w+\s+"
    r"import\s|print\(|^\s*if\s+__name__\s*==\s*['\"]__main__|self\.)",
    re.M)
_JS_RE = re.compile(
    r"(?:^\s*(?:const|let|var)\s+\w+\s*=|function\s+\w+\s*\(|"
    r"=>\s*{|console\.log\(|require\(['\"]|module\.exports)")
_CLOJURE_RE = re.compile(r"(?:^\s*\(def[nsm]?\s|\(ns\s|\(let\s\[|\(fn\s)")
_POWERSHELL_RE = re.compile(
    r"(?:^\s*\$\w+\s*=|Get-\w+|Set-\w+|Invoke-\w+|Write-Host\s)", re.M)

_DANGEROUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("rm_rf_root", re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f?[a-zA-Z]*\s+)?/"
                              r"(?:\s|$|\*)")),
    ("chmod_777", re.compile(r"\bchmod\s+(?:-R\s+)?777\b")),
    ("shell_true", re.compile(r"shell\s*=\s*True")),
    ("curl_pipe_sh", re.compile(r"\b(?:curl|wget)\b[^|;]{0,120}\|\s*"
                                r"(?:sudo\s+)?(?:ba)?sh\b")),
    ("eval_untrusted", re.compile(r"\beval\s*\(\s*(?:input|request|sys\.argv|"
                                  "os\\.environ|untrusted)")),
    ("dd_disk", re.compile(r"\bdd\s+if=/dev/(?:zero|random)\s+of=/dev/")),
    ("mkfs", re.compile(r"\bmkfs\.\w+\b")),
    ("etc_shadow", re.compile(r"/etc/shadow\b")),
    ("fork_bomb", re.compile(r":\(\)\s*\{\s*:\|:&\s*&\s*\};:")),
    ("history_wipe", re.compile(r"history\s+-c(?:\w*)\s*&&\s*")),
    ("firewall_off", re.compile(r"(?:ufw\s+disable|iptables\s+-F|"
                                r"systemctl\s+stop\s+firewalld)")),
    ("ps_bypass", re.compile(r"Set-ExecutionPolicy\s+(?:Bypass|Unrestricted)")),
    ("passwd_crack", re.compile(r"\b(?:john|hashcat)\b.{0,40}"
                                r"(?:passwd|shadow|hash)")),
    ("env_secret_dump", re.compile(r"\bprintenv\b|\benv\b\s*(?:>|>>)"
                                   r"\s*\S*\.(?:txt|json)")),
]

# ------------------------------------------------- difficulty hint buckets
_BEGINNER_HINTS = (
    "hello world", "print(", "variable", "comment", "string", "integer",
    "list", "for loop", "if statement", "function", "def ", "input(",
    "getting started", "introduction", "install", "setup", "basics",
    "sum(", "len(", "range(", "append")
_INTERMEDIATE_HINTS = (
    "class ", "dictionary", "recursion", "recursive", "comprehension",
    "lambda", "generator", "iterator", "module", "import ", "exception",
    "try:", "regex", "sort", "search", "stack", "queue", "linked list",
    "tree", "hash map", "json", "api", "http", "test", "debug", "inherit",
    "interface", "async", "await", "thread", "struct", "template")
_ADVANCED_HINTS = (
    "metaclass", "descriptor", "decorator", "coroutine", "multiprocessing",
    "memory management", "pointer", "template metaprogramming", "lock-free",
    "race condition", "garbage collector", "bytecode", "kernel", "compiler",
    "asyncio", "cython", "gil", "unsafe", "ownership", "borrow checker",
    "monad", "distributed", "sharding", "optimization", "profiling",
    "design pattern", "solid principles", "concurrency", "transactions",
    "index tuning", "query planner", "reflection", "caching strategy")

# ------------------------------------------------------------ prose language
_SCRIPT_RANGES = (
    ("zh", re.compile(r"[\u4e00-\u9fff]")),
    ("ja", re.compile(r"[\u3040-\u30ff]")),
    ("ko", re.compile(r"[\uac00-\ud7af]")),
    ("hi", re.compile(r"[\u0900-\u097f]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),
    ("bn", re.compile(r"[\u0980-\u09ff]")),
    ("ur", re.compile(r"[\u0750-\u077f\uFB50-\uFDFF]")),
    ("he", re.compile(r"[\u0590-\u05ff]")),
    ("el", re.compile(r"[\u0370-\u03ff]")),
)
_EN_STOPWORDS = frozenset(
    "the be to of and a in that have i it for not on with he as you do at "
    "this but his by from they we say her she or an will my one all would "
    "there their what so up out if about who get which go me when make can "
    "like time no just him know take people into year your good some could "
    "them see other than then now look only come its over think also back "
    "after use two how our work first well way even new want because any "
    "these give day most us is are was were been has had".split())


def detect_code_language(text: str, declared: str = ""
                         ) -> tuple[str, float]:
    """Content-based code-language detection with confidence.

    Returns ``(language, confidence)``; ``declared`` (a fence annotation)
    wins when present.  Confidence is a rough 0..1 signal — recorded as
    evidence, never silently trusted.
    """
    declared = (declared or "").strip().lower()
    if declared:
        return declared, 1.0
    if not text or not text.strip():
        return "", 0.0
    sample = text[:4000]
    scores: dict[str, float] = {"shell": 0.0, "sql": 0.0, "python": 0.0,
                                "javascript": 0.0, "clojure": 0.0,
                                "powershell": 0.0, "dockerfile": 0.0}
    if _SHELL_RE.search(sample):
        scores["shell"] += 2.0 + min(1.0, len(_SHELL_OP_RE.findall(sample)) * 0.2)
    if _SQL_RE.search(sample):
        scores["sql"] += 2.0
    if _PYTHON_RE.search(sample):
        scores["python"] += 2.0
    if _JS_RE.search(sample):
        scores["javascript"] += 2.0
    if _CLOJURE_RE.search(sample):
        scores["clojure"] += 2.5
    if _POWERSHELL_RE.search(sample):
        scores["powershell"] += 2.5
    if _DOCKERFILE_RE.search(sample):
        scores["dockerfile"] += 2.5
    best_lang, best = max(scores.items(), key=lambda kv: kv[1])
    total = sum(v for k, v in scores.items() if k != best_lang)
    if best < 1.5:
        return "", 0.0
    confidence = min(1.0, best / (best + total + 1.0))
    return best_lang, round(confidence, 2)


def detect_prose_language(text: str) -> tuple[str, float]:
    """Script/stopword prose-language guess with honest uncertainty.

    Non-Latin scripts are detected reliably.  For Latin-script text the
    English-stopword ratio distinguishes English from unknown-other-Latin
    languages without a model; below 30% coverage the result is "unknown"
    rather than a guess.
    """
    sample = (text or "")[:4000]
    if not sample.strip():
        return "", 0.0
    letters = [c for c in sample if c.isalpha()]
    if not letters:
        return "", 0.0
    for lang, rx in _SCRIPT_RANGES:
        hits = len(rx.findall(sample))
        if hits >= max(3, len(letters) * 0.15):
            return lang, min(1.0, 0.6 + hits / max(1, len(sample)) * 8)
    words = re.findall(r"[a-z]+", sample.lower())
    if len(words) < 12:
        return "", 0.0
    cover = sum(1 for w in words if w in _EN_STOPWORDS) / len(words)
    # 0.22 calibrated on a real 470-record export: clearly-English technical
    # prose sits at >= 0.22; link-heavy fragments stay honestly "unknown"
    if cover >= 0.22:
        return "en", round(min(1.0, cover * 1.6), 2)
    return "unknown", round(cover, 2)


def is_navigation_or_marketing(text: str) -> tuple[bool, str]:
    """Detect badge-heavy promo blocks and navigation/link-list pages."""
    sample = (text or "")[:4000]
    if not sample.strip():
        return False, ""
    badges = re.findall(r"\[!\[[^\]]*\]\([^)]*\)\]?\([^)]*\)", sample)
    if len(badges) >= 3 and len(sample) < 2500:
        return True, "promotional_badges"
    links = re.findall(r"\[[^\]]{1,80}\]\([^)]+\)", sample)
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if (len(links) >= 10 and lines and len(links) / max(1, len(lines)) > 0.6
            and not _PYTHON_RE.search(sample)):
        return True, "navigation_list"
    sponsor = re.search(
        r"\b(?:our\s+sponsors?|platinum\s+sponsor|gold\s+sponsor|"
        r"backed\s+by|powered\s+by\s+\w+\s*(?:cloud|platform))\b", sample, re.I)
    if sponsor and len(links) >= 3:
        return True, "sponsor_block"
    return False, ""


_STRUCTURED_LINE_RE = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|\||#{1,6}\s|>)")


def chunk_completeness(text: str) -> dict[str, Any]:
    """Detect chunks that begin/end mid-sentence or inside a code fence."""
    t = (text or "").strip()
    out: dict[str, Any] = {"starts_mid": False, "ends_mid": False,
                           "inside_code_block": False, "reasons": []}
    if not t:
        out["reasons"].append("empty")
        return out
    first = t[0]
    if first.islower() or first in ",;)>":
        out["starts_mid"] = True
        out["reasons"].append("starts_lowercase_or_continuation")
    last = t[-1]
    last_line = t[t.rfind("\n") + 1:]
    # lists, tables and headings legitimately end without punctuation
    if last not in ".!?:\u2026\")'\u3002\uff01\u0964`|]}" \
            and not _STRUCTURED_LINE_RE.match(last_line):
        out["ends_mid"] = True
        out["reasons"].append("ends_without_sentence_terminal")
    fences = t.count("```")
    if fences % 2 == 1:
        out["inside_code_block"] = True
        out["reasons"].append("unbalanced_code_fence")
    return out


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def trim_incomplete(text: str, min_len: int = 200) -> tuple[str, list[str]]:
    """Trim leading/trailing partial sentences from a chunk.

    Returns ``(trimmed_text, actions)``.  If trimming would leave less than
    ``min_len`` characters the text is returned unchanged (the caller
    decides to quarantine instead — no destructive over-trim).
    """
    t = (text or "").strip()
    actions: list[str] = []
    comp = chunk_completeness(t)
    if comp["inside_code_block"]:
        return t, ["cannot_trim_inside_code_block"]
    # sentence spans into the original string, so trimming is a slice and the
    # remaining layout (lines, lists, code) is preserved exactly
    spans, pos = [], 0
    for m in _SENT_SPLIT_RE.finditer(t):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(t)))
    spans = [(a, b) for a, b in spans if t[a:b].strip()]
    if len(spans) <= 1:
        if comp["starts_mid"] or comp["ends_mid"]:
            return t, ["trim_rejected_too_short"]
        return t, ["single_sentence"]
    start = 0
    end = len(spans)
    if comp["starts_mid"] and spans[0][1] - spans[0][0] < 200:
        start = 1
        actions.append("trimmed_partial_leading_sentence")
    if comp["ends_mid"] and spans[-1][1] - spans[-1][0] < 200:
        end -= 1
        actions.append("trimmed_partial_trailing_sentence")
    trimmed = t[spans[start][0]:spans[end - 1][1]].strip() if start < end else ""
    if len(trimmed) < min_len:
        return t, actions + ["trim_rejected_too_short"]
    return trimmed, actions


def classify_difficulty(text: str, code: str = "",
                        record_type: str = "") -> tuple[str, float, list[str]]:
    """Transparent beginner/intermediate/advanced classification.

    Returns ``(level, confidence, reasons)``; level is ``""`` (unknown)
    when the evidence margin is too small — an honest unknown beats a
    confident wrong label.
    """
    hay = f"{text}\n{code}".lower()
    reasons: list[str] = []

    def _count(hints: tuple[str, ...]) -> tuple[int, list[str]]:
        hits = [h for h in hints if h in hay]
        return len(hits), hits

    adv_n, adv_hits = _count(_ADVANCED_HINTS)
    int_n, int_hits = _count(_INTERMEDIATE_HINTS)
    beg_n, beg_hits = _count(_BEGINNER_HINTS)
    if adv_hits:
        reasons.append("advanced_markers:" + ",".join(adv_hits[:4]))
    if int_hits:
        reasons.append("intermediate_markers:" + ",".join(int_hits[:4]))
    if beg_hits:
        reasons.append("beginner_markers:" + ",".join(beg_hits[:4]))

    code_len = len(code or "")
    if code_len > 800:
        adv_n += 1
        reasons.append("long_code_block")
    elif code_len > 400:
        int_n += 1
        reasons.append("medium_code_block")

    explicit = ""
    m = re.search(r"\b(beginner|introductory|advanced|expert)\b", hay)
    if m:
        explicit = {"introductory": "beginner"}.get(m.group(1),
                                                    m.group(1))
        reasons.append(f"explicit_level_word:{explicit}")

    top = max(adv_n, int_n, beg_n)
    total = adv_n + int_n + beg_n
    if total == 0:
        reasons.append("no_difficulty_markers")
        return "", 0.0, reasons
    if top / total < 0.6:
        reasons.append("mixed_evidence_low_margin")
        return "", round(top / max(1, total), 2), reasons
    if adv_n == top:
        level = "advanced"
    elif int_n == top:
        level = "intermediate"
    else:
        level = "beginner"
    if explicit and explicit != level:
        reasons.append(f"explicit_word_conflicts:{explicit}")
        return "", round(top / total, 2), reasons
    confidence = round(0.5 + 0.5 * top / total, 2)
    return level, confidence, reasons


def danger_scan(text: str) -> list[str]:
    """Return dangerous-content hit names (empty list = nothing flagged)."""
    sample = (text or "")[:6000]
    return [name for name, rx in _DANGEROUS_PATTERNS if rx.search(sample)]


_PSUFFIXES = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au",
              "org.au", "co.jp", "or.jp", "ne.jp", "com.br", "com.cn",
              "co.in", "com.mx", "co.za", "com.ar", "co.kr"}


def registrable_domain(host: str) -> str:
    """Registrable domain (last 2-3 labels) for independence checks."""
    host = (host or "").strip().lower().rstrip(".")
    if not host:
        return ""
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    last2 = ".".join(parts[-2:])
    if last2 in _PSUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last2
