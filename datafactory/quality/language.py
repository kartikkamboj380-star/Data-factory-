"""Natural-language identification for prose, with a confidence value.

Dependency-free.  Scripts are identified from Unicode blocks; languages that
share the Latin script are separated by their function words.  When the
evidence is weak the answer is ``"unknown"`` rather than a guess.  Code blocks,
inline code and URLs are ignored: the programming language of a record is a
separate field (``fields.code_language``).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_SAMPLE_CHARS = 6000

_CODE_RE = re.compile(r"(```|~~~).*?(\1|\Z)|`[^`\n]*`", re.DOTALL)
_DOCTEST_RE = re.compile(r"^\s*(?:>>>|\.\.\.|\$)\s.*$", re.MULTILINE)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|\]\([^)]*\)|\S+@\S+\.\w+")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# ------------------------------------------------------------------ scripts
_SCRIPTS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"[{ranges}]")) for name, ranges in (
        ("latin", "A-Za-z\u00c0-\u024f\u1e00-\u1eff"),
        ("kana", "\u3040-\u30ff\uff66-\uff9f"),
        ("cjk", "\u3400-\u4dbf\u4e00-\u9fff"),
        ("hangul", "\u1100-\u11ff\u3130-\u318f\uac00-\ud7af"),
        ("devanagari", "\u0900-\u097f"),
        ("bengali", "\u0980-\u09ff"),
        ("gurmukhi", "\u0a00-\u0a7f"),
        ("gujarati", "\u0a80-\u0aff"),
        ("oriya", "\u0b00-\u0b7f"),
        ("tamil", "\u0b80-\u0bff"),
        ("telugu", "\u0c00-\u0c7f"),
        ("kannada", "\u0c80-\u0cff"),
        ("malayalam", "\u0d00-\u0d7f"),
        ("thai", "\u0e00-\u0e7f"),
        ("arabic", "\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff"),
        ("hebrew", "\u0590-\u05ff"),
        ("greek", "\u0370-\u03ff"),
        ("cyrillic", "\u0400-\u04ff"),
    ))

_SCRIPT_LANGUAGE = {
    "devanagari": "hi", "bengali": "bn", "gurmukhi": "pa", "gujarati": "gu",
    "oriya": "or", "tamil": "ta", "telugu": "te", "kannada": "kn",
    "malayalam": "ml", "thai": "th", "arabic": "ar", "hebrew": "he",
    "greek": "el", "cyrillic": "ru", "hangul": "ko", "cjk": "zh",
}

# script that each language code is normally written in
LANGUAGE_SCRIPT = {
    **{lang: script for script, lang in _SCRIPT_LANGUAGE.items()},
    "ja": "cjk", "mr": "devanagari", "ne": "devanagari", "as": "bengali",
    "ur": "arabic", "fa": "arabic", "uk": "cyrillic",
    **dict.fromkeys(("en", "es", "fr", "de", "pt", "it", "nl", "id", "tr",
                     "vi", "pl"), "latin"),
}

# characters that separate languages sharing a script
_URDU_RE = re.compile("[\u0679\u0688\u0691\u06ba\u06be\u06c1\u06d2]")
_PERSIAN_RE = re.compile(
    "[\u067e\u0686\u0698\u06af\u06a9\u06cc]|(?<!\\S)(?:است|را|که|این)(?!\\S)")
# letter forms and words Arabic uses and Persian does not
_ARABIC_RE = re.compile(
    "[\u0643\u064a\u0629]|(?<!\\S)(?:في|من|على|إلى|أن|التي|الذي)(?!\\S)")
_UKRAINIAN_RE = re.compile("[\u0456\u0457\u0454\u0491]")
_ASSAMESE_RE = re.compile("[\u09f0\u09f1]")
# Devanagari: function words/endings of Hindi, Marathi and Nepali
_DEVANAGARI_END = r"(?=[\s।.,!?;:)\"']|$)"
_HINDI_RE = re.compile(
    r"(?<!\S)(?:है|हैं|और|में|का|की|के|को|से|था|थी|थे|नहीं|यह|वह)" + _DEVANAGARI_END)
_MARATHI_RE = re.compile(
    r"(?:(?<!\S)(?:आहे|आहेत|आणि|नाही|या|होते|होता|होती|केले|येथे|तर|व)|च्या|ळ\S*)"
    + _DEVANAGARI_END)
_NEPALI_RE = re.compile(
    r"(?:(?<!\S)(?:छ|छन्|हुन्छ|गर्न|पनि|र|थियो|गरेको)|हरू|मा\b)" + _DEVANAGARI_END)

# ------------------------------------------------------------ latin profiles
_PROFILES: dict[str, frozenset[str]] = {
    lang: frozenset(words.split()) for lang, words in {
        "en": "the of and to in is that for it with as are was be this you can "
              "not or by from have has will an if your which we they but all "
              "when how what do does i its their there these would should "
              "about more than then into each new use using",
        "es": "el la los las de del que y en un una es son por para con no se "
              "su al lo como más pero sus este esta esto entre cuando muy sin "
              "sobre también hasta hay donde desde todo todos puede pueden "
              "ser está están qué cómo porque cada una uno si o",
        "fr": "le la les de des du un une et est sont en que qui dans pour pas "
              "sur se ne ce cette ces il elle avec au aux par plus ou mais "
              "comme son sa ses nous vous ils leur peut être avoir fait aussi "
              "très tout tous où donc chaque lorsque quand comment",
        "de": "der die das und ist nicht ein eine einer eines einem einen zu "
              "den dem des mit sich auf für im von auch es an als wie wird "
              "sind oder aus bei durch nach wenn aber noch nur sie ich wir "
              "ihr werden kann können haben hat man mehr über zum zur dass "
              "diese dieser dieses",
        "pt": "o os as de que e em um uma é são para com não se na no nas nos "
              "por mais como mas ao aos dos das tem à seu sua ou ser quando "
              "muito há já está estão também só pelo pela até isso entre sem "
              "mesmo você pode podem cada então",
        "it": "il lo la i gli le un uno una di da in con su per tra fra e è "
              "non che si del della dello dei degli delle al alla ai agli "
              "alle nel nella nei nelle sono essere può questo questa questi "
              "queste come ma anche più quando molto tutto tutti ogni",
        "nl": "de het een en van is dat niet op te zijn met voor aan er die "
              "als je hij ze we maar om ook dan bij nog wordt kan deze dit "
              "naar door over uit worden heeft hebben",
        "id": "yang dan di ke dari ini itu untuk dengan pada tidak adalah "
              "dalam akan juga atau oleh sebagai dapat bisa kita anda sudah "
              "saya kami mereka jika maka seperti",
        "tr": "bir ve bu için de da ile ne değil olarak daha çok gibi ama "
              "veya sonra kadar her olan olur şu en ki ya çünkü bile göre "
              "ancak var yok ise ben sen biz onun bunu",
        "vi": "là và của có không được trong một cho các những với này khi để "
              "người từ như đã sẽ cũng thì mà nếu đến trên sau theo tại về ra "
              "vào lại rất nhiều bị đó ở",
        "pl": "w i na z się nie do to że jest o jak ale po co tak za od przez "
              "przy są być może który która które oraz już tylko jego jej ich "
              "był była było dla ze czy",
    }.items()
}

# letters that (almost) only one of these languages uses
_LETTERS = {
    "tr": re.compile("[ığş]"),
    "vi": re.compile("[ơưđ\u1ea0-\u1ef9]"),
    "pl": re.compile("[łąęśżźćń]"),
}
_ANY_LETTER_RE = re.compile("|".join(r.pattern for r in _LETTERS.values()))
_WORD_LANGUAGES: dict[str, tuple[str, ...]] = {
    word: tuple(lang for lang, words in _PROFILES.items() if word in words)
    for word in frozenset().union(*_PROFILES.values())}


def strip_non_prose(text: str) -> str:
    """Remove code, shell/doctest lines and URLs before looking at words."""
    text = _CODE_RE.sub(" ", text)
    text = _DOCTEST_RE.sub(" ", text)
    return _URL_RE.sub(" ", text)


_ASCII_LETTERS_RE = re.compile("[A-Za-z]+")


def script_counts(text: str) -> dict[str, int]:
    """Characters per writing system (only the ones present)."""
    if text.isascii():                      # the common case, much cheaper
        n = sum(map(len, _ASCII_LETTERS_RE.findall(text)))
        return {"latin": n} if n else {}
    counts = {name: len(rx.findall(text)) for name, rx in _SCRIPTS}
    return {name: n for name, n in counts.items() if n}


def dominant_script(text: str) -> str:
    """The main writing system of ``text``'s prose ('' when it has none).

    A non-Latin script wins from 30% of the letters: technical prose in other
    scripts is full of Latin product names and keywords.
    """
    return _script_of(strip_non_prose(text[:_SAMPLE_CHARS]))


def _script_of(prose: str) -> str:
    counts = script_counts(prose)
    if not counts:
        return ""
    if "kana" in counts:                      # Japanese mixes kana and kanji
        counts["cjk"] = counts.get("cjk", 0) + counts.pop("kana")
    others = {k: v for k, v in counts.items() if k != "latin"}
    if others:
        script, n = max(others.items(), key=lambda kv: kv[1])
        if n >= 3 and n >= 0.3 * sum(counts.values()):
            return script
    return "latin" if counts.get("latin") else ""


def _latin_language(prose: str) -> tuple[str, float]:
    words = _WORD_RE.findall(unicodedata.normalize("NFC", prose))
    if len(words) < 4:
        return "unknown", 0.0
    hits = dict.fromkeys(_PROFILES, 0)
    # words repeat a lot: look each distinct one up once
    for word, n in Counter(map(str.lower, words)).items():
        langs = _WORD_LANGUAGES.get(word, ())
        for lang in langs:
            hits[lang] += n
        if not word.isascii() and _ANY_LETTER_RE.search(word):
            for lang, rx in _LETTERS.items():
                if lang not in langs and rx.search(word):
                    hits[lang] += n
    (best, n), (_, runner_up) = sorted(hits.items(), key=lambda kv: -kv[1])[:2]
    coverage = n / len(words)
    # a few function words, clearly more of them than of any other language
    if n < 2 or coverage < 0.15 or n - runner_up < max(1, 0.15 * n):
        return "unknown", round(coverage, 2)
    margin = (n - runner_up) / n
    volume = min(1.0, n / 8)
    return best, round(0.5 + 0.49 * min(1.0, margin * 1.5) * volume, 2)


def detect_language(text: str) -> tuple[str, float]:
    """``(ISO 639-1 code, confidence)`` of the prose in ``text``.

    Returns ``("", 0.0)`` when there is no prose and ``("unknown", c)`` when
    the evidence does not identify one language.
    """
    prose = strip_non_prose((text or "")[:_SAMPLE_CHARS])
    script = _script_of(prose)
    if not script:
        return "", 0.0
    if script == "latin":
        return _latin_language(prose)
    counts = script_counts(prose)
    letters = sum(counts.values())
    hits = counts.get(script, 0)
    if script == "cjk":
        hits += counts.get("kana", 0)
    lang = _SCRIPT_LANGUAGE[script]
    if script == "cjk" and counts.get("kana", 0) >= 0.05 * hits:
        lang = "ja"
    elif script == "arabic":
        if _URDU_RE.search(prose):
            lang = "ur"
        elif len(_PERSIAN_RE.findall(prose)) > len(_ARABIC_RE.findall(prose)):
            lang = "fa"
    elif script == "cyrillic" and _UKRAINIAN_RE.search(prose):
        lang = "uk"
    elif script == "bengali" and _ASSAMESE_RE.search(prose):
        lang = "as"
    elif script == "devanagari":
        hindi = len(_HINDI_RE.findall(prose))
        marathi = len(_MARATHI_RE.findall(prose))
        nepali = len(_NEPALI_RE.findall(prose))
        if max(marathi, nepali) >= 1 and max(marathi, nepali) > hindi:
            lang = "mr" if marathi >= nepali else "ne"
    share = hits / letters if letters else 0.0
    return lang, round(min(0.99, 0.6 + 0.4 * share), 2)
