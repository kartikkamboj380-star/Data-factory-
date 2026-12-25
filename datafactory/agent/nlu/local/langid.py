"""Layer 1 — fast language identification (no model download required).

Honesty notes baked into the result:
* ``method`` names the layer that actually decided ("script",
  "romanized_lexicon", "function_words", "fasttext", "langdetect", "default");
* ``models_used`` records whether an optional model/library was *available and
  used* — never a claim that fastText ran when it did not.

Layered order (cheap → optional/expensive):
1. **Unicode script** evidence: Devanagari ⇒ Hindi. Decisive and free.
2. **Romanized-Hindi (Hinglish)** lexicon: Hindi function words/verbs written
   in Latin script ("ka", "ke", "se", "chahiye", "banao"). Hinglish gets the
   explicit code ``hi-Latn`` rather than being mislabelled as English.
3. **English function-word** coverage.
4. Optional **fastText** (lid.176.ftz, ~1 MB) when the model is present and
   loadable — compact model only, never the 126 MB full model.
5. Optional **langdetect** profile when installed.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

#: strong romanized-Hindi markers: unambiguous in code-switched text and not
#: common English words (so "Create C# data for beginners" stays English)
HINGLISH_TOKENS = frozenset("""
ka ke ki ko se mein par aur hai hain tha thi tak
banao banaye banaiye banayein karo kari karee karke
chahiye chahie mujhe mujhko tumhe apna apni apne
wala wale wali liye kyun kyun kaise kahan kitna kitni
zyada bahut bohat dijiye diya sakta sakte sakti
hota hoti hone jata jate jati dete deti aap aapko
isme usme isko usse ise matlab deta
""".split())

#: short/ambiguous romanized words: only count when strong evidence exists
#: already (prevents "data do", "kar", "de" from flipping English requests)
HINGLISH_WEAK = frozenset("""
kr kar do de ho ko bhii v
""".split())

#: romanized Hindi multi-word verb phrases (strong Hinglish evidence)
HINGLISH_MULTIWORD = ("ka data", "ke data", "ki data", "bana do",
                      "collect karo", "create karo", "data chahiye",
                      "dhoondh", "samjha", "padhao", "sikha")

ENGLISH_FUNCTION = frozenset("""
the a an of and or to for in on with i you we want need please build make
create dataset data collect from about that this it its as be been being
do does did can could would should will shall are was were have has had
""".split())

HINDI_WORDS = frozenset("""
का के की से में को और है हain था थी तक बनाओ करें चाहिए मुझे लिए कैसे
कहाँ कितना बहुत ज्यादा कम डेटा संग्रह इकट्ठा
""".split())

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_WORD = re.compile(r"[A-Za-z']{2,}|[\u0900-\u097F]+")

_FASTTEXT_MODEL_ENV = "DATAFACTORY_FASTTEXT_LID"
_fasttext_cache: dict[str, Any] = {"tried": False, "model": None,
                                   "error": ""}


def _find_fasttext_model() -> tuple[str, str]:
    """Return (path, origin) of a *compact* lid.176.ftz model, else ("", "").

    Only the .ftz (quantized, ~1 MB) model is accepted — loading the 126 MB
    full model would be unjustified for request classification.
    """
    env = os.environ.get(_FASTTEXT_MODEL_ENV, "")
    candidates = [
        (env, "env:DATAFACTORY_FASTTEXT_LID") if env else ("", ""),
        ("models/lid.176.ftz", "repo:models/lid.176.ftz"),
        (os.path.expanduser("~/.cache/fasttext/lid.176.ftz"), "user_cache"),
    ]
    for path, origin in candidates:
        if path and path.endswith(".ftz") and os.path.isfile(path):
            return path, origin
    return "", ""


def _fasttext_predict(text: str) -> tuple[str, float, str]:
    """(lang, confidence, note) using fastText if installed + model present."""
    try:
        import fasttext  # type: ignore
    except Exception:  # noqa: BLE001 - optional dependency
        return "", 0.0, "fasttext not installed"
    cache = _fasttext_cache
    if not cache["tried"]:
        cache["tried"] = True
        path, origin = _find_fasttext_model()
        if not path:
            cache["error"] = "no lid.176.ftz model found (not downloaded)"
        else:
            try:
                cache["model"] = fasttext.load_model(path)
                cache["origin"] = origin
            except Exception as exc:  # noqa: BLE001
                cache["error"] = f"model load failed: {exc}"
    model = cache.get("model")
    if model is None:
        return "", 0.0, cache.get("error") or "fasttext unavailable"
    clean = " ".join((text or "").split()) or " "
    label, probs = model.predict(clean, k=1)
    lang = label[0].replace("__label__", "")
    return lang, float(probs[0][0]), f"fasttext:{cache.get('origin', '')}"


@dataclass
class LangId:
    """The identification result for one request."""

    lang: str = "en"
    confidence: float = 0.0
    method: str = "default"
    signals: dict[str, float] = field(default_factory=dict)
    models_used: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"lang": self.lang, "confidence": round(self.confidence, 3),
                "method": self.method,
                "signals": {k: round(v, 3) for k, v in self.signals.items()},
                "models_used": self.models_used, "note": self.note}


def detect(text: str, *, use_fasttext: bool = True,
           use_langdetect: bool = True) -> LangId:
    """Identify the *instruction* language of a dataset request."""
    raw = text or ""
    sample = unicodedata.normalize("NFC", raw)
    dev = len(_DEVANAGARI.findall(sample))
    letters = max(1, len(re.findall(r"\w", sample, re.UNICODE)))
    dev_ratio = dev / letters
    toks = [t.lower() for t in _WORD.findall(sample)]
    if not toks and not dev:
        return LangId(lang="", confidence=0.0, method="empty_input",
                      note="no linguistic content to identify")

    strong = [t for t in toks if t in HINGLISH_TOKENS]
    weak = [t for t in toks if t in HINGLISH_WEAK]
    # weak tokens only count when strong evidence already exists
    hinglish_hits = strong + (weak if len(strong) >= 1 else [])
    multiword = [m for m in HINGLISH_MULTIWORD if m in sample.lower()]
    if multiword and not strong:
        hinglish_hits = multiword
    eng_hits = [t for t in toks if t in ENGLISH_FUNCTION]
    hin_hits = [t for t in toks if t in HINDI_WORDS]
    signals = {
        "devanagari_ratio": dev_ratio,
        "hinglish_token_ratio": len(hinglish_hits) / max(1, len(toks)),
        "hinglish_strong": float(len(strong)),
        "english_function_ratio": len(eng_hits) / max(1, len(toks)),
        "hindi_word_ratio": len(hin_hits) / max(1, len(toks)),
    }

    # 1) script evidence is decisive
    if dev_ratio >= 0.15:
        return LangId(lang="hi", confidence=min(0.99, 0.7 + dev_ratio),
                      method="script", signals=signals,
                      note=f"{dev} Devanagari characters")
    # 2) romanized Hindi / Hinglish
    if len(strong) >= 2 or (multiword and len(strong) >= 1):
        conf = min(0.95, 0.55 + 0.1 * len(strong) + 0.05 * len(multiword))
        return LangId(lang="hi-Latn", confidence=conf,
                      method="romanized_lexicon", signals=signals,
                      note="hindi tokens in latin script: "
                          + ",".join(sorted(set(hinglish_hits))[:5]))
    if len(hin_hits) >= 2 and not eng_hits:
        return LangId(lang="hi", confidence=0.7, method="romanized_lexicon",
                      signals=signals, note="romanized hindi words")
    # 3) English function words
    if signals["english_function_ratio"] >= 0.12:
        return LangId(lang="en",
                      confidence=min(0.9, 0.6
                                     + 2.0 * signals["english_function_ratio"]),
                      method="function_words", signals=signals)

    models: list[str] = []
    note = ""
    # 4) optional fastText (compact model only)
    if use_fasttext:
        lang, conf, ft_note = _fasttext_predict(sample)
        if lang and conf:
            models.append("fasttext lid.176.ftz")
            return LangId(lang=lang, confidence=conf, method="fasttext",
                          signals=signals, models_used=models)
        note = ft_note or note
    # 5) optional langdetect profile
    if use_langdetect:
        try:
            from langdetect import detect as _ld  # type: ignore
            from langdetect import detect_langs   # type: ignore
            best = sorted(detect_langs(sample), key=lambda d: -d.prob)[0]
            models.append("langdetect")
            return LangId(lang=str(best.lang), confidence=float(best.prob),
                          method="langdetect", signals=signals,
                          models_used=models)
        except Exception as exc:  # noqa: BLE001 - optional dependency
            note = f"langdetect unavailable: {type(exc).__name__}"
    # 6) honest low-confidence default
    if eng_hits:
        return LangId(lang="en", confidence=0.45, method="default",
                      signals=signals, models_used=models,
                      note=(note + "; " if note else "")
                      + "weak evidence; defaulted to en")
    return LangId(lang="", confidence=0.0, method="undetermined",
                  signals=signals, models_used=models,
                  note=note or "no language evidence")
