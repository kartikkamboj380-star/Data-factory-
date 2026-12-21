"""Structured record extraction: generic documents -> typed training records.

A scraped page arrives as one big ``text`` blob.  Training data should not be:
this module splits a cleaned document record into typed children:

* ``coding_qa``       — fenced code block + task instruction + explanation
* ``code``            — code block without a usable instruction
* ``qa``              — question heading (``## ... ?``, ``Q:``) + answer prose
* ``docs_chunk``      — remaining instructional prose, labeled by its section
* ``document``        — unchanged record when nothing structured was found

Design rules:
* the parent record is consumed when children are produced (children carry the
  same provenance; no content is silently duplicated)
* ``topic``/``subtopic`` labels come from the record's own titles/headings —
  never from the user prompt (which lives in job metadata only)
* difficulty is a conservative heuristic (keyword buckets + code size)
* pure regex/AST-free CPU work: fast, no model calls
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any

from ..records import Record

# NOTE: content_analysis is imported lazily inside functions below to
# avoid a circular import (quality -> clean -> extract).

log = logging.getLogger("datafactory.structure")

FENCE_RE = re.compile(
    r"^```([\w+#.-]*)[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
Q_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?\?)\s*$", re.M)
QA_LITERAL_RE = re.compile(
    r"^(?:Q[:.)]\s*(.+?)\s*$)\n+\s*(?:A[:.)]\s*(.+?)\s*$)",
    re.I | re.S | re.M)
MIN_CODE_LINES = 3
MIN_CODE_CHARS = 60
MIN_PROSE_CHARS = 120
MAX_INSTRUCTION_CHARS = 600


def derive_topic_label(rec: Record, max_len: int = 80) -> str:
    """A short, content-derived topic label — never the user prompt.

    Generic navigation headings ("Contents", "Usage", "Installation", ...)
    are only used when nothing more specific exists; a fallback label is
    derived from the first meaningful sentence instead, and the original
    heading stays available in record metadata.
    """
    from ..quality.content_analysis import GENERIC_HEADINGS
    candidates: list[str] = []
    # headings inside the text are the most specific signal
    headings = [m.group(2).strip() for m in HEADING_RE.finditer(rec.text or "")]
    specific = [h for h in headings if h.lower() not in GENERIC_HEADINGS]
    candidates.extend(h for h in specific if 4 <= len(h) <= max_len)
    generic = [h for h in headings if h.lower() in GENERIC_HEADINGS]
    if specific:
        for g in generic[:1]:
            rec.extraction.setdefault("original_heading", g)
    if rec.title and rec.title.strip():
        candidates.append(rec.title.strip())
    if rec.subtopic:
        candidates.append(rec.subtopic)
    if (rec.extraction or {}).get("keywords"):
        kw = rec.extraction["keywords"]
        if isinstance(kw, list) and kw:
            candidates.append(str(kw[0]).replace("-", " "))
    for cand in candidates:
        cand = re.sub(r"\s+", " ", cand).strip()
        # reject labels that look like scraped chrome or the whole prompt
        if not cand or len(cand) < 4:
            continue
        if len(cand) > max_len:
            cand = cand[:max_len - 3].rstrip() + "..."
        if cand.lower() == (rec.text or "").strip().lower()[:max_len]:
            continue
        return cand
    # last resort: derive from the first meaningful content sentence
    for sent in re.split(r"(?<=[.!?])\s+|\n+", (rec.text or "")):
        sent = sent.strip().lstrip("#*- ")
        words = sent.split()
        if len(words) >= 5 and sent.lower() not in GENERIC_HEADINGS:
            label = " ".join(words[:10])
            return label[:max_len - 3].rstrip() + ("..." if len(words) > 10
                                                   else "")
    return "general"


def estimate_difficulty(text: str, code: str = "",
                        record_type: str = "") -> str:
    """Transparent difficulty level ("" = honest unknown).

    Thin wrapper over :func:`classify_difficulty`; the full
    (level, confidence, reasons) triple is stored on records by the
    cleaning pipeline via ``record.checks['difficulty']``.
    """
    from ..quality.content_analysis import classify_difficulty
    level, _conf, _reasons = classify_difficulty(text, code, record_type)
    return level


def _clean_instruction(text: str) -> str:
    """Nearest preceding prose -> a task-like instruction line."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # drop list markers / bold chrome
    text = re.sub(r"^[-*•\d.)\s]+", "", text).strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    return text[:MAX_INSTRUCTION_CHARS].strip()


def _split_around_fences(text: str) -> list[tuple[str, str, str, int, int]]:
    """Yield (segment_text, fence_lang, fence_code, fence_start, fence_end).

    Prose segments come before their following fence (or empty for the tail).
    """
    out: list[tuple[str, str, str, int, int]] = []
    pos = 0
    for m in FENCE_RE.finditer(text):
        prose = text[pos:m.start()]
        out.append((prose, m.group(1) or "", m.group(2) or "",
                    m.start(), m.end()))
        pos = m.end()
    out.append((text[pos:], "", "", len(text), len(text)))
    return out


def _prose_segments(text: str) -> list[tuple[str, str]]:
    """(heading_context, segment_text) for prose chunks of a document."""
    segments: list[tuple[str, str]] = []
    headings = [(m.start(), m.group(2).strip())
                for m in HEADING_RE.finditer(text)]
    blocks = re.split(r"\n\s*\n", text)
    pos = 0
    current_heading = ""
    for block in blocks:
        block_pos = text.find(block, pos)
        pos = block_pos + len(block)
        while headings and headings[0][0] < block_pos + len(block):
            current_heading = headings.pop(0)[1]
        if len(block.strip()) >= MIN_PROSE_CHARS:
            segments.append((current_heading, block.strip()))
    return segments


def structure_records(rec: Record, min_prose: int = MIN_PROSE_CHARS) -> list[Record]:
    """Expand a cleaned document record into typed structured records.

    Returns ``[rec]`` unchanged when no structure can be extracted.
    Never raises; provenance, license and quality metadata are inherited.
    """
    from ..quality.content_analysis import (classify_difficulty,
                                            trim_incomplete)
    text = rec.text or ""
    if rec.record_type not in ("document", "docs_chunk") or not text:
        return [rec]
    # markdown-ish or code-ish content only; JSON dumps are already handled
    if rec.content_type in ("json", "csv"):
        return [rec]

    children: list[Record] = []
    fences = _split_around_fences(text)
    has_code = any(f[2] and len(f[2]) >= MIN_CODE_CHARS
                   and f[2].count("\n") + 1 >= MIN_CODE_LINES
                   for f in fences)

    if has_code:
        # ---------------------------------------------------------- code docs
        base_topic = derive_topic_label(rec)
        part = 0
        heading_stack: list[str] = []
        for i, (prose, lang, code, start, end) in enumerate(fences):
            instruction = _clean_instruction(
                prose.strip().split("\n\n")[-1] if prose.strip() else "")
            heading_m = None
            for hm in HEADING_RE.finditer(prose):
                heading_m = hm
                level = len(hm.group(1))
                title_txt = hm.group(2).strip()
                # maintain a real heading hierarchy (level = # count)
                heading_stack = heading_stack[:max(0, level - 1)]
                heading_stack.append(title_txt)
            section = heading_m.group(2).strip() if heading_m else ""
            section_path = " > ".join(heading_stack[-4:])
            is_code = (bool(code) and len(code) >= MIN_CODE_CHARS
                       and code.count("\n") + 1 >= MIN_CODE_LINES)
            if is_code:
                part += 1
                fields: dict[str, Any] = {
                    "code": code.strip("\n"),
                    "code_language": _norm_lang(
                        lang or rec.extraction.get("code_language", "")),
                }
                if instruction and len(instruction) >= 15:
                    fields["instruction"] = instruction
                    rtype = "coding_qa"
                else:
                    rtype = "code"
                # generic section headings ("Usage", "Installation") are
                # poor semantic titles: fall back to the deepest
                # non-generic ancestor in the heading path, then the
                # content-derived base topic
                child_topic = section or base_topic
                if section and section.lower() in _generic_headings():
                    non_generic = [h for h in heading_stack
                                   if h.lower() not in _generic_headings()]
                    child_topic = (" > ".join(non_generic[-2:])
                                   if non_generic else base_topic)
                    subtopic_txt = (section + " (" + non_generic[-1] + ")"
                                    if non_generic else section)
                else:
                    subtopic_txt = section
                child = _child(rec, rtype, fields, part,
                               topic=child_topic,
                               subtopic=subtopic_txt or "",
                               section_path=section_path)
                level, conf, dreasons = classify_difficulty(
                    instruction, fields["code"], rtype)
                child.difficulty = level
                child.checks["difficulty_evidence"] = {
                    "level": level, "confidence": conf,
                    "reasons": dreasons}
                if rtype == "coding_qa":
                    # explanation: prose paragraph following the code block
                    following = (fences[i + 1][0].strip()
                                 if i + 1 < len(fences) else "")
                    if following:
                        expl = re.sub(r"\s+", " ", following.split("\n\n")[0])
                        if 20 <= len(expl) <= 2000:
                            child.fields["explanation"] = expl[:2000]
                children.append(child)
            elif prose and len(prose.strip()) >= min_prose:
                part += 1
                body = prose.strip()
                qa = _qa_from_prose(body)
                if qa is not None:
                    children.append(_child(
                        rec, "qa", qa, part, topic=qa["question"][:80],
                        subtopic=section or base_topic,
                        section_path=section_path))
                else:
                    # chunk completeness: trim mid-sentence edges; when the
                    # remainder would be too small the cleaner quarantines
                    trimmed, actions = trim_incomplete(body)
                    if trimmed != body:
                        body = trimmed
                        _child_note = {"chunk_actions": actions}
                    else:
                        _child_note = {}
                    ch = _child(
                        rec, "docs_chunk", {"section": section or "",
                                            "body": body},
                        part, topic=section or base_topic,
                        subtopic=section or "",
                        section_path=section_path)
                    if _child_note:
                        ch.checks.setdefault("chunk_evidence", {})
                        ch.checks["chunk_evidence"].update(_child_note)
                    children.append(ch)
        if children:
            return children

    # ------------------------------------------------------------ QA pairs
    qa_children: list[Record] = []
    # (code docs handled above; pure-QA docs take this path)
    for m in Q_HEADING_RE.finditer(text):
        question = m.group(2).strip()
        if len(question) < 12:
            continue
        answer_start = m.end()
        next_heading = Q_HEADING_RE.search(text, answer_start)
        answer = text[answer_start:next_heading.start() if next_heading
                      else len(text)].strip()
        answer = re.sub(r"\n{3,}", "\n\n", answer)
        if len(answer) < 40:
            continue
        qa_children.append(_child(
            rec, "qa",
            {"question": question[:500], "answer": answer[:20000]},
            len(qa_children) + 1,
            topic=question[:80], subtopic=derive_topic_label(rec),
            section_path=question[:120]))
    if len(qa_children) >= 1 and not has_code:
        return qa_children

    # literal Q:/A: pairs
    lit = list(QA_LITERAL_RE.finditer(text))
    if lit and not has_code:
        out: list[Record] = []
        for m in lit:
            q, a = m.group(1).strip(), m.group(2).strip()
            if len(q) >= 12 and len(a) >= 40:
                out.append(_child(rec, "qa",
                                  {"question": q[:500], "answer": a[:20000]},
                                  len(out) + 1, topic=q[:80],
                                  subtopic=derive_topic_label(rec)))
        if out:
            return out

    # ------------------------------------------------- unstructured document
    if rec.record_type == "document" and len(text) >= min_prose:
        rec.record_type = "docs_chunk"
        if not rec.topic or rec.topic == (rec.extraction or {}).get("prompt"):
            rec.topic = derive_topic_label(rec)
        rec.fields.setdefault("section", "")
        return [rec]
    return [rec]


def _qa_from_prose(prose: str) -> dict[str, Any] | None:
    """A prose segment under a question heading becomes a QA record."""
    m = Q_HEADING_RE.search(prose)
    if not m:
        return None
    question = m.group(2).strip()
    answer = prose[m.end():].strip()
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    if len(question) < 12 or len(answer) < 40:
        return None
    return {"question": question[:500], "answer": answer[:20000]}


def _norm_lang(lang: str) -> str:
    lang = (lang or "").strip().lower()
    aliases = {
        "py": "python", "py3": "python", "js": "javascript",
        "node": "javascript", "ts": "typescript", "c++": "cpp", "cxx": "cpp",
        "cs": "csharp", "c#": "csharp", "sh": "shell", "bash": "shell",
        "yml": "yaml", "rb": "ruby", "golang": "go",
    }
    return aliases.get(lang, lang)


def _generic_headings() -> frozenset[str]:
    """Generic headings (lazy import to avoid a circular dependency)."""
    from ..quality.content_analysis import GENERIC_HEADINGS
    return GENERIC_HEADINGS


def _child(parent: Record, record_type: str, fields: dict[str, Any],
           part: int, topic: str = "", subtopic: str = "",
           section_path: str = "") -> Record:
    """Build a typed child record inheriting the parent's provenance.

    Language (prose and code) is detected per child — never inherited as a
    guess from the parent repository — with confidence + evidence recorded
    in ``checks``.  The heading path and any original (possibly generic)
    heading are preserved as metadata.
    """
    from ..quality.content_analysis import (detect_code_language,
                                            detect_prose_language)
    text = _child_text(record_type, fields)
    child = replace(parent)
    child.id = ""                                  # recomputed from content
    child.record_type = record_type
    child.fields = fields
    child.text = text
    child.title = (topic or parent.title)[:120]
    child.topic = (topic or parent.topic)[:80]
    child.subtopic = (subtopic or "")[:120]
    child.duplicate_of = ""
    child.verdict = parent.verdict
    child.verdict_reasons = list(parent.verdict_reasons)
    child.checks = dict(parent.checks)
    child.quality_scores = dict(parent.quality_scores)
    child.verification_evidence = []
    child.extraction = {**parent.extraction,
                        "structured": True, "part": part,
                        "parent_id": parent.id}
    if section_path:
        child.extraction["section_path"] = section_path[-300:]
    if parent.extraction.get("original_heading"):
        child.extraction.setdefault("original_heading",
                                    parent.extraction["original_heading"])
    # honest per-record language: code language from content when the fence
    # did not declare one; prose language via script/stopword heuristic
    lang_ev: dict[str, Any] = {}
    if record_type in ("code", "coding_qa", "code_completion"):
        declared = str(fields.get("code_language", "") or "")
        lang, conf = detect_code_language(fields.get("code", "") or "",
                                          declared)
        fields["code_language"] = lang or declared
        if lang and not declared:
            lang_ev["code_language_detected"] = lang
            lang_ev["code_language_confidence"] = conf
    else:
        plang, pconf = detect_prose_language(text)
        if plang and plang != "unknown":
            child.language = plang
            lang_ev["prose_language_confidence"] = pconf
        else:
            child.language = ""
            lang_ev["prose_language"] = "unknown"
            lang_ev["reason"] = "low_confidence_no_guess"
    if lang_ev:
        child.checks["language_evidence"] = lang_ev
    child.finalize()
    return child


def _child_text(record_type: str, fields: dict[str, Any]) -> str:
    """Canonical text content for a typed child (used for dedup + export)."""
    if record_type in ("coding_qa", "code"):
        parts = [fields.get("instruction", ""), fields.get("code", "")]
        if record_type == "coding_qa":
            parts.append(fields.get("explanation", ""))
        return "\n\n".join(p for p in parts if p)
    if record_type in ("qa", "gk", "math", "reasoning"):
        return f"Q: {fields.get('question', '')}\n\nA: {fields.get('answer', '')}"
    if record_type == "mcq":
        opts = fields.get("options", [])
        return (f"Q: {fields.get('question', '')}\n"
                + "\n".join(f"- {o}" for o in opts)
                + f"\n\nA: {fields.get('answer', '')}")
    if record_type == "instruction":
        return (f"{fields.get('instruction', '')}\n\n"
                f"{fields.get('output', '')}").strip()
    if record_type == "docs_chunk":
        return fields.get("body", "") or fields.get("section", "")
    return fields.get("body", "") or ""
