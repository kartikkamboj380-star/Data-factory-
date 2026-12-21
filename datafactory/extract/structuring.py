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


def derive_topic_label(rec: Record, max_len: int = 80) -> str:
    """A short, content-derived topic label — never the user prompt."""
    candidates: list[str] = []
    # headings inside the text are the most specific signal
    headings = [m.group(2).strip() for m in HEADING_RE.finditer(rec.text or "")]
    candidates.extend(h for h in headings if 4 <= len(h) <= max_len)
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
    return "general"


def estimate_difficulty(text: str, code: str = "") -> str:
    """Conservative beginner/intermediate/advanced heuristic."""
    hay = f"{text}\n{code}".lower()
    adv = sum(1 for h in _ADVANCED_HINTS if h in hay)
    inter = sum(1 for h in _INTERMEDIATE_HINTS if h in hay)
    beg = sum(1 for h in _BEGINNER_HINTS if h in hay)
    code_len = len(code or "")
    if adv >= 2 or (adv >= 1 and code_len > 800):
        return "advanced"
    if inter >= 2 or (inter >= 1 and beg == 0) or code_len > 400:
        return "intermediate"
    return "beginner"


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
        for i, (prose, lang, code, start, end) in enumerate(fences):
            instruction = _clean_instruction(
                prose.strip().split("\n\n")[-1] if prose.strip() else "")
            heading_m = None
            for hm in HEADING_RE.finditer(prose):
                heading_m = hm
            section = heading_m.group(2).strip() if heading_m else ""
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
                child = _child(rec, rtype, fields, part,
                               topic=section or base_topic,
                               subtopic=section or "")
                if rtype == "coding_qa":
                    child.difficulty = estimate_difficulty(
                        instruction, fields["code"])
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
                qa = _qa_from_prose(prose.strip())
                if qa is not None:
                    children.append(_child(
                        rec, "qa", qa, part, topic=qa["question"][:80],
                        subtopic=section or base_topic))
                else:
                    children.append(_child(
                        rec, "docs_chunk", {"section": section or "",
                                            "body": prose.strip()},
                        part, topic=section or base_topic, subtopic=section))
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
            topic=question[:80], subtopic=derive_topic_label(rec)))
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


def _child(parent: Record, record_type: str, fields: dict[str, Any],
           part: int, topic: str = "", subtopic: str = "") -> Record:
    """Build a typed child record inheriting the parent's provenance."""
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
