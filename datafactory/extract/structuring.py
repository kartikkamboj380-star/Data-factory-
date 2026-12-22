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
from ast import (
    AnnAssign,
    Assign,
    AsyncFunctionDef,
    AugAssign,
    BinOp,
    Call,
    ClassDef,
    Compare,
    For,
    FunctionDef,
    If,
    Import,
    ImportFrom,
    Load,
    Name,
    Return,
    Try,
    While,
    With,
    walk,
)
from ast import parse as parse_python
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from ..discovery.reference_sources import CURATED_PROVIDERS
from ..records import Record
from .chunking import (
    CHUNK_MAX_CHARS,
    CHUNK_MIN_CHARS,
    Block,
    Section,
    is_boilerplate_path,
    is_link_list,
    split_blocks,
    split_sections,
)

# NOTE: content_analysis is imported lazily inside functions below to
# avoid a circular import (quality -> clean -> extract).

log = logging.getLogger("datafactory.structure")

QA_LITERAL_RE = re.compile(
    r"^(?:Q[:.)]\s*(.+?)\s*$)\n+\s*(?:A[:.)]\s*(.+?)\s*$)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE)
MIN_CODE_LINES = 3
MIN_CODE_CHARS = 60
MIN_PROSE_CHARS = 120
MIN_LOST_PROSE_CHARS = 80
MAX_INSTRUCTION_CHARS = 600

# In README-style sources (not curated references or local files), teaching
# datasets skip project housekeeping: setup sections, the "this library is..."
# introduction and questions that only make sense on their own page.  For
# programming topics they keep only material that shows code in the topic's
# language: the rest of a README is mostly about the project.
_CONTEXT_SOURCES = CURATED_PROVIDERS | {"local"}
_SETUP_HEADING_RE = re.compile(
    r"\b(install(ation|ing|s)?|requirements?|dependenc(y|ies)|prerequisites|"
    r"set ?up|setting up)\b|^\W*environments?\W*$", re.IGNORECASE)
_PROJECT_HEADING_RE = re.compile(
    r"\W*(development|developer guide|endorsement\b.*|road ?map|funding|"
    r"project status|maintainers?|how to use th(is|e) (repo(sitory)?|project)"
    r")\W*$", re.IGNORECASE)
_SELF_DESCRIPTION_RE = re.compile(
    r"\bthis (project|repo(sitory)?|package|library|module|tool|software|"
    r"collection|book|code)\b|\bsource code (for|of)\b|\bwelcome to\b|"
    r"\bis (a|an) [\w ,+*-]{0,60}?\b(library|package|framework|toolkit|tool|"
    r"module|implementation|wrapper|port|extension|plugin|client|sdk)\b",
    re.IGNORECASE)
_ANAPHORIC_RE = re.compile(r"\b(this|these|it)\b", re.IGNORECASE)
_SHELL_TAGS = frozenset({"bash", "sh", "shell", "console", "zsh", "batch",
                         "bat", "powershell", "ps1", "cmd", "shell-session"})
# fences that hold program output, logs or diagrams rather than code
_OUTPUT_TAGS = frozenset({"text", "txt", "none", "output", "plain",
                          "plaintext", "log", "logs", "mermaid", "diagram",
                          "ascii"})
_CODE_NODES = (AnnAssign, Assign, AsyncFunctionDef, AugAssign, BinOp, Call,
               ClassDef, Compare, For, FunctionDef, If, Import, ImportFrom,
               Return, Try, While, With)
MAX_OUTPUT_CHARS = 2000
# Python 2 print statements and exception clauses (READMEs that use them
# teach a language that no longer runs)
_PYTHON2_RE = re.compile(
    r"^[ \t]*(?:>>> )?print[ \t]+(?![(=.\[,)])(?:>>|[\w\"'%-])"
    r"|^[ \t]*except[ \t]+[\w.]+[ \t]*,[ \t]*\w+[ \t]*:", re.MULTILINE)
# labels that set two code blocks against each other, heading a paragraph
_CONTRAST_RE = re.compile(
    r"^[\W_]*(bad|good|wrong|right|correct|incorrect|don'?t|do|yes|no|avoid|"
    r"prefer|(even )?better|worse)\b([^\w\n]*$|[^\n]{0,40}:[*_ ]*$|[*_ ]{0,3}:)",
    re.IGNORECASE | re.MULTILINE)
# fence tags naming a topic language (for other languages: the name itself)
FENCE_TAGS = {
    "python": ("python", "py", "pycon", "python3", "py3", "ipython"),
    "javascript": ("javascript", "js", "jsx", "node", "mjs"),
    "typescript": ("typescript", "ts", "tsx"),
    "rust": ("rust", "rs"), "java": ("java",),
    "c#": ("csharp", "cs", "c#"), "c++": ("cpp", "c++", "cxx", "cc"),
    "go": ("go", "golang"),
}


def derive_topic_label(rec: Record, max_len: int = 80) -> str:
    """A short, content-derived topic label — never the user prompt.

    Generic navigation headings ("Contents", "Usage", "Installation", ...)
    are only used when nothing more specific exists; a fallback label is
    derived from the first meaningful sentence instead, and the original
    heading stays available in record metadata.
    """
    from ..quality.content_analysis import is_generic_heading
    candidates: list[str] = []
    # headings inside the text are the most specific signal (not the "#"
    # comments of code blocks)
    headings = [s.heading for s in split_sections(rec.text or "")
                if s.heading and not _is_project_name(s.heading, rec)]
    specific = [h for h in headings if not is_generic_heading(h)]
    candidates.extend(h for h in specific if 4 <= len(h) <= max_len)
    generic = [h for h in headings if is_generic_heading(h)]
    if specific:
        for g in generic[:1]:
            rec.extraction.setdefault("original_heading", g)
    if (rec.title and rec.title.strip()
            and not _is_project_name(rec.title, rec)):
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
        sent = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", sent.strip())
        sent = re.sub(r"<[^>]+>", " ", sent).replace("`", "")
        sent = sent.strip().lstrip("#*- ")
        words = sent.split()
        if (len(words) >= 5 and not is_generic_heading(sent)
                and not _is_project_name(sent, rec)):
            label = " ".join(words[:10]).rstrip(":,;")
            return label[:max_len - 3].rstrip() + ("..." if len(words) > 10
                                                   else "")
    return "general"


def _is_project_name(heading: str, rec: Record) -> bool:
    """A repository name is not a topic.  Curated manuals use plain words
    for both ("typing"), so there only compound names count."""
    name = (rec.source_id or "").rstrip("/").rsplit("/", 1)[-1]
    if rec.source_provider in CURATED_PROVIDERS and not re.search(r"[-_]", name):
        return False
    slug = re.sub(r"[\W_]+", "", name).lower()
    if slug and re.sub(r"[\W_]+", "", heading).lower() == slug:
        return True
    # "particle swarm optimization - simple" for repo
    # "nathanrooy/particle-swarm-optimization": the name plus a short tail
    repo_words = re.findall(r"[a-z0-9]+", name.lower())
    head_words = re.findall(r"[a-z0-9]+", heading.lower())
    if not repo_words or not 0 < len(head_words) - len(repo_words) <= 4:
        return False
    n = len(repo_words)
    return any(head_words[i:i + n] == repo_words
               for i in range(len(head_words) - n + 1))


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
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"^[-*•\d.)\s]+", "", text).strip()
    return text[:MAX_INSTRUCTION_CHARS].strip()


def is_program_code(lang: str, code: str) -> bool:
    """Whether a fenced block is code rather than output, a diagram or
    prose fenced for layout (untagged blocks need content evidence)."""
    lang = (lang or "").strip().lower()
    if lang:
        return lang not in _OUTPUT_TAGS
    from ..quality.code_verify import python_sources
    from ..quality.content_analysis import detect_code_language
    if detect_code_language(code)[0]:
        return True
    try:
        tree = parse_python("\n".join(python_sources(code)))
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, _CODE_NODES) for node in walk(tree))


def shows_code(text: str, language: str = "") -> bool:
    """Whether ``text`` has a fenced program code block in ``language``
    (any language but shell commands when ``language`` is empty)."""
    from ..quality.content_analysis import detect_code_language
    wanted = FENCE_TAGS.get(language, (language,)) if language else ()
    for section in split_sections(text):
        for block in section.blocks:
            if (block.kind != "code" or len(block.code.strip()) < 20
                    or not is_program_code(block.lang, block.code)):
                continue
            lang = (block.lang or detect_code_language(block.code)[0]).lower()
            if not lang and language == "python":
                lang = "python"     # is_program_code parsed it as Python
            if lang in wanted if wanted else lang not in _SHELL_TAGS:
                return True
    return False


def _is_python2(text: str, language: str) -> bool:
    return language in ("", "python") and bool(_PYTHON2_RE.search(text))


def _shows_usage(child: Record, language: str) -> bool:
    """A README record worth teaching from: it shows code in ``language``
    with some context (a bare code block has none)."""
    if child.record_type == "code" or _is_python2(child.text, language):
        return False
    if child.record_type == "coding_qa":
        code_language = str(child.fields.get("code_language", "")).lower()
        if not language:
            return code_language not in _SHELL_TAGS
        return code_language in FENCE_TAGS.get(language, (language,))
    return shows_code(child.text, language)


def _is_console(block: Block) -> bool:
    """A terminal session ("$ command" and its output)."""
    return block.code.lstrip().startswith("$ ")


def _qualifies(block: Block) -> bool:
    """A code block substantial enough to be a record of its own."""
    return (block.kind == "code" and len(block.code.strip()) >= MIN_CODE_CHARS
            and block.code.strip("\n").count("\n") + 1 >= MIN_CODE_LINES
            and is_program_code(block.lang, block.code)
            and not _is_console(block))


def _python_names(code: str) -> tuple[set[str], set[str]]:
    """Functions and classes a Python snippet defines, and names it uses."""
    from ..quality.code_verify import python_sources
    try:
        tree = parse_python("\n".join(python_sources(code)))
    except (SyntaxError, ValueError):
        return set(), set()
    nodes = list(walk(tree))
    defined = {n.name for n in nodes if isinstance(
        n, (FunctionDef, AsyncFunctionDef, ClassDef))}
    used = {n.id for n in nodes
            if isinstance(n, Name) and isinstance(n.ctx, Load)}
    return defined, used


def _depends_on_earlier(codes: list[Block]) -> bool:
    """Whether a later example needs a function or class that only an
    earlier one defines (splitting them would lose that context)."""
    earlier: set[str] = set()
    for code in codes:
        defined, used = _python_names(code.code)
        if earlier & (used - defined):
            return True
        earlier |= defined
    return False


def _code_examples(section: Section) -> list[tuple[str, Block, str]] | None:
    """``(instruction, code block, explanation)`` for each code block.

    The paragraph before a block is its instruction, the one after it the
    explanation (a single paragraph between two blocks introduces the second
    one); output shown right after a block starts its explanation.  Returns
    None when other substantial content would be lost; the section is then
    kept whole, code in context.
    """
    gaps: list[list[str]] = [[]]
    codes: list[Block] = []
    outputs: list[list[str]] = []
    unused: list[str] = []
    for block in section.blocks:
        if _qualifies(block):
            codes.append(block)
            gaps.append([])
            outputs.append([])
        elif block.kind == "prose":
            gaps[-1].append(block.text)
        elif (codes and not gaps[-1]
                and (_is_console(block)
                     or not is_program_code(block.lang, block.code))
                and sum(map(len, outputs[-1])) + len(block.text)
                <= MAX_OUTPUT_CHARS):
            outputs[-1].append(block.text)
        else:           # short snippets and stray output
            unused.append(block.text)
    if _depends_on_earlier(codes) or any(
            _CONTRAST_RE.match(p.strip()) for gap in gaps for p in gap):
        return None
    examples = []
    for i, code in enumerate(codes):
        before, after = gaps[i], gaps[i + 1]
        instruction = _clean_instruction(before[-1]) if before else ""
        if not before and not _is_generic(section.heading):
            instruction = section.heading
        unused += before[:-1] if i == 0 else []
        is_last = i == len(codes) - 1
        explanation = ""
        if after and (is_last or len(after) >= 2):
            explanation = re.sub(r"\s+", " ", after[0]).strip()
            if not 20 <= len(explanation) <= 2000:
                unused.append(after[0])
                explanation = ""
        unused += after[1:] if is_last else after[1:-1]
        explanation = _drop_dangling_tail(explanation)
        if outputs[i]:
            explanation = "\n\n".join(
                ["Output:", *outputs[i], explanation]).strip()
        examples.append((instruction, code, explanation))
    if any(len(p.strip()) >= MIN_LOST_PROSE_CHARS for p in unused):
        return None
    return examples


def _document_title(rec: Record, sections: list[Section]) -> str:
    """The single top-level title of a reference-manual page ("" otherwise)."""
    if rec.source_provider not in CURATED_PROVIDERS:
        return ""            # a README's title is usually the project name
    titles = [s.heading for s in sections if s.level == 1 and s.heading]
    if len(titles) != 1 or _is_generic(titles[0]):
        return ""
    name = (rec.source_id or "").rsplit("/", 1)[-1]
    if re.sub(r"\W|_", "", titles[0]).lower() == re.sub(r"\W|_", "", name).lower():
        return ""
    return titles[0]


def _labels(path: tuple[str, ...], base_topic: str,
            document: str, rec: Record) -> tuple[str, str]:
    """(topic, subtopic) from the heading path, skipping generic headings
    and project names.  With a ``document`` title that is the topic and the
    section the subtopic."""
    def is_label(heading: str) -> bool:
        return (not _is_generic(heading)
                and not _is_project_name(heading, rec))

    section = path[-1] if path else ""
    if not section:
        return document or base_topic, ""
    if is_label(section):
        return document or section, section
    if _is_project_name(section, rec):
        section = base_topic
    named = [h for h in path if is_label(h)]
    if not named:
        return document or base_topic, section
    return (document or " > ".join(named[-2:]),
            f"{section} ({named[-1]})")


def _code_child(rec: Record, section: Section, example: tuple[str, Block, str],
                part: int, base_topic: str, document: str = "") -> Record:
    from ..quality.content_analysis import classify_difficulty
    instruction, block, explanation = example
    fields: dict[str, Any] = {
        "code": block.code.strip("\n"),
        "code_language": _norm_lang(
            block.lang or rec.extraction.get("code_language", "")),
    }
    rtype = "code"
    if len(instruction) >= 15:
        fields["instruction"] = instruction
        rtype = "coding_qa"
        if explanation:
            fields["explanation"] = explanation
    topic, subtopic = _labels(section.path, base_topic, document, rec)
    child = _child(rec, rtype, fields, part, topic=topic, subtopic=subtopic,
                   section_path=" > ".join(section.path[-4:]),
                   title=subtopic if document else "")
    level, conf, reasons = classify_difficulty(instruction, fields["code"],
                                               rtype)
    child.difficulty = level
    child.checks["difficulty_evidence"] = {
        "level": level, "confidence": conf, "reasons": reasons}
    return child


# trailing headings or bold labels whose content went elsewhere
_ORPHAN_TAIL_RE = re.compile(
    r"(?:\n[ \t]*\n {0,3}(?:#{1,6} [^\n]*|\*\*[^*\n]+\*\*|\*[^*\n]+:\*))+\s*\Z")
_SENTENCE_GAP_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*\"'(])")


def _drop_dangling_tail(body: str) -> str:
    """Drop headings, labels and lead-in sentences ("... like this:") that
    introduce something no longer there."""
    while body.count("```") % 2 == 0:
        trimmed = _ORPHAN_TAIL_RE.sub("", body).rstrip()
        if trimmed.endswith(":"):
            head, _, last = trimmed.rpartition("\n\n")
            if not re.search(r"(?m)^\s*([-*+|]|\d+\.)\s", last):
                gaps = list(_SENTENCE_GAP_RE.finditer(last))
                last = last[:gaps[-1].start()] if gaps else ""
                trimmed = f"{head}\n\n{last}".strip()
        if trimmed == body:
            break
        body = trimmed
    return body


def _rule_path(section: Section) -> tuple[str, ...]:
    """The level-3 heading path a level-3+ section belongs to ("Rule" with
    its "Pros", "Cons" and "Decision"), else empty."""
    if section.level < 3:
        return ()
    return section.path[:max(1, len(section.path) - (section.level - 3))]


def _pieces(sections: list[Section], chunk_max: int
            ) -> Iterator[tuple[tuple[str, ...], str]]:
    """(heading path, body) pieces.  A section, with its subsections from
    level 3, up to half as large again as ``chunk_max`` stays whole: splitting
    it parts explanations from what they explain."""
    units: list[list[Section]] = []
    for section in sections:
        rule = _rule_path(section)
        if units and rule and _rule_path(units[-1][0]) == rule:
            units[-1].append(section)
        else:
            units.append([section])
    for unit in units:
        whole = "\n\n".join(s.text() for s in unit if s.blocks)
        path = unit[0].path
        rule = _rule_path(unit[0])
        if len(unit) > 1 and path != rule:    # the rule heading has no text
            path, whole = rule, f"### {rule[-1]}\n\n{whole}"
        if len(whole) <= chunk_max * 3 // 2:
            yield path, whole
            continue
        for section in unit:
            if not section.blocks:
                continue
            for blocks in split_blocks(section.blocks, chunk_max):
                yield section.path, Section(section.level, section.path,
                                            blocks).text()


def _doc_chunks(sections: list[Section], chunk_max: int,
                chunk_min: int) -> tuple[list[tuple[tuple[str, ...], str]],
                                         Counter]:
    """(heading path, body) chunks of consecutive prose sections."""
    merged: list[tuple[tuple[str, ...], str]] = []
    for path, body in _pieces(sections, chunk_max):
        if merged:
            before, previous = merged[-1]
            related = (path[:-1] == before[:-1]
                       or path[:len(before)] == before)
            # a small tail may overshoot the target size a little
            limit = chunk_max + (chunk_max // 10
                                 if len(body) < chunk_max // 10 else 0)
            if (related and min(len(previous), len(body)) < chunk_max // 6
                    and len(previous) + len(body) + 2 <= limit):
                # label a parent's short intro by the section it opens
                if path[:len(before)] == before and len(previous) < len(body):
                    before = path
                merged[-1] = (before, f"{previous}\n\n{body}")
                continue
        merged.append((path, body))
    chunks, dropped = [], Counter()
    for path, body in merged:
        body = _drop_dangling_tail(body)
        if is_link_list(body):
            dropped["link_list"] += 1
        elif len(body) < chunk_min:
            dropped["too_short"] += 1
        else:
            chunks.append((path, body))
    return chunks, dropped


def _literal_qa(rec: Record, text: str) -> list[Record]:
    """Records for literal ``Q: ... A: ...`` pairs."""
    out: list[Record] = []
    for m in QA_LITERAL_RE.finditer(text):
        q, a = m.group(1).strip(), m.group(2).strip()
        if len(q) >= 12 and len(a) >= 40:
            out.append(_child(rec, "qa",
                              {"question": q[:500], "answer": a[:20000]},
                              len(out) + 1, topic=q[:80],
                              subtopic=derive_topic_label(rec)))
    return out


_ANNOUNCES_RE = re.compile(
    r"\b(this (document|section|chapter|guide|page|tutorial|tour|howto)|"
    r"we (will|are going to) (cover|look|see|learn|explore))\b", re.IGNORECASE)


def _is_intro_blurb(child: Record) -> bool:
    """"# Title" and one short paragraph announcing what follows."""
    return (child.record_type == "docs_chunk" and len(child.text) < 250
            and child.text.startswith("# ") and "```" not in child.text
            and child.text.count("\n\n") <= 1
            and bool(_ANNOUNCES_RE.search(child.text)))


# "See <other section>." alone is no answer
_CROSS_REFERENCE_RE = re.compile(
    r"\W*(please )?(see|refer to|read|check( out)?)\b", re.IGNORECASE)


def _is_cross_reference(answer: str) -> bool:
    return len(answer) < 200 and bool(_CROSS_REFERENCE_RE.match(answer))


def _is_citation(block: Block) -> bool:
    """A request to cite the project, or its BibTeX entry."""
    if block.kind == "code":
        return block.lang == "bibtex" or bool(_BIBTEX_RE.match(block.code))
    return (len(block.text) < 400 and bool(_CITE_RE.search(block.text))
            and bool(_CITED_WORK_RE.search(block.text)))


_BIBTEX_RE = re.compile(r"\s*@\w+\s*\{[^,{}\n]*,\s*\w+\s*=")
_CITE_RE = re.compile(r"\b(cite|citing|citations?|bibtex)\b", re.IGNORECASE)
_CITED_WORK_RE = re.compile(r"\b(paper|publication|article|research|work)\b",
                            re.IGNORECASE)


def _has_program_code(section: Section) -> bool:
    """A substantial code block that is not just shell commands."""
    from ..quality.content_analysis import detect_code_language
    for block in section.blocks:
        if not _qualifies(block):
            continue
        lang = block.lang.lower() or detect_code_language(block.code)[0]
        if lang not in _SHELL_TAGS:
            return True
    return False


def _is_housekeeping(section: Section, preamble: bool) -> bool:
    """Setup notes, or a project's description of itself (README sources)."""
    if _has_program_code(section):
        return False
    if any(_SETUP_HEADING_RE.search(title) or _PROJECT_HEADING_RE.match(title)
           for title in section.path):
        return True
    return preamble and bool(_SELF_DESCRIPTION_RE.search(
        section.text(include_heading=False)))


def structure_records(rec: Record, min_prose: int = MIN_PROSE_CHARS,
                      chunk_max: int = CHUNK_MAX_CHARS,
                      chunk_min: int = CHUNK_MIN_CHARS,
                      teaching: bool = False,
                      example_language: str | None = None) -> list[Record]:
    """Expand a cleaned document record into typed structured records.

    Question headings become QA records, code sections become code records
    and everything else becomes section-sized ``docs_chunk`` records.
    Returns ``[rec]`` when the document is a single small section, and ``[]``
    when every section was housekeeping or link lists (counted in
    ``rec.checks["dropped_sections"]``).  Never raises; provenance, license
    and quality metadata are inherited.  With ``teaching``, README-style
    sources also lose setup notes, self-descriptions and context-free
    questions; with an ``example_language`` (``""``: any) they keep only
    records that show code in it.
    """
    from ..quality.content_analysis import classify_difficulty, trim_incomplete
    text = rec.text or ""
    if rec.record_type not in ("document", "docs_chunk") or not text:
        return [rec]
    # markdown-ish or code-ish content only; JSON dumps are already handled
    if rec.content_type in ("json", "csv"):
        return [rec]

    sections = split_sections(text)
    if not any(_qualifies(b) for s in sections for b in s.blocks):
        pairs = _literal_qa(rec, text)
        if pairs:
            return pairs

    base_topic = derive_topic_label(rec)
    document = _document_title(rec, sections)
    readme = teaching and rec.source_provider not in _CONTEXT_SOURCES
    need_code = readme and example_language is not None
    if readme:
        for section in sections:
            section.blocks = [b for b in section.blocks if not _is_citation(b)]
    # the introduction of a multi-section document: everything before H2
    preamble_end = next((i for i, s in enumerate(sections) if s.level >= 2),
                        0)
    children: list[Record] = []
    pending: list[Section] = []
    dropped: Counter = Counter()

    def flush_prose() -> None:
        chunks, lost = _doc_chunks(pending, chunk_max, chunk_min)
        dropped.update(lost)
        pending.clear()
        for path, body in chunks:
            body, actions = trim_incomplete(body)
            topic, subtopic = _labels(path, base_topic, document, rec)
            child = _child(rec, "docs_chunk",
                           {"section": path[-1] if path else "", "body": body},
                           len(children) + 1, topic=topic, subtopic=subtopic,
                           section_path=" > ".join(path[-4:]),
                           title=subtopic if document else "")
            level, conf, reasons = classify_difficulty(body, "", "docs_chunk")
            if level:
                child.difficulty = level
                child.checks["difficulty_evidence"] = {
                    "level": level, "confidence": conf, "reasons": reasons}
            if any(a.startswith("trimmed") for a in actions):
                child.checks["chunk_evidence"] = {"chunk_actions": actions}
            children.append(child)

    i = 0
    while i < len(sections):
        section = sections[i]
        i += 1
        if is_boilerplate_path(section.path):
            flush_prose()
            dropped["boilerplate_section"] += bool(section.blocks)
            continue
        if readme and _is_housekeeping(section, i <= preamble_end):
            flush_prose()
            dropped["project_housekeeping"] += bool(section.blocks)
            continue
        if (section.heading.endswith("?") and len(section.heading) >= 12
                and not (readme and _ANAPHORIC_RE.search(section.heading))):
            # the answer is the section including its subsections
            parts = [section.text(include_heading=False)]
            end = i
            while end < len(sections) and sections[end].level > section.level:
                parts.append(sections[end].text())
                end += 1
            answer = "\n\n".join(p for p in parts if p).strip()
            if (len(answer) >= 40 and not is_link_list(answer)
                    and not _is_cross_reference(answer)):
                flush_prose()
                i = end
                question = section.heading[:120]
                children.append(_child(
                    rec, "qa", {"question": section.heading[:500],
                                "answer": answer[:20000]},
                    len(children) + 1, topic=document or question,
                    subtopic=(question if document else _labels(
                        section.path[:-1], base_topic, "", rec)[0]),
                    section_path=" > ".join(section.path[-4:]),
                    title=question))
                continue
        if any(_qualifies(b) for b in section.blocks):
            examples = _code_examples(section)
            if examples is not None:
                flush_prose()
                for example in examples:
                    children.append(_code_child(rec, section, example,
                                                len(children) + 1,
                                                base_topic, document))
                continue
        if section.blocks:
            pending.append(section)

    # a document that is one small prose section stays itself
    whole = (not children and len(sections) == 1 and pending
             and len(text) <= chunk_max and not is_link_list(text))
    if not whole:
        flush_prose()
        if need_code:
            kept = [c for c in children if _shows_usage(c, example_language)]
            dropped["readme_without_code"] += len(children) - len(kept)
            children = kept
        if len(children) > 1:
            kept = [c for c in children if not _is_intro_blurb(c)]
            dropped["intro_blurb"] += len(children) - len(kept)
            children = kept
        if dropped := +dropped:
            rec.checks["dropped_sections"] = dict(dropped)
        if children or dropped:
            return children
    if need_code and (not shows_code(text, example_language)
                      or _is_python2(text, example_language)):
        rec.checks["dropped_sections"] = {"readme_without_code": 1}
        return []
    if rec.record_type == "document" and len(text) >= min_prose:
        rec.text = _drop_dangling_tail(rec.text)
        rec.record_type = "docs_chunk"
        if not rec.topic or any(s.heading for s in sections):
            rec.topic = derive_topic_label(rec)
            rec.subtopic = rec.subtopic or rec.topic
        rec.fields.setdefault("section", "")
    return [rec]


def _norm_lang(lang: str) -> str:
    lang = (lang or "").strip().lower()
    aliases = {
        "py": "python", "py3": "python", "js": "javascript",
        "node": "javascript", "ts": "typescript", "c++": "cpp", "cxx": "cpp",
        "cs": "csharp", "c#": "csharp", "sh": "shell", "bash": "shell",
        "yml": "yaml", "rb": "ruby", "golang": "go",
    }
    return aliases.get(lang, lang)


def _is_generic(heading: str) -> bool:
    """Generic heading (lazy import to avoid a circular dependency)."""
    from ..quality.content_analysis import is_generic_heading
    return is_generic_heading(heading)


def _child(parent: Record, record_type: str, fields: dict[str, Any],
           part: int, topic: str = "", subtopic: str = "",
           section_path: str = "", title: str = "") -> Record:
    """Build a typed child record inheriting the parent's provenance.

    Language (prose and code) is detected per child — never inherited as a
    guess from the parent repository — with confidence + evidence recorded
    in ``checks``.  The heading path and any original (possibly generic)
    heading are preserved as metadata.
    """
    from ..quality.content_analysis import detect_code_language, detect_prose_language
    text = _child_text(record_type, fields)
    child = replace(parent)
    child.id = ""                                  # recomputed from content
    child.record_type = record_type
    child.fields = fields
    child.text = text
    child.title = (title or topic or parent.title)[:120]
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
    lang_ev: dict[str, Any] = dict(child.checks.get("language_evidence")
                                   or {})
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
        else:
            child.language = ""
            lang_ev["reason"] = "low_confidence_no_guess"
        lang_ev.update(prose_language=plang or "none", confidence=pconf)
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
