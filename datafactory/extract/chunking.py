"""Heading-aware splitting of cleaned markdown documents.

A document is parsed into sections (heading path + blocks).  Fenced code
blocks are atomic, so no split ever cuts code.  Oversized sections are split
between blocks (long lists and paragraphs at line or sentence boundaries), and
sections that teach nothing (license, changelog, sponsor and link-list
sections) can be recognised and dropped with a reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CHUNK_MAX_CHARS = 4000
CHUNK_MIN_CHARS = 120

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-{2,})\s*$")
_LINK_RE = re.compile(
    r"\]\([^)\s]+[^)]*\)|\]\[[^\]]*\]|<a\s[^>]*href=|"
    r"(?<![(<\"'\[])\bhttps?://|(?<![\w/.])www\.")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?\u3002\u0964])\s+")

# headings whose sections are project housekeeping, not teaching material
_BOILERPLATE_HEADINGS = frozenset({
    "acknowledgement", "acknowledgements", "acknowledgment",
    "acknowledgments", "author", "authors", "backers", "badges",
    "change log", "changelog", "changes", "code of conduct", "community",
    "contact", "contents", "contribute", "contributing", "contribution",
    "contributions", "contributors", "copyright", "credits", "donate",
    "donations", "how to contribute", "licence", "license", "licensing",
    "related projects", "release notes", "releases", "security policy",
    "similar projects", "sponsor", "sponsoring", "sponsors",
    "star history", "stargazers", "support the project",
    "table of contents", "toc", "version history",
    # citation requests and book advertisements
    "bibtex", "citation", "citations", "cite", "cite us", "citing",
    "how to cite", "related products", "related books", "our other books",
    "what is this book about", "who is this book for",
    "who this book is for", "what you will learn", "get to know the author",
    "get to know the authors", "download a free pdf",
    "software and hardware list", "to get the most out of this book",
    # donation, follower and author plugs
    "about the author", "about the authors", "buy me a coffee", "follow me",
    "follow us", "show your support", "sponsor this project",
    "star this repo", "star this repository", "support my work",
    "support this project", "support this repo", "support us",
    # credits and purchase links
    "buy the book", "developed by", "get the book", "maintained by",
    "maintainers", "order the book",
    # history, references and adverts for other titles
    "footnotes", "history", "more books", "other books",
    "other books by the author", "other books by the authors", "references",
    "revision history", "revision history and acknowledgements",
    "you may also like",
})
# changelog entries: "1.2.0 (2016-12-30)", "[2.0] - 2021-01-02", "v3.1.4"
_VERSION_HEADING_RE = re.compile(
    r"^\[?(?:version\s+)?v?\d+\.\d+[\w.]*\]?\s*(?:[-–—:(]\s*)?"
    r"\d{4}-\d{2}-\d{2}\)?$|^v\d+\.\d+(?:\.\d+)*$", re.IGNORECASE)
# "2.2.1 Definition", "3. Loops": section numbers are not part of the title
_LEADING_EMOJI_RE = re.compile("^[\\U0001F300-\\U0001FAFF\u2600-\u27BF\uFE0F ]+")
_SECTION_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d+)+\.?|\d+\.)\s+")
_HEADING_CODE_RE = re.compile(r"(`+[^`]*`+)")
# *bold* or _italic_ words; not the underscores inside identifiers
_EMPHASIS_RE = re.compile(
    r"(?<![\w*])(\*{1,3}|_{1,2}(?![_\w]*__\b))(?=\S)(.+?)(?<=\S)\1(?![\w*])")
# a paragraph of inline code only: an API signature, described by what follows
_SIGNATURE_RE = re.compile(r"(?:^[ \t]*`[^`\n]+`[ \t]*(?:\n|$))+\Z")
_TABLE_HEAD_RE = re.compile(r"^\|.*\|\n\|(?: ?:?---:? ?\|)+\n")


@dataclass
class Block:
    """One paragraph/list/table, or one fenced code block."""

    kind: str                 # "prose" | "code"
    text: str                 # source lines (code blocks keep their fences)
    lang: str = ""
    code: str = ""            # code without fences


@dataclass
class Section:
    level: int                # 0 for text before the first heading
    path: tuple[str, ...]     # heading titles, outermost first
    blocks: list[Block] = field(default_factory=list)

    @property
    def heading(self) -> str:
        return self.path[-1] if self.path else ""

    def text(self, include_heading: bool = True) -> str:
        parts = [b.text for b in self.blocks]
        if include_heading and self.heading:
            parts.insert(0, f"{'#' * self.level} {self.heading}")
        return "\n\n".join(parts)


def _plain_heading(title: str) -> str:
    """A heading without markup; identifiers such as ``__init__`` stay."""
    title = re.sub(r"<[^>]+>", "", title)
    title = re.sub(r"!?\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", title)
    title = "".join(
        part.strip("`") if part.startswith("`")
        else _EMPHASIS_RE.sub(r"\2", part)
        for part in _HEADING_CODE_RE.split(title))
    title = _LEADING_EMOJI_RE.sub("", title.strip())
    return _SECTION_NUMBER_RE.sub("", title).rstrip(":").rstrip()


def split_sections(text: str) -> list[Section]:
    """Parse markdown into sections of blocks, keeping the heading path."""
    sections = [Section(0, ())]
    stack: list[tuple[int, str]] = []
    paragraph: list[str] = []
    lines = text.split("\n")

    def end_paragraph() -> None:
        if paragraph:
            block = "\n".join(paragraph).strip("\n")
            if block.strip():
                sections[-1].blocks.append(Block("prose", block))
            paragraph.clear()

    def open_section(level: int, title: str) -> None:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, _plain_heading(title)))
        sections.append(Section(level, tuple(t for _, t in stack)))

    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE_RE.match(line)
        if fence:
            end_paragraph()
            marker = fence.group(1)
            j = i + 1
            while j < len(lines):
                closing = lines[j].strip()
                if closing.startswith(marker) and not closing.strip(marker[0]):
                    break
                j += 1
            sections[-1].blocks.append(Block(
                "code", "\n".join(lines[i:j + 1]), fence.group(2),
                "\n".join(lines[i + 1:j])))
            i = j + 1
            continue
        heading = _HEADING_RE.match(line)
        if heading and _plain_heading(heading.group(2)):
            end_paragraph()
            open_section(len(heading.group(1)), heading.group(2))
        elif (len(paragraph) == 1 and _SETEXT_RE.match(line)
                and not paragraph[0].lstrip().startswith(("-", "*", "|", ">"))):
            title = paragraph.pop()
            open_section(1 if "=" in line else 2, title)
        elif not line.strip():
            end_paragraph()
        else:
            paragraph.append(line)
        i += 1
    end_paragraph()
    return [s for s in sections if s.blocks or s.heading]


def is_boilerplate_path(path: tuple[str, ...]) -> bool:
    """True when the section or one of its parents is project housekeeping."""
    return any(" ".join(re.findall(r"\w+", title.lower()))
               in _BOILERPLATE_HEADINGS
               or _VERSION_HEADING_RE.match(title) for title in path)


def is_link_list(text: str) -> bool:
    """Mostly links (tables of contents, "awesome" lists, resource dumps)."""
    prose = re.sub(r"^ {0,3}(```|~~~).*?^ {0,3}\1", "", text,
                   flags=re.MULTILINE | re.DOTALL)
    lines = sum(1 for line in prose.split("\n") if line.strip())
    links = len(_LINK_RE.findall(prose))
    return links >= 5 and links >= 0.35 * lines


def _split_prose(block: Block, max_chars: int) -> list[Block]:
    """Split one oversized paragraph/list at line, then sentence, ends (a
    table's header row is repeated in every part)."""
    head = _TABLE_HEAD_RE.match(block.text)
    if head and len(head.group()) < max_chars // 2:
        rows = Block("prose", block.text[head.end():])
        return [Block("prose", head.group() + part.text) for part in
                _split_prose(rows, max_chars - len(head.group()))]
    if "\n" in block.text:
        units, joiner = block.text.split("\n"), "\n"
    else:
        units, joiner = _SENTENCE_END_RE.split(block.text), " "
    pieces: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = f"{current}{joiner}{unit}" if current else unit
    pieces.append(current)
    return [Block("prose", p) for p in pieces if p.strip()]


def _is_signature(block: Block) -> bool:
    return block.kind == "prose" and bool(_SIGNATURE_RE.match(block.text))


def _leads_on(block: Block, following: Block) -> bool:
    """Whether ``block`` belongs with what follows it: an API signature, or a
    paragraph ending in ":" (a list, table, code or signature follows)."""
    if _is_signature(block):
        return True
    return (bool(following) and block.kind == "prose"
            and block.text.rstrip().endswith(":"))


def split_blocks(blocks: list[Block], max_chars: int) -> list[list[Block]]:
    """Group blocks into runs of at most ``max_chars`` (code is never cut).

    A paragraph introducing code and API signatures move to the group of what
    they introduce, and a mostly full group ends before a signature."""
    units: list[Block] = []
    for block in blocks:
        if block.kind == "prose" and len(block.text) > max_chars:
            units.extend(_split_prose(block, max_chars))
        elif (units and block.kind == units[-1].kind == "prose"
                and block.text.startswith(("  ", "\t"))     # part of the item
                and len(units[-1].text) + len(block.text) + 2 <= max_chars):
            units[-1] = Block("prose", f"{units[-1].text}\n\n{block.text}")
        else:
            units.append(block)
    groups: list[list[Block]] = []
    size = 0
    for block in units:
        if (not groups or size + len(block.text) + 2 > max_chars
                or (size > max_chars * 2 // 3 and _is_signature(block)
                    and not _is_signature(groups[-1][-1]))):
            carried: list[Block] = []
            while (groups and len(groups[-1]) > 1 and len(carried) < 3
                    and _leads_on(groups[-1][-1],
                                  carried[0] if carried else block)):
                carried.insert(0, groups[-1].pop())
            groups.append(carried)
            size = sum(len(b.text) + 2 for b in carried)
        groups[-1].append(block)
        size += len(block.text) + 2
    return groups
