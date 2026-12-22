"""Clean READMEs and package descriptions without damaging their code.

Registry and repository documents are markdown with embedded HTML, or
reStructuredText (PyPI's default).  Running them through the HTML extractor
destroys markdown structure and code indentation, so they are converted here:

* ``clean_markdown``  — drop badges, images, comments and HTML wrappers
* ``rst_to_markdown`` — headings, code blocks and inline markup of RST

Fenced code blocks are never modified.
"""

from __future__ import annotations

import html
import re

_FENCE_LINE_RE = re.compile(r"^\s{0,3}(```+|~~~+)")

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_IMAGE_RE = re.compile(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])")
_EMPTY_LINK_RE = re.compile(r"\[\s*\](?:\([^)]*\)|\[[^\]]*\])")
_REF_DEF_IMAGE_RE = re.compile(
    r"^\s*\[[^\]]+\]:\s*\S*(?:shields\.io|badge|\.svg|\.png|\.jpg|\.gif)\S*\s*$",
    re.I | re.M)
_HTML_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", re.I | re.S)
_HTML_LINK_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*[\"']([^\"']*)[\"'][^>]*>(.*?)</a\s*>",
    re.I | re.S)
_HTML_CODE_RE = re.compile(r"<(code|kbd|tt)\b[^>]*>([^<\n]*)</\1\s*>", re.I)
_HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.I)
# only real HTML element names: "List<int>" or "<module>" in prose survive
_HTML_TAG_RE = re.compile(
    r"</?(?:a|abbr|acronym|b|big|blockquote|body|br|caption|center|cite|col|"
    r"colgroup|dd|del|details|dfn|div|dl|dt|em|figcaption|figure|font|h[1-6]|"
    r"head|hr|html|i|img|ins|li|main|mark|nav|ol|p|picture|pre|q|s|samp|"
    r"section|small|source|span|strike|strong|sub|summary|sup|table|tbody|td|"
    r"tfoot|th|thead|tr|u|ul|var|video|wbr)\b[^<>]*>", re.I)
_BLANK_RUN_RE = re.compile(r"\n{3,}")


def _split_fences(text: str) -> list[tuple[bool, str]]:
    """[(is_code, block), ...] preserving every character."""
    parts: list[tuple[bool, str]] = []
    buf: list[str] = []
    fence = ""
    for line in text.splitlines(keepends=True):
        m = _FENCE_LINE_RE.match(line)
        if not fence and m:
            if buf:
                parts.append((False, "".join(buf)))
            buf, fence = [line], m.group(1)[:3]
            continue
        buf.append(line)
        if fence and m and m.group(1).startswith(fence):
            parts.append((True, "".join(buf)))
            buf, fence = [], ""
    if buf:
        parts.append((bool(fence), "".join(buf)))
    return parts


def _clean_prose(prose: str) -> str:
    prose = _COMMENT_RE.sub("", prose)
    prose = _BADGE_RE.sub("", prose)
    prose = _IMAGE_RE.sub("", prose)
    prose = _EMPTY_LINK_RE.sub("", prose)
    prose = _REF_DEF_IMAGE_RE.sub("", prose)
    if "<" in prose:
        prose = _HTML_HEADING_RE.sub(
            lambda m: f"\n{'#' * int(m.group(1))} "
                      f"{' '.join(_HTML_TAG_RE.sub('', m.group(2)).split())}\n",
            prose)

        def _link(m: re.Match[str]) -> str:
            label = " ".join(_HTML_TAG_RE.sub("", m.group(2)).split())
            href = m.group(1).strip()
            if not label:
                return ""
            return (f"[{label}]({href})"
                    if href.startswith(("http://", "https://")) else label)

        prose = _HTML_LINK_RE.sub(_link, prose)
        prose = _HTML_CODE_RE.sub(r"`\2`", prose)
        prose = _HTML_BREAK_RE.sub("\n", prose)
        prose = _HTML_TAG_RE.sub("", prose)
    if "&" in prose:
        prose = html.unescape(prose).replace("\xa0", " ")
    # drop lines left holding only separators (badge rows)
    return "".join(
        line for line in prose.splitlines(keepends=True)
        if not line.strip() or line.strip().strip("|·•-*_ ")
        or set(line.strip()) <= set("-*_|: "))


def clean_markdown(text: str) -> str:
    """Remove markup noise from markdown; code blocks are left untouched."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out = "".join(block if is_code else _clean_prose(block)
                  for is_code, block in _split_fences(text))
    pieces = _split_fences(out)
    return "".join(block if is_code else _BLANK_RUN_RE.sub("\n\n", block)
                   for is_code, block in pieces).strip()


# ------------------------------------------------------------------ rst
_RST_UNDERLINE_RE = re.compile(r"^([=\-~^\"'`:.#*+_])\1{2,}\s*$")
_RST_CODE_RE = re.compile(
    r"^(\s*)\.\.\s+(?:code-block|code|sourcecode|doctest)::\s*([\w+#-]*)\s*$")
_RST_DIRECTIVE_RE = re.compile(r"^(\s*)\.\.\s+[\w:|-]+.*$")
_RST_ROLE_RE = re.compile(r":[\w:+-]+:`~?([^`<]+?)(?:\s*<[^>`]*>)?`")
_RST_LINK_RE = re.compile(r"`([^`<]+?)\s*<([^>`]+)>`__?")
_RST_LITERAL_RE = re.compile(r"``(.+?)``", re.S)
_RST_REF_RE = re.compile(r"`([^`\n]+)`__?")


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _take_block(lines: list[str], start: int,
                base: int) -> tuple[list[str], int]:
    """The indented block after ``start`` (deeper than ``base``)."""
    i, block = start, []
    while i < len(lines) and not lines[i].strip():
        i += 1
    while i < len(lines) and (not lines[i].strip()
                              or _indent_of(lines[i]) > base):
        block.append(lines[i])
        i += 1
    while block and not block[-1].strip():
        block.pop()
    if block:
        cut = min(_indent_of(b) for b in block if b.strip())
        block = [b[cut:] for b in block]
    return block, i


def _fence(block: list[str], lang: str) -> list[str]:
    if not lang and block and block[0].lstrip().startswith(">>>"):
        lang = "python"
    return ["", f"```{lang}", *block, "```", ""]


def _rst_inline(line: str) -> str:
    line = _RST_ROLE_RE.sub(r"`\1`", line)
    line = _RST_LINK_RE.sub(r"[\1](\2)", line)
    line = _RST_LITERAL_RE.sub(r"`\1`", line)
    return _RST_REF_RE.sub(lambda m: m.group(1)
                           if m.group(0).endswith("_") else m.group(0), line)


def rst_to_markdown(text: str) -> str:
    """Convert the common reStructuredText constructs to markdown."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(8)
    lines = lines.split("\n")
    out: list[str] = []
    levels: list[str] = []          # underline characters in order of use
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # section title (optionally overlined)
        if (_RST_UNDERLINE_RE.match(line) and i + 2 < len(lines)
                and lines[i + 1].strip()
                and _RST_UNDERLINE_RE.match(lines[i + 2])):
            i += 1
            continue
        if (line.strip() and _indent_of(line) == 0
                and _RST_UNDERLINE_RE.match(nxt)
                and len(nxt.rstrip()) >= min(len(line.strip()), 3)):
            char = nxt[0]
            if char not in levels:
                levels.append(char)
            level = min(levels.index(char) + 1, 6)
            out += ["", f"{'#' * level} {_rst_inline(line.strip())}", ""]
            i += 2
            continue
        m = _RST_CODE_RE.match(line)
        if m:
            base = len(m.group(1))
            i += 1
            while i < len(lines) and lines[i].strip().startswith(":"):
                i += 1              # directive options
            block, i = _take_block(lines, i, base)
            if block:
                out += _fence(block, m.group(2).lower())
            continue
        if _RST_DIRECTIVE_RE.match(line):
            directive = line.strip()
            base = _indent_of(line)
            if re.match(r"\.\.\s+(note|warning|tip|important|seealso|"
                        r"versionadded|versionchanged|deprecated)::", directive):
                out.append(_rst_inline(directive.split("::", 1)[1].strip()))
                i += 1
                continue
            # images, targets, substitutions, toctree...: drop with body
            _, i = _take_block(lines, i + 1, base)
            continue
        if line.rstrip().endswith("::"):
            base = _indent_of(line)
            block, end = _take_block(lines, i + 1, base)
            if block:
                head = line.rstrip()[:-2].rstrip()
                if head:
                    out.append(_rst_inline(head) + ":")
                out += _fence(block, "")
                i = end
                continue
        if line.lstrip().startswith(">>>") and (not out or not out[-1].strip()):
            block = []
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            cut = min(_indent_of(b) for b in block)
            out += _fence([b[cut:] for b in block], "python")
            continue
        out.append(_rst_inline(line))
        i += 1
    return _BLANK_RUN_RE.sub("\n\n", "\n".join(out)).strip()


def looks_like_rst(text: str) -> bool:
    """Cheap check used when a registry declares no content type."""
    sample = text[:4000]
    if "```" in sample or re.search(r"^#{1,6}\s", sample, re.M):
        return False
    return bool(re.search(r"^\.\.\s+[\w-]+::|^[=\-~]{3,}\s*$|::\s*$|``\w",
                          sample, re.M))
