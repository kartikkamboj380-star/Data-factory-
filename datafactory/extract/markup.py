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

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_IMAGE_RE = re.compile(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])")
_EMPTY_LINK_RE = re.compile(r"\[\s*\](?:\([^)]*\)|\[[^\]]*\])")
_REF_DEF_IMAGE_RE = re.compile(
    r"^\s*\[[^\]]+\]:\s*\S*(?:shields\.io|badge|\.svg|\.png|\.jpg|\.gif)\S*\s*$",
    re.IGNORECASE | re.MULTILINE)
_HTML_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", re.IGNORECASE | re.DOTALL)
_HTML_LINK_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*[\"']([^\"']*)[\"'][^>]*>(.*?)</a\s*>",
    re.IGNORECASE | re.DOTALL)
_HTML_CODE_RE = re.compile(r"<(code|kbd|tt)\b[^>]*>([^<\n]*)</\1\s*>", re.IGNORECASE)
_HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_PRE_RE = re.compile(
    r"<pre\b([^>]*)>\s*(?:<code\b([^>]*)>)?(.*?)(?:</code\s*>\s*)?</pre\s*>",
    re.IGNORECASE | re.DOTALL)
_HTML_LANG_RE = re.compile(r"\blang(?:uage)?-([\w+#-]+)", re.IGNORECASE)
_HEADING_ID_RE = re.compile(r"^(#{1,6}\s.*?)\s*\{#[^}\n]*\}[ \t]*$", re.MULTILINE)
# kramdown attribute lines, with the "* TOC" placeholder they decorate
_KRAMDOWN_RE = re.compile(
    r"(?m)^(?:[ \t]*[*-][ \t]+TOC[ \t]*\n)?[ \t]*\{:[^}\n]*\}[ \t]*\n?")
# only real HTML element names: "List<int>" or "<module>" in prose survive
_HTML_TAG_RE = re.compile(
    r"</?(?:a|abbr|acronym|b|big|blockquote|body|br|caption|center|cite|col|"
    r"colgroup|dd|del|details|dfn|div|dl|dt|em|figcaption|figure|font|h[1-6]|"
    r"head|hr|html|i|img|ins|li|main|mark|nav|ol|p|picture|pre|q|s|samp|"
    r"section|small|source|span|strike|strong|sub|summary|sup|table|tbody|td|"
    r"tfoot|th|thead|tr|u|ul|var|video|wbr)\b[^<>]*>", re.IGNORECASE)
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


def _pre_to_fence(m: re.Match[str]) -> str:
    lang = _HTML_LANG_RE.search(f"{m.group(1)} {m.group(2) or ''}")
    body = html.unescape(_HTML_TAG_RE.sub("", m.group(3))).strip("\n")
    if not body.strip():
        return "\n"
    return f"\n```{lang.group(1).lower() if lang else ''}\n{body}\n```\n"


# navigation lines such as "**[⬆ back to top](#contents)**"
_BACK_TO_TOP_RE = re.compile(
    r"^[ \t>*_]*(?:\[[^\]\n]*\bback to (?:the )?top\b[^\]\n]*\]\([^)\n]*\)"
    r"|(?:⬆️?|↑)?[ \t]*back to (?:the )?top)[ \t*_]*$\n?", re.IGNORECASE | re.MULTILINE)


def _clean_prose(prose: str) -> str:
    prose = _COMMENT_RE.sub("", prose)
    if "top" in prose or "Top" in prose or "TOP" in prose:
        prose = _BACK_TO_TOP_RE.sub("", prose)
    prose = _HEADING_ID_RE.sub(r"\1", prose)
    if "{:" in prose:
        prose = _KRAMDOWN_RE.sub("", prose)
    prose = _BADGE_RE.sub("", prose)
    prose = _IMAGE_RE.sub("", prose)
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
    # after HTML removal: "[<img ...>](url)" leaves an empty link
    prose = _EMPTY_LINK_RE.sub("", prose)
    # drop lines left holding only separators (badge rows)
    return "".join(
        line for line in prose.splitlines(keepends=True)
        if not line.strip() or line.strip().strip("|·•-*_ ")
        or set(line.strip()) <= set("-*_|: "))


def clean_markdown(text: str) -> str:
    """Remove markup noise from markdown; code blocks are left untouched."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "<pre" in text.lower():
        text = "".join(block if is_code
                       else _HTML_PRE_RE.sub(_pre_to_fence, block)
                       for is_code, block in _split_fences(text))
    out = "".join(block if is_code else _clean_prose(block)
                  for is_code, block in _split_fences(text))
    pieces = _split_fences(out)
    return "".join(block if is_code else _BLANK_RUN_RE.sub("\n\n", block)
                   for is_code, block in pieces).strip()


# ------------------------------------------------------------------ rst
_RST_UNDERLINE_RE = re.compile(r"^([=\-~^\"'`:.#*+_])\1{2,}\s*$")
_RST_CODE_DIRECTIVE_RE = re.compile(
    r"^\s*\.\.\s+(code-block|code|sourcecode|doctest|testcode|testoutput|"
    r"parsed-literal|productionlist)::\s*([\w+#-]*)\s*$")
_RST_DIRECTIVE_RE = re.compile(r"^\s*\.\.\s+([\w:-]+)::\s*(.*?)\s*$")
_RST_EXPLICIT_RE = re.compile(r"^\s*\.\.(\s|$)")        # comment, target, ...
_RST_LABEL_RE = re.compile(r"^\.\.\s+_([^:`]+):\s*$")
_RST_ROLE_RE = re.compile(r":([\w:+-]+):`([^`]+)`")
_RST_LINK_RE = re.compile(r"`([^`<]+?)\s*<([^>`]+)>`__?")
_RST_LITERAL_RE = re.compile(r"``(.+?)``", re.DOTALL)
# a trailing "_" never starts an identifier: "`x`s __get__" is not a reference
_RST_REF_RE = re.compile(r"`([^`\n]+)`__?(?![\w`])")
# a bare "name_" reference (no backticks) to a hyperlink target
_RST_BARE_REF_RE = re.compile(r"(?<![\w`])([\w][\w-]*)_(?![\w])")
_RST_TARGET_RE = re.compile(r"^\.\.\s+_([^:`]+):\s*(\S+)\s*$",
                            re.MULTILINE)
# numbered references read as "[1]"; auto-numbered and symbol ones are dropped
_RST_FOOTNOTE_REF_RE = re.compile(r"(\s*)\[(#[\w-]*|\d+|\*)\]_")
_RST_SIMPLE_BORDER_RE = re.compile(r"^=+(?:[ \t]+=+)+[ \t]*$")
_RST_SUBSTITUTION_USE_RE = re.compile(r"\|[^|\s][^|\n]*\|")
_RST_GRID_BORDER_RE = re.compile(r"^\+(?:[-=]+\+)+$")
_RST_PARAM_FIELD_RE = re.compile(
    r"^(\s*):(param|type|returns?|rtype|raises?|keyword|kwarg|var|ivar|cvar)"
    # not the :keyword:`x` role
    r"(?:\s+([^:]+))?:(?=\s|$)\s*(.*)$")
_RST_CODE_SPAN_RE = re.compile(r"(``.+?``|`[^`\n]*`)")
_RST_BULLET_RE = re.compile(r"^\s*(?:[*+-]|\d+\.|#\.)\s+")
_RST_FIELD_RE = re.compile(r"^:[\w -]+:(\s|$)")
_RST_DOCINFO_RE = re.compile(
    r"^:(?:authors?|release|date|version|contact|copyright|organization|"
    r"address|status|tocdepth|orphan|nosearch):(\s|$)", re.IGNORECASE)
_RST_SUBSTITUTION_DEF_RE = re.compile(     # the text may be indented below
    r"^\.\.\s+\|([^|\n]+)\|\s+(replace|image|unicode)::[ \t]*(.*(?:\n[ \t]+\S.*)*)$",
    re.MULTILINE)
_CODE_SPAN_RE = re.compile(r"(`[^`\n]*`)")
# a punctuation run on its own between blank lines is a transition, not text
_RST_TRANSITION_RE = re.compile(r"^([=\-~^*+#.:_])\1{3,}[ \t]*$")
_RST_AUTONUMBER_RE = re.compile(r"^(\s*)#\.(?=\s)")
_BIBTEX_RE = re.compile(r"\s*@\w+\s*\{[^,{}\n]*,\s*\w+\s*=")
_DOUBLED_THE_RE = re.compile(r"\bthe the\b")
_PYTHONIC_RE = re.compile(
    r"^\s*(>>>|def \w|class \w|(from \w[\w.]* )?import \w|for \w+ in |"
    r"print\(|if .+:\s*$|\w+(\.\w+)* = )", re.MULTILINE)

# roles whose target names code (rendered in backticks)
_CODE_ROLES = frozenset({
    "attr", "class", "code", "command", "const", "data", "deco", "envvar",
    "exc", "file", "func", "keyword", "meth", "mod", "obj", "option",
    "samp", "program", "makevar", "type"})
_DIRECTIVE_LABELS = {
    "note": "Note:", "warning": "Warning:", "tip": "Tip:",
    "important": "Important:", "caution": "Caution:", "seealso": "See also:",
    "versionadded": "Added in version", "versionchanged": "Changed in version",
    "deprecated": "Deprecated since version"}
# directives whose body is ordinary text worth keeping
_CONTAINER_DIRECTIVES = frozenset({
    "topic", "sidebar", "epigraph", "highlights", "pull-quote", "container",
    "compound", "glossary", "table", "list-table", "only", "tab", "tabs"})
# object descriptions: the argument is a signature, the body documents it
_OBJECT_DIRECTIVES = frozenset({
    "function", "class", "method", "data", "attribute", "exception",
    "staticmethod", "classmethod", "describe", "opcode", "decorator",
    "decoratormethod", "coroutinefunction", "coroutinemethod",
    "abstractmethod", "awaitablefunction", "awaitablemethod", "option",
    "cmdoption", "envvar", "confval", "type", "pdbcommand"})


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
    body = "\n".join(block)
    if not lang and _BIBTEX_RE.match(body):
        lang = "bibtex"
    elif not lang and _PYTHONIC_RE.search(body):
        lang = "python"
    return ["", f"```{lang}", *block, "```", ""]


def _quoted_name(target: str) -> str:
    """An unresolved ``:ref:``/``:doc:`` target as a readable title."""
    name = target.split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    name = re.sub(r"^(tut|howto|faq)[-_]+", "", name)
    words = " ".join(re.split(r"[-_\s]+", name)).strip()
    return f'"{words}"' if words else "the relevant section"


def _rst_role(m: re.Match, labels: dict[str, str]) -> str:
    role, target = m.group(1).rsplit(":", 1)[-1], m.group(2).strip()
    explicit = re.match(r"(.*?)\s*<[^<>]*>$", target, re.DOTALL)
    if explicit:                       # :role:`title <target>`
        target = explicit.group(1).lstrip("!")
        if " " in target:              # a title, not a code name
            return target
    elif target.startswith("~"):       # :func:`~os.path.join` -> join
        target = target[1:].rsplit(".", 1)[-1]
    else:
        target = target.lstrip("!")    # "!" only suppresses the link
        if role == "ref":
            return labels.get(target.lower()) or _quoted_name(target)
        if role == "doc":
            return _quoted_name(target)
    if role in ("pep", "rfc"):
        number = target.split("#", 1)[0]
        return f"{role.upper()} {number}" if number.isdigit() else target
    return f"`{target}`" if role in _CODE_ROLES else target


def _rst_inline(line: str, labels: dict[str, str],
                targets: dict[str, str] | None = None) -> str:
    targets = targets or {}

    def _ref(m: re.Match[str]) -> str:
        name = " ".join(m.group(1).lower().split())
        if name in targets:
            return f"[{m.group(1)}]({targets[name]})"
        if name in labels:
            return labels[name]
        return m.group(1) if m.group(0).endswith("_") else m.group(0)

    line = _RST_FOOTNOTE_REF_RE.sub(
        lambda m: f"{m.group(1)}[{m.group(2)}]" if m.group(2).isdigit() else "",
        line)
    line = _RST_ROLE_RE.sub(lambda m: _rst_role(m, labels), line)
    line = _RST_LINK_RE.sub(r"[\1](\2)", line)
    line = _RST_LITERAL_RE.sub(r"`\1`", line)
    def _bare_ref(m: re.Match[str]) -> str:
        name = " ".join(m.group(1).lower().split())
        return f"[{m.group(1)}]({targets[name]})" if name in targets \
            else m.group(0)

    line = _RST_REF_RE.sub(_ref, line)
    line = _RST_BARE_REF_RE.sub(_bare_ref, line)
    return _DOUBLED_THE_RE.sub("the", line)


def rst_labels(text: str) -> dict[str, str]:
    """``.. _label:`` targets that precede a section title."""
    lines = text.replace("\r\n", "\n").split("\n")
    labels: dict[str, str] = {}
    pending: list[str] = []
    for i, line in enumerate(lines):
        m = _RST_LABEL_RE.match(line)
        if m:
            pending.append(m.group(1).strip().lower())
        elif line.strip() and not _RST_UNDERLINE_RE.match(line):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if _RST_UNDERLINE_RE.match(nxt):
                title = _rst_inline(line.strip(), {}).replace("`", "")
                labels.update(dict.fromkeys(pending, f'"{title}"'))
            pending = []
    return labels


_DIRECTIVE_SIG_RE = re.compile(r"^\s*\.\.\s+[\w:+-]+::[ \t]*")


def _table_cell(cell: str) -> str:
    """Drop a directive marker written inside a table cell, then escape
    ``|`` for a markdown table (``_substitute`` removes one backslash
    outside code spans)."""
    cell = "".join(part if part.startswith("`")
                   else _DIRECTIVE_SIG_RE.sub("", part)
                   for part in _RST_CODE_SPAN_RE.split(cell))
    if "|" not in cell or _RST_SUBSTITUTION_USE_RE.search(cell):
        return cell
    return "".join(part.replace("|", "\\|" if part.startswith("`")
                                else "\\\\|")
                   for part in _RST_CODE_SPAN_RE.split(cell))


def _simple_table(lines: list[str], i: int) -> tuple[list[str], int] | None:
    """The RST simple table starting at ``lines[i]`` as a markdown table,
    with the index after it; None when it is not a complete table."""
    indent = _indent_of(lines[i])
    starts = [m.start() for m in re.finditer("=+", lines[i][indent:])]
    rows: list[list[str]] = []
    header = 0
    for j in range(i + 1, len(lines)):
        line = lines[j][indent:]
        if _RST_SIMPLE_BORDER_RE.match(line):
            if j + 1 < len(lines) and lines[j + 1].strip():
                header = len(rows)          # the border below the header
                continue
            break
        if not line.strip() or not line.strip(" -"):
            continue                        # blank or column-span rule
        cells = [_table_cell(line[a:b].strip())
                 for a, b in zip(starts, [*starts[1:], None])]
        if not cells[0] and rows:           # continuation of the row above
            rows[-1] = [f"{x} {y}".strip() for x, y in zip(rows[-1], cells)]
        else:
            rows.append(cells)
    else:
        return None
    if not rows:
        return None
    return _markdown_table(rows, header), j + 1


def _grid_table(lines: list[str], i: int) -> tuple[list[str], int] | None:
    """The RST grid table starting at ``lines[i]`` as a markdown table (column
    spans keep their text in the first column); None for row spans."""
    indent = _indent_of(lines[i])
    bounds = [k for k, ch in enumerate(lines[i][indent:].rstrip()) if ch == "+"]
    rows: list[list[str]] = []
    cells: list[str] = []
    header, j = 0, i + 1
    while j < len(lines):
        line = lines[j][indent:].rstrip()
        if _RST_GRID_BORDER_RE.match(line):
            if cells:
                rows.append(cells)
                cells = []
            if "=" in line:
                header = len(rows)
        elif not line.startswith("|"):
            break
        elif "+-" in line or "+=" in line:
            return None                     # a row span
        else:
            ends = [b for b in bounds[1:] if line[b:b + 1] == "|"]
            parts = [line[a + 1:b].strip() for a, b in
                     zip([bounds[0], *ends], ends or [len(line)])]
            parts += [""] * (len(bounds) - 1 - len(parts))
            cells = parts if not cells else [
                f"{x} {y}".strip() for x, y in zip(cells, parts)]
        j += 1
    if cells or not rows:
        return None
    return _markdown_table([[_table_cell(c) for c in row] for row in rows],
                           header), j


def _list_table(block: list[str], header_rows: int = 0) -> list[str]:
    """``.. list-table::`` rows (bullets of bullets) as a markdown table."""
    rows: list[list[str]] = []
    for line in block:
        row = re.match(r"[*-]\s+[*-](?:\s+|$)(.*)$", line)
        cell = re.match(r"\s+[*-](?:\s+|$)(.*)$", line)
        if row:
            rows.append([row.group(1)])
        elif cell and rows and _indent_of(line) <= 3:
            rows[-1].append(cell.group(1))
        elif line.strip() and rows:
            rows[-1][-1] = f"{rows[-1][-1]} {line.strip()}".strip()
    cells = [[_table_cell(re.sub(r"^\.\.\s+[\w-]+::\s*", "", c.strip()))
              for c in row] for row in rows]
    width = max(map(len, cells), default=0)
    return _markdown_table([r + [""] * (width - len(r)) for r in cells],
                           header_rows)


def _markdown_table(rows: list[list[str]], header: int) -> list[str]:
    if not rows:
        return []
    if not header:      # headerless: the data rows must stay data rows
        rows = [[""] * len(rows[0]), *rows]
        header = 1
    lines = [f"| {' | '.join(row)} |" for row in rows]
    lines.insert(header, "| " + " | ".join(["---"] * len(rows[0])) + " |")
    return ["", *lines, ""]


def _param_field(m: re.Match[str]) -> str:
    indent, kind, name, text = m.groups()
    name = (name or "").strip()
    if kind == "param" and " " in name:
        kind_name, _, name = name.rpartition(" ")
        label = f"`{name}` ({kind_name})"
    elif kind in ("param", "keyword", "kwarg", "var", "ivar", "cvar"):
        label = f"`{name}`"
    elif kind == "type":
        label = f"`{name}` type"
    elif kind.startswith("raise"):
        label = f"Raises `{name}`" if name else "Raises"
    else:
        label = "Return type" if kind == "rtype" else "Returns"
    return f"{indent}- {label}:" + (f" {text}" if text else "")


def _signatures(first: str, lines: list[str], i: int) -> tuple[list[str], int]:
    """An object directive's signatures (the argument plus any directly
    following lines, joining ``\\`` continuations), and the next index."""
    found = [first] if first else []
    while (i < len(lines) and lines[i].strip()
           and not lines[i].strip().startswith((":", ".. "))):
        extra = lines[i].strip()
        if found and found[-1].endswith("\\"):
            found[-1] = f"{found[-1][:-1].rstrip()} {extra}"
        else:
            found.append(extra)
        i += 1
    return found, i


def _rst_body(lines: list[str], levels: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # overlined title (the text may be indented): a level of its own
        if (_RST_UNDERLINE_RE.match(line) and i + 2 < len(lines)
                and lines[i + 1].strip()
                and _RST_UNDERLINE_RE.match(lines[i + 2])):
            style = line[0] + "over"
            if style not in levels:
                levels.append(style)
            level = min(levels.index(style) + 1, 6)
            title = lines[i + 1].strip().replace(" --- ", " — ")
            out += ["", f"{'#' * level} {title}", ""]
            i += 3
            continue
        if (_RST_DOCINFO_RE.match(line)
                or (_RST_TRANSITION_RE.match(line) and not nxt.strip()
                    and (not out or not out[-1].strip()))):
            i += 1
            continue
        if (line.strip() and _indent_of(line) == 0
                and _RST_UNDERLINE_RE.match(nxt)
                and len(nxt.rstrip()) >= min(len(line.strip()), 3)):
            char = nxt[0]
            if char not in levels:
                levels.append(char)
            level = min(levels.index(char) + 1, 6)
            out += ["", f"{'#' * level} {line.strip().replace(' --- ', ' — ')}",
                    ""]
            i += 2
            continue
        border = line.strip()
        if (_RST_SIMPLE_BORDER_RE.match(border)
                or _RST_GRID_BORDER_RE.match(border)):
            table = (_simple_table if border.startswith("=")
                     else _grid_table)(lines, i)
            if table:
                out += table[0]
                i = table[1]
                continue
        base = _indent_of(line)
        m = _RST_CODE_DIRECTIVE_RE.match(line)
        if m:
            kind, lang = m.group(1), m.group(2).lower()
            if kind in ("doctest", "testcode"):
                lang = "python"         # the argument is a group name
            elif kind in ("testoutput", "productionlist"):
                lang = "text"
            i += 1
            while i < len(lines) and lines[i].strip().startswith(":"):
                i += 1              # directive options
            block, i = _take_block(lines, i, base)
            if block:
                out += _fence(block, lang)
            continue
        if _RST_EXPLICIT_RE.match(line):
            d = _RST_DIRECTIVE_RE.match(line)
            name = d.group(1).lower() if d else ""
            arg = d.group(2) if d else ""
            signatures, start = (_signatures(arg, lines, i + 1)
                                 if name in _OBJECT_DIRECTIVES else ([], i + 1))
            block, i = _take_block(lines, start, base)
            header_rows = 0
            if name == "list-table":
                for option in block:
                    m = re.match(r":header-rows:\s*(\d+)", option)
                    if m:
                        header_rows = int(m.group(1))
                        break
            while block and block[0].startswith(":"):
                block.pop(0)        # directive options
            if name == "list-table":
                out += _list_table(block, header_rows)
                continue
            body = _rst_body(block, levels)
            if name in _DIRECTIVE_LABELS:
                label = _DIRECTIVE_LABELS[name]
                if name.startswith(("version", "deprecated")):
                    version, _, note = arg.partition(" ")
                    arg = f"{version}. {note}".strip() if version else ""
                first = arg or next((b.strip() for b in body if b.strip()), "")
                if first.lower().startswith(label.rstrip(":").lower()):
                    label = ""      # "Note: Note that ..."
                out += ["", f"{label} {arg}".strip(), *body, ""]
            elif name in _OBJECT_DIRECTIVES:
                prefix = (f"{name} " if name in ("class", "exception")
                          else "")     # as Sphinx renders them
                out += ["", *(f"`{prefix}{s}`" for s in signatures), "",
                        *body, ""]
            elif name == "rubric":
                if arg.lower() not in ("footnotes", "citations"):
                    out += ["", f"**{arg}**", ""]   # footnotes are dropped
            elif name in _CONTAINER_DIRECTIVES:
                out += ["", *body, ""]
            continue                # anything else is dropped with its body
        stripped = line.rstrip()
        if stripped.endswith("::"):
            # in a list item, the block is indented past the item's text
            bullet = _RST_BULLET_RE.match(line)
            block, end = _take_block(lines, i + 1,
                                     len(bullet.group()) if bullet else base)
            if block:
                head = stripped[:-2]
                if head.strip():
                    # "text ::" drops the marker, "text::" keeps one colon
                    head = (head.rstrip() if head.endswith(" ")
                            else head + ":")
                    out.append(head)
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
        field = _RST_PARAM_FIELD_RE.match(line)
        out.append(_param_field(field) if field
                   else _RST_AUTONUMBER_RE.sub(r"\g<1>1.", line))
        i += 1
    return out


def _substitute(prose: str, subs: dict[str, str]) -> str:
    """Apply ``|name|`` substitutions; drop RST backslash escapes."""
    for name, value in subs.items():
        if "|" in prose:
            prose = re.sub(rf"\|{re.escape(name)}\|_{{0,2}}",
                           lambda _m, v=value: v, prose)
    if "|" in prose:             # RST line blocks emptied by substitutions
        prose = re.sub(r"(?m)^[ \t]*\|[ \t]*(?:\n|$)", "", prose)
    if "\\" in prose:
        prose = "".join(
            part if part.startswith("`")
            else re.sub(r"\\(.)", r"\1", re.sub(r"\\\s", "", part))
            for part in _CODE_SPAN_RE.split(prose))
    return prose


def rst_to_markdown(text: str,
                    labels: dict[str, str] | None = None,
                    substitutions: dict[str, str] | None = None) -> str:
    """Convert the common reStructuredText constructs to markdown.

    ``labels`` (see :func:`rst_labels`) resolves cross-file references;
    ``substitutions`` (markdown) supplies ``|name|`` values that a build
    configuration would define.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(8)
    lines = lines.split("\n")
    known = {**(labels or {}), **rst_labels(text)}
    targets = {" ".join(m.group(1).lower().split()): m.group(2)
               for m in _RST_TARGET_RE.finditer(text)}
    subs = dict(substitutions or {})
    for m in _RST_SUBSTITUTION_DEF_RE.finditer(text):
        subs[m.group(1)] = (_rst_inline(" ".join(m.group(3).split()), known,
                                        targets)
                            if m.group(2) == "replace" else "")
    while lines and (not lines[0].strip() or _RST_FIELD_RE.match(lines[0])):
        lines.pop(0)                  # file-level field list (":tocdepth:")
    body = "\n".join(_rst_body(lines, []))
    body = "".join(part if is_code
                   else _substitute(_rst_inline(part, known, targets), subs)
                   for is_code, part in _split_fences(body))
    return _BLANK_RUN_RE.sub("\n\n", body).strip()


def looks_like_rst(text: str) -> bool:
    """Cheap check used when a registry declares no content type."""
    sample = text[:4000]
    if "```" in sample or re.search(r"^#{1,6}\s", sample, re.MULTILINE):
        return False
    return bool(re.search(
        r"^\.\.\s+[\w-]+::|^[=\-~]{3,}\s*$|::\s*$|``\w|`[^`\n]+ <[^>\n]+>`_",
        sample, re.MULTILINE))
