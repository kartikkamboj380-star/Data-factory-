"""HTML -> main-content extraction (readability-style, boilerplate removal).

Strategy:
  1. drop non-content nodes (script/style/nav/footer/header/aside/forms...)
  2. score candidate containers by text volume, link density, class/id hints
  3. keep the best-scoring subtree(s); convert <pre>/<code> to fenced blocks
  4. return clean markdown-ish text plus extraction metadata

The extractor is conservative: it keeps useful technical content and source
context rather than aggressively trimming unknown layouts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

try:
    import trafilatura as _trafilatura
    HAS_TRAFILATURA = True
except ImportError:  # optional 'web' extra; readability-lite is the fallback
    _trafilatura = None
    HAS_TRAFILATURA = False

DROP_TAGS = {"script", "style", "noscript", "iframe", "svg", "canvas", "form",
             "button", "input", "select", "textarea", "video", "audio",
             "object", "embed", "template"}
NEUTRAL_TAGS = {"nav", "footer", "header", "aside", "menu", "menubar"}

POSITIVE_HINTS = re.compile(
    r"(article|content|main|post|entry|body|docs?|documentation|tutorial|"
    r"guide|reference|manual|markdown|prose|text|story|lesson|example|"
    r"answer|question|description)", re.IGNORECASE)
NEGATIVE_HINTS = re.compile(
    r"(comment|sidebar|side-bar|menu|nav|footer|header|banner|promo|advert|"
    r"share|social|related|recommend|popup|modal|cookie|subscribe|newsletter|"
    r"breadcrumb|pagination|widget|toolbar|meta|copyright|license-note)", re.IGNORECASE)

_TAG_BLOCK = {"p", "div", "section", "article", "li", "tr", "br", "h1", "h2",
              "h3", "h4", "h5", "h6", "pre", "blockquote", "table", "ul", "ol",
              "dl", "dd", "dt", "figure", "figcaption"}


@dataclass
class HtmlExtraction:
    text: str = ""
    title: str = ""
    description: str = ""
    word_count: int = 0
    code_blocks: int = 0
    links_found: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def _try_trafilatura(html: str, url: str) -> HtmlExtraction | None:
    """Trafilatura path: markdown output incl. code blocks; None on any
    failure so the caller falls back to readability-lite."""
    if _trafilatura is None:  # pragma: no cover
        return None
    try:
        text = _trafilatura.extract(
            html, url=url, output_format="markdown", include_tables=True,
            favor_recall=True)
        if not text or len(text.strip()) < 80:
            return None
        out = HtmlExtraction()
        out.text = text.strip()
        out.word_count = len(out.text.split())
        out.code_blocks = len(re.findall(r"```", out.text)) // 2
        # metadata parity with readability-lite (title/description)
        try:
            md = _trafilatura.extract_metadata(html)
            if md is not None:
                out.title = (md.title or "").strip()[:500]
                out.description = (md.description or "").strip()[:1000]
        except Exception:  # noqa: BLE001 - metadata is optional
            pass
        out.meta = {"extractor": "trafilatura", "url": url}
        return out
    except Exception:  # noqa: BLE001 - extraction must never raise
        return None


def _class_id_hint(el: Tag) -> float:
    cls = ' '.join(el.get('class') or [])
    hints = f"{cls} {el.get('id') or ''}"
    score = 0.0
    if POSITIVE_HINTS.search(hints):
        score += 15.0
    if NEGATIVE_HINTS.search(hints):
        score -= 25.0
    return score


def _link_density(el: Tag) -> float:
    text_len = len(el.get_text(" ", strip=True))
    if text_len == 0:
        return 1.0
    link_len = sum(len(a.get_text(" ", strip=True)) for a in el.find_all("a"))
    return min(1.0, link_len / text_len)


def _text_length(el: Tag) -> int:
    return len(el.get_text(" ", strip=True))


def extract_main_content(html: str, url: str = "") -> HtmlExtraction:
    """Extract main content: trafilatura (optional extra, measured faster)
    when installed, else the built-in readability-lite extractor."""
    out = HtmlExtraction()
    if not html or not html.strip():
        return out
    if HAS_TRAFILATURA and url:
        extracted = _try_trafilatura(html, url)
        if extracted is not None:
            return extracted
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # noqa: BLE001
        soup = BeautifulSoup(html, "html.parser")

    # ---------------------------------------------------------- page meta
    if soup.title and soup.title.string:
        out.title = soup.title.string.strip()[:500]
    h1 = soup.find("h1")
    if h1:
        t = h1.get_text(" ", strip=True)
        if t and len(t) < 300:
            out.title = t
    for meta in soup.find_all("meta"):
        name = (meta.get("name") or meta.get("property") or "").lower()
        if name in ("description", "og:description", "twitter:description"):
            content = meta.get("content") or ""
            if content and not out.description:
                out.description = content.strip()[:1000]
        if name in ("og:title", "twitter:title") and not out.title:
            out.title = (meta.get("content") or "").strip()[:500]

    # ------------------------------------------------- drop boilerplate
    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    for tag in list(soup.find_all(NEUTRAL_TAGS)):
        # keep <header> when it wraps the main heading of an article
        if tag.name == "header" and tag.find("h1"):
            continue
        tag.decompose()

    # ------------------------------------------------------ score nodes
    candidates = soup.find_all(["article", "main", "section", "div"])
    best: Tag | None = None
    best_score = float("-inf")
    for el in candidates:
        text_len = _text_length(el)
        if text_len < 100:
            continue
        score = (text_len ** 0.5)
        score += _class_id_hint(el)
        score *= (1.0 - 0.9 * _link_density(el))
        # prefer top-level containers slightly
        score += min(30.0, len(el.find_all(["p", "pre", "li"])) * 2.0)
        if score > best_score:
            best_score = score
            best = el

    root = best if best is not None else (soup.find("body") or soup)
    out.links_found = len(root.find_all("a")) if isinstance(root, Tag) else 0

    text = _render_text(root)
    text = _collapse_whitespace(text)
    out.text = text.strip()
    out.word_count = len(out.text.split())
    out.code_blocks = len(re.findall(r"```", out.text)) // 2
    out.meta = {"extractor": "readability-lite",
                "selected": getattr(root, "name", "document"),
                "score": round(best_score, 1) if best else None,
                "url": url}
    return out


def _render_text(node: Any) -> str:
    """Render a subtree to markdown-ish text, preserving code blocks."""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name == "pre":
        code = node.get_text("", strip=False)
        lang = ""
        code_tag = node.find("code")
        if code_tag:
            classes = " ".join(code_tag.get("class") or [])
            m = re.search(r"language-([\w+-]+)", classes)
            if m:
                lang = m.group(1)
        body = code.strip("\n")
        if not body.strip():
            return ""
        return f"\n\n```{lang}\n{body}\n```\n\n"
    if name == "br":
        return "\n"
    if name in ("p", "div", "section", "article", "li", "blockquote",
                "figcaption", "td", "th", "dd", "dt"):
        inner = "".join(_render_text(c) for c in node.children)
        # a fence must start its own line to stay a code block
        prefix = ("- " if name == "li"
                  and not inner.strip().startswith("```") else "")
        return f"\n\n{prefix}{inner.strip()}\n\n" if inner.strip() else ""
    if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(name[1])
        inner = node.get_text(" ", strip=True)
        return f"\n\n{'#' * level} {inner}\n\n" if inner else ""
    if name in ("strong", "b"):
        inner = node.get_text("", strip=True)
        return f"**{inner}**" if inner else ""
    if name in ("em", "i"):
        inner = node.get_text("", strip=True)
        return f"*{inner}*" if inner else ""
    if name == "code":
        inner = node.get_text("", strip=True)
        return f"`{inner}`" if inner and "\n" not in inner else inner
    if name == "a":
        inner = node.get_text(" ", strip=True)
        href = node.get("href") or ""
        if not inner:
            return ""
        if href.startswith(("http://", "https://")) and inner != href:
            return f"[{inner}]({href})"
        return inner
    if name == "table":
        rows = []
        for tr in node.find_all("tr"):
            cells = [c.get_text(" ", strip=True).replace("|", "\\|")
                     for c in tr.find_all(["td", "th"])]
            if cells:
                rows.append("| " + " | ".join(cells) + " |")
                if len(rows) == 1:
                    rows.append("|" + "---|" * len(cells))
        return "\n\n" + "\n".join(rows) + "\n\n" if rows else ""
    if name in ("ul", "ol"):
        if node.find("pre"):
            # flattening to one line per item would destroy the code
            return "\n\n" + "".join(_render_text(c)
                                    for c in node.children) + "\n\n"
        parts = []
        for i, li in enumerate(node.find_all("li", recursive=False), 1):
            t = li.get_text(" ", strip=True)
            if t:
                parts.append(f"{i}. {t}" if name == "ol" else f"- {t}")
        return "\n\n" + "\n".join(parts) + "\n\n" if parts else ""
    # generic container
    return "".join(_render_text(c) for c in node.children)


_WS_RE = re.compile(r"[ \t\r\f\v]+")


def _collapse_whitespace(text: str) -> str:
    """Normalize spacing outside code fences; code keeps its indentation."""
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    out: list[str] = []
    in_code = False
    blank = 0
    for line in text.split("\n"):
        fence = line.lstrip().startswith("```")
        if not in_code:
            line = _WS_RE.sub(" ", line).rstrip()
            if fence:
                line = line.lstrip()
            blank = blank + 1 if not line else 0
            if blank > 1:
                continue
        else:
            line = line.rstrip()
        if fence:
            in_code = not in_code
            blank = 0
        out.append(line)
    return "\n".join(out)
