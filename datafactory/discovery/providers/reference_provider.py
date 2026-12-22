"""Curated reference provider: authoritative tutorials from GitHub.

Lists the configured files through the GitHub contents API (pinned ref),
fetches them (without a token from raw.githubusercontent.com, which does not
use the 60 requests/hour unauthenticated API quota) and resolves
reStructuredText cross-references across the collection, so "see
:ref:`tut-match`" names the section it points to.  Files are yielded one
source in turn, so a byte budget that stops collection early still leaves
every source represented.

``reference_library`` collects the sources marked ``extended`` in batches.
Sources live in :mod:`datafactory.discovery.reference_sources`.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import posixpath
import re
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from ...extract.markup import rst_labels
from ..base import DiscoveryContext, RawItem, SourceProvider, register_provider
from ..reference_sources import matching_sources
from .github_provider import API, _headers

log = logging.getLogger("datafactory.provider.reference")

RAW = "https://raw.githubusercontent.com"
_SUFFIXES = (".md", ".rst")
_MAX_FILE_BYTES = 400_000
_MAX_INCLUDES, _MAX_INCLUDE_BYTES = 60, 100_000
# GitBook-style includes of program files
_INCLUDE_RE = re.compile(rb'\{%\s*include\s+"([^"\n]+)"\s*%\}')
# Sphinx inclusions: the example file behind a lead-in paragraph
_RST_INCLUDE_RE = re.compile(
    rb"(?m)^[ \t]*\.\.[ \t]+(literalinclude|include)::[ \t]*(\S+)[ \t]*\n"
    rb"(?:[ \t]+:[^\n]*\n)*")
_INCLUDE_LANGS = {".py": "python", ".pycon": "pycon", ".pyx": "cython",
                  ".txt": "text", ".rst": "rst", ".md": "markdown",
                  ".json": "json", ".yaml": "yaml", ".yml": "yaml",
                  ".toml": "toml", ".sh": "bash", ".c": "c", ".h": "c",
                  ".cpp": "cpp", ".js": "javascript", ".java": "java",
                  ".rb": "ruby", ".go": "go", ".rs": "rust"}


@register_provider("reference")
class ReferenceProvider(SourceProvider):
    name = "reference"
    description = ("curated, license-checked tutorials and guides for the "
                   "topic (e.g. the official Python tutorial and HOWTOs)")
    tags: ClassVar[set[str]] = {"api", "docs", "reference"}
    extended = False

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        sources = [s for s in matching_sources(
            ctx.topic, str(ctx.options.get("language", "")),
            ctx.options.get("sources"))
            if bool(s.get("extended")) == self.extended]
        if not sources:
            log.info("%s: no curated sources for topic %r", self.name,
                     ctx.topic)
            return
        streams = [self._source_items(s, ctx) for s in sources]
        try:
            active = list(streams)
            while active and not ctx.should_stop():
                for stream in list(active):
                    try:
                        yield await anext(stream)
                    except StopAsyncIteration:
                        active.remove(stream)
        finally:
            for stream in streams:
                await stream.aclose()

    async def _source_items(self, source: dict[str, Any],
                            ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        repo, ref = str(source["repo"]), str(source.get("ref", "main"))
        paths = await self._list_files(source, repo, ref, ctx)
        semaphore = asyncio.Semaphore(int(ctx.options.get("concurrency", 4)))

        async def fetch(path: str) -> tuple[str, bytes]:
            url = f"https://github.com/{repo}/blob/{ref}/{path}"
            if ctx.state is not None and ctx.state.url_processed(url):
                return path, b""            # resume: already consumed
            async with semaphore:
                if ctx.should_stop():
                    return path, b""
                res = await self._fetch_file(repo, ref, path, ctx)
                if not res.ok:
                    log.warning("%s: %s/%s not fetched (status=%s)",
                                self.name, repo, path, res.status)
                    return path, b""
                if path.endswith(".md") and _INCLUDE_RE.search(res.body):
                    return path, await self._resolve_includes(
                        repo, ref, path, res.body, ctx)
                if path.endswith(".rst") and _RST_INCLUDE_RE.search(res.body):
                    return path, await self._resolve_rst_includes(
                        repo, ref, path, res.body, ctx)
            return path, res.body

        labels: dict[str, str] = {}
        batch = int(source.get("batch") or 0) or len(paths) or 1
        total = 0
        for start in range(0, len(paths), batch):
            if ctx.should_stop():
                break
            files = [(p, body) for p, body in await asyncio.gather(
                *(fetch(p) for p in paths[start:start + batch])) if body]
            for path, body in files:
                if path.endswith(".rst"):
                    labels.update(rst_labels(body.decode("utf-8", "replace")))
            for path, body in files:
                total += 1
                yield self._item(source, repo, ref, path, body, labels)
        log.info("%s: %s: %d files", self.name, repo, total)

    def _item(self, source: dict[str, Any], repo: str, ref: str, path: str,
              body: bytes, labels: dict[str, str]) -> RawItem:
        return RawItem(
            url=f"https://github.com/{repo}/blob/{ref}/{path}",
            provider=self.name, body=body,
            content_type=("text/x-rst" if path.endswith(".rst")
                          else "text/markdown"),
            meta={
                "source_id": repo,
                "path": path,
                "license": str(source.get("license", "")),
                "license_url": str(source.get("license_url", "")),
                "rst_labels": dict(labels),
                "rst_substitutions": dict(source.get("substitutions", {})),
            })

    async def _resolve_includes(self, repo: str, ref: str, path: str,
                                body: bytes, ctx: DiscoveryContext) -> bytes:
        """Replace ``{% include "file" %}`` with the file's (escaped) text."""
        files: dict[bytes, bytes] = {}
        for target in _INCLUDE_RE.findall(body)[:_MAX_INCLUDES]:
            name = posixpath.normpath(posixpath.join(
                posixpath.dirname(path), target.decode("utf-8", "replace")))
            if target in files or name.startswith(("..", "/")):
                continue
            res = await self._fetch_file(repo, ref, name, ctx)
            if res.ok and len(res.body) <= _MAX_INCLUDE_BYTES:
                files[target] = html.escape(
                    res.body.decode("utf-8", "replace"), quote=False).encode()
        return _INCLUDE_RE.sub(lambda m: files.get(m.group(1), b""), body)

    async def _resolve_rst_includes(self, repo: str, ref: str, path: str,
                                    body: bytes,
                                    ctx: DiscoveryContext) -> bytes:
        """Inline ``.. include::`` / ``.. literalinclude::`` targets.

        ``literalinclude`` becomes a code block (its prose lead-in would
        otherwise promise an example that is not there); ``include``
        inserts the fragment's reStructuredText as-is.
        """
        repl: dict[bytes, bytes] = {}

        async def expand(m: re.Match[bytes]) -> None:
            kind, target = m.group(1), m.group(2)
            if target in repl:
                return
            name = posixpath.normpath(posixpath.join(
                posixpath.dirname(path), target.decode("utf-8", "replace")))
            if name.startswith(("..", "/")):
                repl[target] = b"\n"
                return
            res = await self._fetch_file(repo, ref, name, ctx)
            if not res.ok or len(res.body) > _MAX_INCLUDE_BYTES:
                repl[target] = b"\n"
                return
            text = res.body.decode("utf-8", "replace").replace("\r\n", "\n")
            if kind == b"include" and name.endswith((".rst", ".txt")):
                repl[target] = (text.strip("\n") + "\n\n").encode()
                return
            lang = (_INCLUDE_LANGS.get(posixpath.splitext(name)[1].lower())
                    or "text")
            indented = "\n".join("    " + ln if ln.strip() else ""
                                  for ln in text.strip("\n").split("\n"))
            repl[target] = (f"\n.. code-block:: {lang}\n\n{indented}\n\n"
                            ).encode()

        matches = list(_RST_INCLUDE_RE.finditer(body))[:_MAX_INCLUDES]
        for m in matches:
            await expand(m)
        return _RST_INCLUDE_RE.sub(
            lambda m: repl.get(m.group(2), b"\n"), body)

    async def _fetch_file(self, repo: str, ref: str, path: str,
                          ctx: DiscoveryContext) -> Any:
        headers = {**_headers(), "Accept": "application/vnd.github.raw+json"}
        if "Authorization" not in headers:
            res = await ctx.fetcher.fetch(f"{RAW}/{repo}/{ref}/{path}",
                                          check_robots=False)
            if res.ok:
                return res
        return await ctx.fetcher.fetch(
            f"{API}/repos/{repo}/contents/{path}?ref={ref}",
            headers=headers, check_robots=False)

    async def _list_files(self, source: dict[str, Any], repo: str, ref: str,
                          ctx: DiscoveryContext) -> list[str]:
        """The configured files; directories expand to their documents."""
        excluded = set(source.get("exclude", ()))
        out: list[str] = []
        for path in source.get("paths", ()):
            path = str(path).strip("/")
            if path.endswith(_SUFFIXES):
                out.append(path)
                continue
            res = await ctx.fetcher.fetch(
                f"{API}/repos/{repo}/contents/{path}?ref={ref}",
                headers=_headers(), check_robots=False)
            try:
                entries = json.loads(res.body) if res.ok else None
            except json.JSONDecodeError:
                entries = None
            if not isinstance(entries, list):
                log.warning("reference: cannot list %s/%s (status=%s)",
                            repo, path, res.status)
                continue
            out += sorted(
                e["path"] for e in entries
                if e.get("type") == "file" and e["name"].endswith(_SUFFIXES)
                and e["name"] not in excluded
                and int(e.get("size", 0)) <= _MAX_FILE_BYTES)
        return list(dict.fromkeys(out))


@register_provider("reference_library")
class ReferenceLibraryProvider(ReferenceProvider):
    description = ("extended curated reference manuals (e.g. the Python "
                   "library and language references)")
    extended = True
