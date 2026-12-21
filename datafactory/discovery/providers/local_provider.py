"""Local files provider: collect from user-provided paths (offline source).

Accepts ``paths`` (list of files or directories, recursive) and optional
``include``/``exclude`` glob patterns.  Useful for air-gapped corpora, saved
HTML snapshots and pre-downloaded archives.  No network access happens here.
"""

from __future__ import annotations

import fnmatch
import logging
import os
from pathlib import Path
from typing import AsyncIterator

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider)

log = logging.getLogger("datafactory.provider.local")

_TEXT_SUFFIXES = {".md", ".rst", ".txt", ".html", ".htm", ".json", ".yaml",
                  ".yml", ".py", ".js", ".ts", ".java", ".cs", ".cpp", ".c",
                  ".h", ".go", ".rs", ".rb", ".sql", ".ipynb", ".csv"}
MAX_FILE_BYTES = 10 * 1024 * 1024


@register_provider("local")
class LocalFilesProvider(SourceProvider):
    name = "local"
    description = ("local files/directories (option paths=[...]): reads "
                   "user-provided text files offline; honors include/exclude "
                   "globs; never touches the network")
    tags = {"files", "offline"}
    requires_network = False

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        raw_paths = opts.get("paths") or []
        if isinstance(raw_paths, str):
            raw_paths = [raw_paths]
        include = [str(g) for g in (opts.get("include") or [])]
        exclude = [str(g) for g in (opts.get("exclude") or [])]
        max_files = int(opts.get("max_files", 50000))

        files: list[Path] = []
        for raw in raw_paths:
            p = Path(raw).expanduser()
            if p.is_dir():
                for root, _dirs, names in os.walk(p):
                    for n in names:
                        files.append(Path(root) / n)
                        if len(files) >= max_files:
                            break
                    if len(files) >= max_files:
                        break
            elif p.is_file():
                files.append(p)
            else:
                log.warning("local provider: path %s does not exist", raw)

        produced = 0
        for path in files:
            if ctx.should_stop() or produced >= max_files:
                return
            if path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            name = path.name
            if include and not any(fnmatch.fnmatch(name, g) for g in include):
                continue
            if any(fnmatch.fnmatch(name, g) for g in exclude):
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                body = path.read_bytes()
            except OSError as exc:
                log.debug("local: cannot read %s: %s", path, exc)
                continue
            if not body.strip():
                continue
            produced += 1
            ctype = ("text/html" if path.suffix.lower() in (".html", ".htm")
                     else "text/markdown" if path.suffix.lower() in
                     (".md", ".rst") else "text/plain")
            yield RawItem(
                url=path.resolve().as_uri(),
                provider=self.name, body=body, content_type=ctype,
                meta={
                    "source_id": str(path),
                    "license": str(opts.get("license", "")),
                    "title": path.stem[:200],
                    "collected_at": "",
                    "path": str(path),
                },
            )
