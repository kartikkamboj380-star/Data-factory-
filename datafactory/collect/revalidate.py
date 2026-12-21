"""Conditional-request (ETag / Last-Modified) revalidation store.

A small, bounded, atomically-persisted JSON store that remembers response
validators per URL plus the body of *small* responses (API payloads such as
registry JSON).  On a later fetch the fetcher sends ``If-None-Match`` /
``If-Modified-Since``; a 304 answer is served from the stored body — saving
the full transfer on unchanged content (repeat runs, restarts).

Large bodies (archives, tarballs) are NOT stored here — they already use the
content-addressed cache.  The store is bounded (entries and body size) and
crash-safe (atomic writes).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_MAX_ENTRIES = 4096
DEFAULT_MAX_BODY_BYTES = 64 * 1024


class ValidatorStore:
    def __init__(self, path: str | Path,
                 max_entries: int = DEFAULT_MAX_ENTRIES,
                 max_body_bytes: int = DEFAULT_MAX_BODY_BYTES):
        self.path = Path(path)
        self.max_entries = max_entries
        self.max_body_bytes = max_body_bytes
        self.data: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.saved_304 = 0
        self._dirty = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = loaded
        except (OSError, json.JSONDecodeError) as exc:
            self.data = {}
            self.path = self.path.with_suffix(".corrupt.bak")
            try:
                self.path.write_text("{}", encoding="utf-8")
            except OSError:
                pass
            self._real_path_warning = str(exc)

    # ------------------------------------------------------------- ops
    def validators_for(self, url: str) -> dict[str, str]:
        entry = self.data.get(url) or {}
        out: dict[str, str] = {}
        if entry.get("etag"):
            out["If-None-Match"] = entry["etag"]
        if entry.get("last_modified"):
            out["If-Modified-Since"] = entry["last_modified"]
        return out

    def cached_body(self, url: str) -> bytes:
        entry = self.data.get(url) or {}
        return (entry.get("body") or "").encode("utf-8")

    def record(self, url: str, headers: dict[str, str], body: bytes) -> None:
        etag = headers.get("etag") or headers.get("ETag") or ""
        last_mod = (headers.get("last-modified")
                    or headers.get("Last-Modified") or "")
        if not etag and not last_mod:
            return
        oversize = len(body) > self.max_body_bytes
        if len(self.data) >= self.max_entries and url not in self.data:
            # drop the oldest ~5% to stay bounded
            keys = list(self.data.keys())[:max(1, self.max_entries // 20)]
            for k in keys:
                self.data.pop(k, None)
        self.data[url] = {
            # validators are kept even for oversize responses (a 304 still
            # proves the content unchanged); only the BODY is dropped
            "etag": etag,
            "last_modified": last_mod,
            "body": "" if oversize else body.decode("utf-8", "replace"),
        }
        self._dirty = True

    def note_304(self, url: str) -> None:
        self.saved_304 += 1
        self.hits += 1

    def stats(self) -> dict[str, int]:
        return {"entries": len(self.data), "revalidations_304": self.saved_304}

    def flush(self) -> None:
        if not self._dirty:
            return
        try:
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent),
                                       suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, ensure_ascii=False)
            os.replace(tmp, self.path)
            self._dirty = False
        except OSError:
            try:
                os.unlink(tmp)
            except (OSError, NameError, UnboundLocalError):
                pass
