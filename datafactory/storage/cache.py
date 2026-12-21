"""Content-addressed cache for downloads and extracted artifacts.

* cache key = sha256(kind + url + processing_version) — identical payloads are
  stored once, no matter how many runs reference them
* hard size cap with LRU-style eviction (oldest atime first)
* entries carry metadata (etag/last-modified/checksum/created_at) in a
  sidecar ``.meta.json`` so unchanged sources are never re-downloaded
* never raises on I/O problems: callers degrade to a cache miss
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from ..util import now_iso, sha256_text

log = logging.getLogger("datafactory.cache")

VERSION = "v1"


class ContentAddressedCache:
    def __init__(self, root: str | Path, max_bytes: int = 2 * 1024 ** 3):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self.evicted_files = 0
        self._enabled = True
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning("cache disabled (cannot create %s): %s", self.root, exc)
            self._enabled = False

    # ------------------------------------------------------------- keys
    @staticmethod
    def key_for(kind: str, url: str, version: str = VERSION) -> str:
        return sha256_text(f"{kind}|{version}|{url}")[:32]

    def _dir_for(self, key: str) -> Path:
        return self.root / key[:2] / key

    # ------------------------------------------------------------- ops
    def has(self, key: str) -> bool:
        if not self._enabled:
            return False
        d = self._dir_for(key)
        ok = d.is_dir() and (d / ".meta.json").is_file()
        if ok:
            self.hits += 1
            try:
                os.utime(d / ".meta.json", None)
            except OSError:
                pass
        else:
            self.misses += 1
        return ok

    def path(self, key: str) -> Path:
        return self._dir_for(key)

    def put_dir(self, key: str, src_dir: Path,
                meta: dict[str, Any] | None = None) -> Path | None:
        if not self._enabled:
            return None
        dest = self._dir_for(key)
        try:
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_dir), str(dest))
            info = {"key": key, "created_at": now_iso(),
                    "bytes": _dir_size(dest), **(meta or {})}
            (dest / ".meta.json").write_text(
                json.dumps(info, ensure_ascii=False), encoding="utf-8")
            self._enforce_budget()
            return dest
        except OSError as exc:
            log.debug("cache put failed for %s: %s", key, exc)
            return None

    def put_file(self, key: str, src_file: Path,
                 meta: dict[str, Any] | None = None) -> Path | None:
        if not self._enabled:
            return None
        staging = self.root / f".staging-{key}"
        try:
            staging.mkdir(parents=True, exist_ok=True)
            dest_file = staging / src_file.name
            shutil.copy2(str(src_file), str(dest_file))
            return self.put_dir(key, staging, meta)
        except OSError as exc:
            log.debug("cache put_file failed for %s: %s", key, exc)
            shutil.rmtree(staging, ignore_errors=True)
            return None

    # ---------------------------------------------------------- budget
    def usage_bytes(self) -> int:
        if not self._enabled:
            return 0
        return _dir_size(self.root)

    def _enforce_budget(self) -> int:
        """Evict oldest entries until under budget. Returns evicted bytes."""
        if not self._enabled or self.max_bytes <= 0:
            return 0
        evicted = 0
        while True:
            usage = self.usage_bytes()
            if usage <= self.max_bytes:
                return evicted
            entries = [d for d in self.root.glob("*/*")
                       if (d / ".meta.json").is_file()]
            if not entries:
                return evicted
            oldest = min(entries,
                         key=lambda d: _mtime(d / ".meta.json"))
            size = _dir_size(oldest)
            shutil.rmtree(oldest, ignore_errors=True)
            parent = oldest.parent
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
            evicted += size
            self.evicted_files += 1

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "hits": self.hits,
            "misses": self.misses,
            "evicted_files": self.evicted_files,
            "usage_bytes": self.usage_bytes(),
            "max_bytes": self.max_bytes,
        }

    def clear(self) -> int:
        """Remove everything in the cache. Returns bytes freed."""
        freed = self.usage_bytes()
        if self._enabled:
            shutil.rmtree(self.root, ignore_errors=True)
            self.root.mkdir(parents=True, exist_ok=True)
        return freed


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0
