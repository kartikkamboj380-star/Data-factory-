"""Shared utilities: size parsing, hashing, time helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

_SIZE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    # binary aliases used colloquially
    "k": 1024,
    "m": 1024**2,
    "g": 1024**3,
    "t": 1024**4,
}


def parse_size(text: str | float) -> int:
    """Parse a human size string ('10 GB', '500MB', '1.5GiB', 1024) into bytes."""
    if isinstance(text, (int, float)):
        if text < 0:
            raise ValueError("size must be non-negative")
        return int(text)
    s = str(text).strip().lower().replace("_", "").replace(" ", "")
    if not s:
        raise ValueError("empty size string")
    # split number and unit
    i = 0
    while i < len(s) and (s[i].isdigit() or s[i] == "."):
        i += 1
    num_s, unit = s[:i], s[i:] or "b"
    if not num_s:
        raise ValueError(f"cannot parse size: {text!r}")
    if unit not in _SIZE_UNITS:
        raise ValueError(f"unknown size unit {unit!r} in {text!r}")
    value = float(num_s)
    if math.isnan(value) or value < 0:
        raise ValueError(f"invalid size: {text!r}")
    return int(value * _SIZE_UNITS[unit])


def human_size(n: float) -> str:
    """Format bytes as a human readable string."""
    n = float(n)
    for unit, factor in (("PB", 1000**5), ("TB", 1000**4), ("GB", 1000**3),
                         ("MB", 1000**2), ("KB", 1000)):
        if abs(n) >= factor:
            return f"{n / factor:.2f} {unit}"
    return f"{int(n)} B"


# words that say what kind of dataset is wanted, not what it is about
GENERIC_TOPIC_WORDS = frozenset({
    "all", "answer", "answers", "code", "coding", "developer", "developers",
    "development", "education", "educational", "example", "examples", "from",
    "language", "languages", "learn", "learning", "level", "levels",
    "program", "programming", "qa", "question", "questions", "software",
    "tutorial", "tutorials"})


@lru_cache(maxsize=1024)
def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Match ``keyword`` at a word start ("function" matches "functions");
    short keywords ("py", "go") only as whole words, never inside "copy".
    """
    end = r"(?![a-z0-9])" if len(keyword) <= 3 else ""
    return re.compile(rf"(?<![a-z0-9]){re.escape(keyword.lower())}{end}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def iter_file_chunks(path: str, chunk_size: int = 1 << 20):
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    for chunk in iter_file_chunks(path):
        h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write ``text`` atomically: temp file in the same dir, then rename.

    A crash mid-write can never leave a truncated file at ``path`` — the
    rename is the commit point (same filesystem, so it is atomic).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    """Atomically write ``obj`` as pretty-printed JSON."""
    atomic_write_text(path,
                      json.dumps(obj, ensure_ascii=False, indent=indent,
                                 default=str) + "\n")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class RateTracker:
    """Weighted event tracker: units/second over a sliding window.

    ``tick(n)`` records ``n`` units (bytes, records, …) at the current time;
    ``rate`` returns units per second over the window — correct for both
    byte throughput and item counts.
    """

    def __init__(self, window: float = 10.0):
        self.window = window
        self._events: list[tuple[float, float]] = []

    def tick(self, n: float = 1) -> None:
        t = time.monotonic()
        self._events.append((t, float(n)))
        cutoff = t - self.window
        i = 0
        while i < len(self._events) and self._events[i][0] < cutoff:
            i += 1
        if i:
            del self._events[:i]

    @property
    def rate(self) -> float:
        if not self._events:
            return 0.0
        # sustained rate over the full sliding window: stable under bursts
        # (dividing by the observed span would wildly overestimate right
        # after a tight batch of events)
        total = sum(n for _, n in self._events)
        return total / self.window if self.window > 0 else 0.0

    def eta_seconds(self, remaining: float,
                    rate: float | None = None) -> float | None:
        """Estimated seconds to process `remaining` units at current rate."""
        r = self.rate if rate is None else rate
        if r <= 0 or remaining <= 0:
            return None
        return remaining / r


def chunks(seq: Iterable, size: int):
    """Yield fixed-size lists from an iterable (batching helper)."""
    batch: list = []
    for item in seq:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
