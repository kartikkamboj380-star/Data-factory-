"""Disk-backed stage storage: streaming JSONL part files per pipeline stage.

Design goals:
  * never load a whole stage into RAM (append-only streaming writes)
  * exact byte accounting per stage (raw / extracted / cleaned / verified)
  * resumable: part files are discovered on startup, writers reopen the last part
  * sharded output so downstream consumers can process in chunks
"""

from __future__ import annotations

import json
import os
import threading
from array import array
from collections import Counter, OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..records import Record, Stage, record_from_json

PART_PREFIX = "part-"
PART_SUFFIX = ".jsonl"


class StageWriter:
    """Append-only JSONL writer with automatic part-file rotation."""

    def __init__(self, stage_dir: Path, shard_bytes: int = 256 * 1024 * 1024,
                 fsync_every: int = 0):
        self.stage_dir = Path(stage_dir)
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.shard_bytes = shard_bytes
        self.fsync_every = fsync_every
        self._lock = threading.Lock()
        self._index = self._next_index()
        self._fh = None
        self._bytes_written = 0
        self._records_written = 0
        self._open_part(self._index)

    # ------------------------------------------------------------- lifecycle
    def _next_index(self) -> int:
        max_idx = -1
        for p in self.stage_dir.glob(f"{PART_PREFIX}*{PART_SUFFIX}"):
            try:
                max_idx = max(max_idx, int(p.name[len(PART_PREFIX):-len(PART_SUFFIX)]))
            except ValueError:
                continue
        return max_idx + 1

    def _part_path(self, index: int) -> Path:
        return self.stage_dir / f"{PART_PREFIX}{index:05d}{PART_SUFFIX}"

    def _open_part(self, index: int) -> None:
        if self._fh:
            self._fh.close()
        self._fh = open(self._part_path(index), "a", encoding="utf-8")
        self._bytes_written = os.path.getsize(self._part_path(index))

    def _rotate_if_needed(self, incoming: int) -> None:
        if (self._bytes_written > 0
                and self._bytes_written + incoming > self.shard_bytes):
            self._index += 1
            self._open_part(self._index)

    # ---------------------------------------------------------------- write
    def write_record(self, record: Record) -> int:
        line = record.to_json() + "\n"
        return self.write_line(line)

    def write_line(self, line: str) -> int:
        data = line if line.endswith("\n") else line + "\n"
        encoded = data.encode("utf-8")
        with self._lock:
            self._rotate_if_needed(len(encoded))
            assert self._fh is not None
            self._fh.write(data)
            self._bytes_written += len(encoded)
            self._records_written += 1
            if self.fsync_every and self._records_written % self.fsync_every == 0:
                self._fh.flush()
                os.fsync(self._fh.fileno())
        return len(encoded)

    def write_many(self, records: list[Record]) -> int:
        return sum(self.write_record(r) for r in records)

    def flush(self) -> None:
        with self._lock:
            if self._fh:
                self._fh.flush()

    def sync(self) -> None:
        """Flush and fsync: what was written survives a crash."""
        with self._lock:
            if self._fh:
                self._fh.flush()
                os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if self._fh:
                self._fh.flush()
                self._fh.close()
                self._fh = None

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    @property
    def records_written(self) -> int:
        return self._records_written

    def __enter__(self) -> StageWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def stage_dir(workdir: Path, stage: Stage | str) -> Path:
    name = stage.value if isinstance(stage, Stage) else stage
    return Path(workdir) / "stages" / name


def iter_stage_records(workdir: Path, stage: Stage | str,
                       include_text: bool = True) -> Iterator[Record]:
    """Stream records from a stage, newest run appended after older parts."""
    d = stage_dir(workdir, stage)
    if not d.exists():
        return
    for part in sorted(d.glob(f"{PART_PREFIX}*{PART_SUFFIX}")):
        with open(part, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = record_from_json(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if not include_text:
                    rec.text = ""
                yield rec


def stage_bytes(workdir: Path, stage: Stage | str) -> int:
    d = stage_dir(workdir, stage)
    if not d.exists():
        return 0
    return sum(p.stat().st_size for p in d.glob(f"{PART_PREFIX}*{PART_SUFFIX}"))


def stage_record_count(workdir: Path, stage: Stage | str) -> int:
    d = stage_dir(workdir, stage)
    if not d.exists():
        return 0
    total = 0
    for part in d.glob(f"{PART_PREFIX}*{PART_SUFFIX}"):
        with open(part, "rb") as f:
            total += sum(1 for line in f if line.strip())
    return total


def stage_stats(workdir: Path) -> dict[str, dict[str, Any]]:
    """Bytes/records for every stage present in the workdir."""
    out: dict[str, dict[str, Any]] = {}
    for stage in Stage:
        d = stage_dir(workdir, stage)
        if not d.exists():
            out[stage.value] = {"bytes": 0, "records": 0}
            continue
        parts = sorted(d.glob(f"{PART_PREFIX}*{PART_SUFFIX}"))
        out[stage.value] = {
            "bytes": sum(p.stat().st_size for p in parts),
            "records": sum(
                sum(1 for line in open(p, "rb") if line.strip()) for p in parts
            ),
            "parts": len(parts),
        }
    return out


class DedupIndex:
    """Disk-backed deduplication index (sqlite).

    * exact keys: sha256 of normalized text
    * near-dup keys: MinHash band signatures (insert-only LSH lookup)

    ``kind`` separates document-level entries from typed-record entries, so a
    structured child is never compared with the document it was cut from.

    With ``autocommit=False`` writes stay in one open transaction until
    :meth:`commit`.  The orchestrator commits only after the records they
    describe are on disk, so a crash can never leave the index claiming data
    that was lost.
    """

    def __init__(self, db_path: Path, autocommit: bool = True):
        import sqlite3
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS exact (
                key TEXT PRIMARY KEY, record_id TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS bands (
                band TEXT NOT NULL, sig TEXT NOT NULL, record_id TEXT NOT NULL,
                PRIMARY KEY (band, sig, record_id)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS token_sets (
                record_id TEXT PRIMARY KEY, hashes BLOB NOT NULL
            );
            """
        )
        self._conn.commit()
        self._lock = threading.Lock()
        self._token_cache: OrderedDict[str, array] = OrderedDict()
        self.autocommit = autocommit

    def _written(self) -> None:
        if self.autocommit:
            self._conn.commit()

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def rollback(self) -> None:
        with self._lock:
            self._conn.rollback()
            self._token_cache.clear()

    def seen_exact(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_id FROM exact WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def add_exact(self, key: str, record_id: str) -> None:
        """Buffer an exact-key mapping; call ``commit()`` to persist a batch
        atomically (one fsync per batch instead of one per record).  Within a
        single process the in-memory cache in CleanPipeline catches duplicates
        immediately, so buffering is safe for crash recovery: an uncommitted
        batch is simply reprocessed on resume."""
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO exact(key, record_id) VALUES (?,?)",
                (key, record_id))
            self._written()

    _BUCKET_SCAN = 200      # records read from one bucket
    _MAX_CANDIDATES = 128   # records compared per lookup

    def lookup_bands(self, bands: list[str], kind: str = "") -> list[str]:
        """Candidate near-duplicates, most shared band buckets first.

        A bucket keeps every record that landed in it: a dissimilar record
        that arrived first must not hide a true near-duplicate.  A duplicate
        shares many buckets while unrelated template text shares few, so
        ranking by shared buckets finds it within a bounded number of checks.
        """
        hits: Counter[str] = Counter()
        with self._lock:
            for i, sig in enumerate(bands):
                # (band, sig) leads the primary key: an index seek, not a scan
                hits.update(row[0] for row in self._conn.execute(
                    "SELECT record_id FROM bands WHERE band=? AND sig=?"
                    " LIMIT ?", (f"{kind}{i}", sig, self._BUCKET_SCAN)))
        return [rid for rid, _ in hits.most_common(self._MAX_CANDIDATES)]

    def add_bands(self, bands: list[str], record_id: str,
                  kind: str = "") -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO bands(band, sig, record_id) VALUES (?,?,?)",
                [(f"{kind}{i}", sig, record_id) for i, sig in enumerate(bands)])
            self._written()

    # token arrays of popular candidates are read many times (~500 B each)
    _TOKEN_CACHE = 20_000

    def set_tokens(self, record_id: str, hashes: set[int]) -> None:
        """Store a record's 32-bit token hashes (for exact verification)."""
        stored = array("I", sorted(hashes))
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO token_sets(record_id, hashes)"
                " VALUES (?,?)", (record_id, stored.tobytes()))
            self._remember(record_id, stored)
            self._written()

    def get_tokens(self, record_id: str) -> array | None:
        """The stored token hashes (unique, sorted)."""
        with self._lock:
            stored = self._token_cache.get(record_id)
            if stored is not None:
                self._token_cache.move_to_end(record_id)
                return stored
            row = self._conn.execute(
                "SELECT hashes FROM token_sets WHERE record_id=?",
                (record_id,)).fetchone()
            if not row:
                return None
            stored = array("I")
            stored.frombytes(row[0])
            self._remember(record_id, stored)
            return stored

    def _remember(self, record_id: str, stored: array) -> None:
        self._token_cache[record_id] = stored
        self._token_cache.move_to_end(record_id)
        if len(self._token_cache) > self._TOKEN_CACHE:
            self._token_cache.popitem(last=False)

    def counts(self) -> dict[str, int]:
        with self._lock:
            e = self._conn.execute("SELECT COUNT(*) FROM exact").fetchone()[0]
            b = self._conn.execute(
                "SELECT COUNT(DISTINCT sig) FROM bands").fetchone()[0]
        return {"exact": e, "band_signatures": b}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
