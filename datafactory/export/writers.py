"""Dataset writers: sharded JSONL / JSON / CSV / TXT / Parquet + HF layout.

All writers stream record-by-record; memory use is O(one record), so any
target size works on a RAM-constrained box.  Parquet support degrades
gracefully when pyarrow is not installed.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Iterator

from ..formats import TASK_COLUMNS, clean_view, provenance_view
from ..records import Record

log = logging.getLogger("datafactory.export")

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PARQUET = True
except ImportError:  # pragma: no cover
    HAS_PARQUET = False


class ShardWriter:
    """Base class: rotates output files at ``shard_bytes``."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 suffix: str, task_format: str = "auto",
                 inline_provenance: bool = False):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.basename = basename
        self.shard_bytes = max(1, shard_bytes)
        self.suffix = suffix
        self.task_format = task_format        # spec §6 task schema selector
        self.inline_provenance = inline_provenance  # legacy merged view
        self._index = 0
        self._fh: Any = None
        self._bytes = 0
        self._records = 0
        self.files: list[dict[str, Any]] = []

    # ----------------------------------------------------------- internals
    def _path(self, i: int) -> Path:
        return self.out_dir / f"{self.basename}-{i:05d}{self.suffix}"

    def _open(self) -> None:
        if self._fh:
            self._close_current()
        path = self._path(self._index)
        self._fh = self._open_fh(path)
        self._bytes = path.stat().st_size if path.exists() else 0
        self.files.append({"path": str(path), "records": 0, "bytes": 0})

    def _open_fh(self, path: Path):
        raise NotImplementedError

    def _close_current(self) -> None:
        if self._fh is not None:
            self._close_fh(self._fh)
            self._fh = None

    def _close_fh(self, fh: Any) -> None:
        raise NotImplementedError

    def _maybe_rotate(self, incoming: int) -> None:
        if self._fh is None:
            self._open()
        elif self._bytes + incoming > self.shard_bytes:
            self._index += 1
            self._open()

    def _record_written(self, n_bytes: int) -> None:
        self._bytes += n_bytes
        self._records += 1
        if self.files:
            self.files[-1]["records"] += 1
            self.files[-1]["bytes"] = self._bytes

    # -------------------------------------------------------------- public
    def write(self, record: Record) -> int:
        raise NotImplementedError

    def close(self) -> list[dict[str, Any]]:
        if self._fh is not None:
            self._close_current()
        # refresh final byte counts from disk
        for f in self.files:
            p = Path(f["path"])
            if p.exists():
                f["bytes"] = p.stat().st_size
        return self.files

    @property
    def records_written(self) -> int:
        return self._records

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _public_fields(rec: Record, task_format: str = "auto",
                   inline_provenance: bool = False) -> dict[str, Any]:
    """Clean model-facing task view (spec §4/§6).

    Default layout carries ONLY task-schema fields; crawler annotations
    live in the separate provenance sidecar.  ``inline_provenance=True``
    restores the legacy merged layout for old consumers.
    """
    return clean_view(rec, fmt=task_format, inline_provenance=inline_provenance)


class JsonlWriter(ShardWriter):
    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 task_format: str = "auto",
                 inline_provenance: bool = False):
        super().__init__(out_dir, basename, shard_bytes, ".jsonl",
                         task_format=task_format,
                         inline_provenance=inline_provenance)

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8")

    def _close_fh(self, fh: Any) -> None:
        fh.close()

    def write(self, record: Record) -> int:
        line = json.dumps(_public_fields(record, self.task_format,
                                         self.inline_provenance),
                          ensure_ascii=False, separators=(",", ":")) + "\n"
        data = line.encode("utf-8")
        self._maybe_rotate(len(data))
        self._fh.write(line)
        self._record_written(len(data))
        return len(data)


class ProvenanceWriter(ShardWriter):
    """Sidecar audit view (spec §4): URL/license/hash/verdict per record."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int):
        super().__init__(out_dir, basename, shard_bytes, ".jsonl")

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8")

    def _close_fh(self, fh: Any) -> None:
        fh.close()

    def write(self, record: Record) -> int:
        line = json.dumps(provenance_view(record), ensure_ascii=False,
                          separators=(",", ":")) + "\n"
        data = line.encode("utf-8")
        self._maybe_rotate(len(data))
        self._fh.write(line)
        self._record_written(len(data))
        return len(data)


class JsonWriter(ShardWriter):
    """One JSON array per shard (still bounded by shard size)."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 task_format: str = "auto",
                 inline_provenance: bool = False):
        super().__init__(out_dir, basename, shard_bytes, ".json",
                         task_format=task_format,
                         inline_provenance=inline_provenance)
        self._first = True

    def _open_fh(self, path: Path):
        fh = open(path, "a", encoding="utf-8")
        if path.stat().st_size == 0:
            fh.write("[\n")
        self._first = True
        return fh

    def _close_fh(self, fh: Any) -> None:
        fh.write("\n]\n")
        fh.close()

    def write(self, record: Record) -> int:
        body = "  " + json.dumps(_public_fields(record, self.task_format,
                                                self.inline_provenance),
                                 ensure_ascii=False)
        data = body.encode("utf-8")
        self._maybe_rotate(len(data) + 3)
        chunk = body if self._first else ",\n" + body
        self._first = False
        self._fh.write(chunk)
        self._record_written(len(data))
        return len(data)


class CsvWriter(ShardWriter):
    # Union of all task-schema columns (+ id join key): records only fill
    # the columns of their own schema; provenance lives in the sidecar.
    COLUMNS = list(TASK_COLUMNS)

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 task_format: str = "auto",
                 inline_provenance: bool = False):
        super().__init__(out_dir, basename, shard_bytes, ".csv",
                         task_format=task_format,
                         inline_provenance=inline_provenance)
        self._csv: Any = None

    def _open_fh(self, path: Path):
        fh = open(path, "a", newline="", encoding="utf-8")
        need_header = path.stat().st_size == 0
        self._csv = csv.writer(fh)
        if need_header:
            self._csv.writerow(self.COLUMNS)
        return fh

    def _close_fh(self, fh: Any) -> None:
        fh.close()
        self._csv = None

    def write(self, record: Record) -> int:
        import io as _io
        d = _public_fields(record, self.task_format, self.inline_provenance)
        row = [d.get(c, "") for c in self.COLUMNS]
        row = [json.dumps(v, ensure_ascii=False) if isinstance(
            v, (list, dict)) else v for v in row]
        buf = _io.StringIO()
        csv.writer(buf).writerow(row)
        data = buf.getvalue().encode("utf-8")
        self._maybe_rotate(len(data))
        self._csv.writerow(row)
        self._record_written(len(data))
        return len(data)


class TxtWriter(ShardWriter):
    """Plain text: clean content only — no crawler annotations (spec §4)."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 task_format: str = "auto",
                 inline_provenance: bool = False):
        super().__init__(out_dir, basename, shard_bytes, ".txt",
                         task_format=task_format,
                         inline_provenance=inline_provenance)

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8")

    def _close_fh(self, fh: Any) -> None:
        fh.close()

    def write(self, record: Record) -> int:
        d = _public_fields(record, self.task_format, self.inline_provenance)
        title = str(d.get("title") or d.get("prompt") or "").strip()
        content = (d.get("content") or d.get("code")
                   or d.get("answer") or d.get("output") or record.text)
        head = f"{title}\n\n" if title else ""
        block = f"\n\n{'=' * 70}\n{head}{content}\n"
        data = block.encode("utf-8")
        self._maybe_rotate(len(data))
        self._fh.write(block)
        self._record_written(len(data))
        return len(data)


class ParquetWriter(ShardWriter):
    """Row-grouped parquet writer (buffered in small batches)."""

    FIELDS = list(TASK_COLUMNS)     # union of task schemas (spec §6)

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 batch_rows: int = 5000, task_format: str = "auto",
                 inline_provenance: bool = False):
        super().__init__(out_dir, basename, shard_bytes, ".parquet",
                         task_format=task_format,
                         inline_provenance=inline_provenance)
        if not HAS_PARQUET:
            raise RuntimeError("pyarrow is not installed; parquet export "
                               "requires the 'parquet' extra")
        self.batch_rows = batch_rows
        self._buffer: list[dict[str, Any]] = []
        self._writer: Any = None
        self._schema: Any = None

    def _open_fh(self, path: Path):
        # parquet manages its own file object
        self._writer = pq.ParquetWriter(str(path), self._initial_schema(),
                                        compression="zstd")
        self._buffer = []
        return self._writer

    def _initial_schema(self):
        if self._schema is None:
            self._schema = pa.schema([
                pa.field(name, pa.string()) for name in self.FIELDS])
        return self._schema

    def _close_fh(self, fh: Any) -> None:
        self._flush()
        fh.close()
        self._writer = None

    def _flush(self) -> None:
        if self._writer is None or not self._buffer:
            return
        cols = {name: [row.get(name, "") or "" for row in self._buffer]
                for name in self.FIELDS}
        table = pa.table(cols, schema=self._initial_schema())
        self._writer.write_table(table)
        self._buffer = []

    def write(self, record: Record) -> int:
        d = _public_fields(record, self.task_format, self.inline_provenance)
        row = {k: ("" if d.get(k) is None else
                   (json.dumps(d.get(k), ensure_ascii=False)
                    if isinstance(d.get(k), (list, dict)) else str(d.get(k))))
               for k in self.FIELDS}
        size = len(json.dumps(row, ensure_ascii=False).encode())
        # rotate by buffered bytes
        if self._bytes + size > self.shard_bytes and (
                self._fh is not None or self._buffer):
            self._index += 1
            self._open()
        self._maybe_rotate(size)
        self._buffer.append(row)
        if len(self._buffer) >= self.batch_rows:
            self._flush()
        self._record_written(size)
        return size


_WRITERS = {
    "jsonl": JsonlWriter,
    "json": JsonWriter,
    "csv": CsvWriter,
    "txt": TxtWriter,
    "parquet": ParquetWriter,
}


def make_writer(fmt: str, out_dir: Path, basename: str, shard_bytes: int,
                task_format: str = "auto",
                inline_provenance: bool = False) -> ShardWriter:
    fmt = fmt.lower()
    if fmt not in _WRITERS:
        raise ValueError(f"unsupported export format {fmt!r}; "
                         f"choose from {sorted(_WRITERS)}")
    cls = _WRITERS[fmt]
    if cls is ParquetWriter:
        return cls(out_dir, basename, shard_bytes,
                   task_format=task_format,
                   inline_provenance=inline_provenance)
    return cls(out_dir, basename, shard_bytes,
               task_format=task_format, inline_provenance=inline_provenance)


def export_records(records: Iterator[Record], out_dir: Path,
                   formats: list[str], shard_bytes: int,
                   basename: str = "data", task_format: str = "auto",
                   inline_provenance: bool = False) -> dict[str, Any]:
    """Write a stream of records into all requested formats."""
    writers = [make_writer(f, out_dir, basename, shard_bytes,
                           task_format=task_format,
                           inline_provenance=inline_provenance)
               for f in formats]
    count = 0
    try:
        for rec in records:
            for w in writers:
                w.write(rec)
            count += 1
    finally:
        files: dict[str, list] = {}
        for w, f in zip(writers, formats):
            files[f] = w.close()
    return {"records": count, "files": files}
