"""Dataset writers: sharded JSONL / JSON / CSV / TXT / Parquet + HF layout.

All writers stream record-by-record; memory use is O(one record), so any
target size works on a RAM-constrained box.  ``cost()`` returns the exact
number of bytes a record would add (file framing included), which is how the
export keeps the target size as a hard upper bound.  Parquet support degrades
gracefully when pyarrow is not installed.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..records import Record
from ..schemas import (dataset_view, export_view, source_view,
                       to_chat_messages, to_instruction_io)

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
                 suffix: str, adapter: str = ""):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.basename = basename
        self.shard_bytes = max(1, shard_bytes)
        self.suffix = suffix
        self.adapter = adapter
        self._index = 0
        self._fh: Any = None
        self._bytes = 0
        self._records = 0
        self.files: list[dict[str, Any]] = []
        self._pending: tuple[Record, Any, int] | None = None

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
        fh.close()

    def _starts_file(self, incoming: int) -> bool:
        return self._fh is None or self._bytes + incoming > self.shard_bytes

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

    # ----------------------------------------------------- per-format hooks
    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[Any, int]:
        """(payload, its size in bytes) for one record."""
        raise NotImplementedError

    def _framing(self, new_file: bool) -> int:
        """Bytes written around a record (separators, headers, brackets)."""
        return 0

    def _emit(self, payload: Any, new_file: bool) -> None:
        self._fh.write(payload)

    def _prepared(self, record: Record,
                  view: dict[str, Any] | None) -> tuple[Any, int] | None:
        if self._pending is None or self._pending[0] is not record:
            if view is None:
                view = _public_fields(record, self.adapter)
                if view is None:
                    return None
            payload, size = self._serialize(record, view)
            self._pending = (record, payload, size)
        return self._pending[1], self._pending[2]

    # -------------------------------------------------------------- public
    def size_of(self, record: Record,
                view: dict[str, Any] | None = None) -> int:
        """Bytes ``record`` takes inside a file (0 if it cannot be written)."""
        prepared = self._prepared(record, view)
        self._pending = None
        return prepared[1] + self._framing(False) if prepared else 0

    def file_overhead(self) -> int:
        """Bytes one file adds beyond its records (header, brackets)."""
        return max(0, self._framing(True) - self._framing(False))

    def cost(self, record: Record,
             view: dict[str, Any] | None = None) -> int:
        """Bytes the output grows by if ``record`` is written now."""
        prepared = self._prepared(record, view)
        if prepared is None:
            return 0
        return prepared[1] + self._framing(self._starts_file(prepared[1]))

    def write(self, record: Record,
              view: dict[str, Any] | None = None) -> int:
        """Append ``record``; returns the bytes added.

        ``view`` is its already-built export view.  Records the adapter cannot
        represent are skipped (returns 0).
        """
        prepared = self._prepared(record, view)
        self._pending = None
        if prepared is None:
            return 0
        payload, size = prepared
        new_file = self._starts_file(size)
        total = size + self._framing(new_file)
        self._maybe_rotate(size)
        self._emit(payload, new_file)
        self._record_written(total)
        return total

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

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _public_fields(rec: Record,
                   adapter: str = "") -> dict[str, Any] | None:
    """Export schema: canonical v3 CLEAN dataset row (content + structured
    fields + task labels, **no provenance**), or a fine-tuning adapter view.
    None when the adapter cannot represent the record: one file never mixes
    schemas.  Provenance is written separately by :class:`SourceJsonlWriter`.
    """
    if adapter == "chat":
        return to_chat_messages(rec)
    if adapter == "instruction_io":
        return to_instruction_io(rec)
    if adapter:
        raise ValueError(f"unknown adapter format {adapter!r}; "
                         "choose 'chat' or 'instruction_io'")
    return dataset_view(rec)


_ADAPTER_COLUMNS = {"chat": ["messages", "meta"],
                    "instruction_io": ["instruction", "input", "output",
                                       "meta"]}


def json_line(view: dict[str, Any]) -> str:
    return json.dumps(view, ensure_ascii=False, separators=(",", ":")) + "\n"


class JsonlWriter(ShardWriter):
    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 adapter: str = ""):
        super().__init__(out_dir, basename, shard_bytes, ".jsonl",
                         adapter=adapter)

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8", newline="")

    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[str, int]:
        line = json_line(view)
        return line, len(line.encode("utf-8"))


class SourceJsonlWriter(JsonlWriter):
    """Provenance sidecar writer (``source.jsonl``).

    One row per exported dataset record, keyed by the same stable ``id``;
    carries provider/URL/license/retrieval/quality blocks that were removed
    from the clean dataset rows.  Never counted against the dataset byte
    budget — it is bookkeeping, not training content.
    """

    def __init__(self, out_dir: Path, shard_bytes: int):
        super().__init__(out_dir, "source", shard_bytes)

    def _prepared(self, record: Record,
                  view: dict[str, Any] | None) -> tuple[Any, int] | None:
        if self._pending is None or self._pending[0] is not record:
            payload, size = self._serialize(record, source_view(record))
            self._pending = (record, payload, size)
        return self._pending[1], self._pending[2]


class JsonWriter(ShardWriter):
    """One JSON array per shard (still bounded by shard size)."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 adapter: str = ""):
        super().__init__(out_dir, basename, shard_bytes, ".json",
                         adapter=adapter)

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8", newline="")

    def _close_fh(self, fh: Any) -> None:
        fh.write("\n]\n")
        fh.close()

    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[str, int]:
        body = "  " + json.dumps(view, ensure_ascii=False)
        return body, len(body.encode("utf-8"))

    def _framing(self, new_file: bool) -> int:
        return 5 if new_file else 2          # "[\n" + "\n]\n", or ",\n"

    def _emit(self, payload: str, new_file: bool) -> None:
        self._fh.write(("[\n" if new_file else ",\n") + payload)


class CsvWriter(ShardWriter):
    # v0.6: clean dataset columns only — provenance joined back via ``id``
    COLUMNS = ["id", "record_type", "title", "text", "content_type",
               "language", "topic", "subtopic", "difficulty", "region",
               "origin", "created_at"]

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 adapter: str = ""):
        super().__init__(out_dir, basename, shard_bytes, ".csv",
                         adapter=adapter)
        self.columns = _ADAPTER_COLUMNS.get(adapter, self.COLUMNS)

    def _open_fh(self, path: Path):
        return open(path, "a", newline="", encoding="utf-8")

    @staticmethod
    def _row(values: list[Any]) -> str:
        buf = io.StringIO()
        csv.writer(buf).writerow(values)
        return buf.getvalue()

    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[str, int]:
        row = [view.get(c, "") for c in self.columns]
        line = self._row([json.dumps(v, ensure_ascii=False)
                          if isinstance(v, (list, dict)) else v for v in row])
        return line, len(line.encode("utf-8"))

    def _framing(self, new_file: bool) -> int:
        return len(self._row(self.columns).encode()) if new_file else 0

    def _emit(self, payload: str, new_file: bool) -> None:
        if new_file:
            self._fh.write(self._row(self.columns))
        self._fh.write(payload)


class TxtWriter(ShardWriter):
    """Plain text: one document per shard separated by a record marker."""

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 adapter: str = ""):
        super().__init__(out_dir, basename, shard_bytes, ".txt",
                         adapter=adapter)

    def _open_fh(self, path: Path):
        return open(path, "a", encoding="utf-8", newline="")

    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[str, int]:
        # v0.6: the ID marker stays so records can be joined back to
        # source.jsonl; SOURCE/LICENSE/VERDICT lines moved to the sidecar
        block = (f"\n\n{'=' * 70}\nID: {record.id}\n{'=' * 70}\n"
                 f"{record.text}\n")
        return block, len(block.encode("utf-8"))


class ParquetWriter(ShardWriter):
    """Row-grouped parquet writer (buffered in small batches).

    Parquet is compressed, so ``cost()`` is the uncompressed size: an upper
    bound, which keeps the target size a hard cap.
    """

    # v0.6: clean dataset columns only — provenance joined back via ``id``
    FIELDS = ["id", "record_type", "schema_version", "text", "title",
              "prompt", "content", "fields", "topic", "subtopic", "language",
              "difficulty", "region", "content_type", "origin", "created_at"]

    def __init__(self, out_dir: Path, basename: str, shard_bytes: int,
                 batch_rows: int = 5000, adapter: str = ""):
        super().__init__(out_dir, basename, shard_bytes, ".parquet",
                         adapter=adapter)
        if not HAS_PARQUET:
            raise RuntimeError("pyarrow is not installed; parquet export "
                               "requires the 'parquet' extra")
        self.columns = _ADAPTER_COLUMNS.get(adapter, self.FIELDS)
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
                pa.field(name, pa.string()) for name in self.columns])
        return self._schema

    def _close_fh(self, fh: Any) -> None:
        self._flush()
        fh.close()
        self._writer = None

    def _flush(self) -> None:
        if self._writer is None or not self._buffer:
            return
        cols = {name: [row.get(name, "") or "" for row in self._buffer]
                for name in self.columns}
        table = pa.table(cols, schema=self._initial_schema())
        self._writer.write_table(table)
        self._buffer = []

    def _serialize(self, record: Record,
                   view: dict[str, Any]) -> tuple[dict[str, str], int]:
        d = dict(view)
        row = {k: ("" if d.get(k) is None else
                   (json.dumps(d.get(k), ensure_ascii=False)
                    if isinstance(d.get(k), (list, dict)) else str(d.get(k))))
               for k in self.columns}
        return row, len(json.dumps(row, ensure_ascii=False).encode())

    def _emit(self, payload: dict[str, str], new_file: bool) -> None:
        self._buffer.append(payload)
        if len(self._buffer) >= self.batch_rows:
            self._flush()


_WRITERS = {
    "jsonl": JsonlWriter,
    "json": JsonWriter,
    "csv": CsvWriter,
    "txt": TxtWriter,
    "parquet": ParquetWriter,
}


def make_writer(fmt: str, out_dir: Path, basename: str,
                shard_bytes: int, adapter: str = "") -> ShardWriter:
    fmt = fmt.lower()
    if fmt not in _WRITERS:
        raise ValueError(f"unsupported export format {fmt!r}; "
                         f"choose from {sorted(_WRITERS)}")
    return _WRITERS[fmt](out_dir, basename, shard_bytes, adapter=adapter)


def export_records(records: Iterator[Record], out_dir: Path,
                   formats: list[str], shard_bytes: int,
                   basename: str = "data",
                   write_source: bool = True) -> dict[str, Any]:
    """Write a stream of records into all requested formats.

    ``write_source`` (default True) also writes ``source.jsonl``, the
    provenance sidecar keyed by record id — the separation contract of the
    v0.6 export layout.
    """
    writers = [make_writer(f, out_dir, basename, shard_bytes)
               for f in formats]
    source_writer = SourceJsonlWriter(out_dir, shard_bytes) \
        if write_source else None
    count = 0
    try:
        for rec in records:
            view = _public_fields(rec)
            if view is None:
                continue
            for w in writers:
                w.write(rec, view)
            if source_writer is not None:
                source_writer.write(rec)
            count += 1
    finally:
        files: dict[str, list] = {}
        for w, f in zip(writers, formats):
            files[f] = w.close()
        if source_writer is not None:
            files["source"] = source_writer.close()
    return {"records": count, "files": files}
