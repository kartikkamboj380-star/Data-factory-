"""Local files provider: collect from user-provided paths (offline source).

Accepts ``paths`` (list of files or directories, recursive) with include/
exclude globs.  Supports:

* plain text/markdown/rst/html/source-code files (suffix-detected)
* structured record files: **JSONL**, **JSON** (list or single object),
  **CSV** (longest text-like column becomes the record text), and
  **Parquet** when the optional ``pyarrow`` extra is installed
  (row-group streaming, bounded memory)

Local provenance is kept separate from web sources via the ``local``
provider id and ``file://`` URLs.  No network access happens here.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
from pathlib import Path
from typing import AsyncIterator

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider)

log = logging.getLogger("datafactory.provider.local")

_TEXT_SUFFIXES = {".md", ".rst", ".txt", ".html", ".htm", ".json", ".yaml",
                  ".yml", ".py", ".js", ".ts", ".java", ".cs", ".cpp", ".c",
                  ".h", ".go", ".rs", ".rb", ".sql", ".ipynb"}
_JSONL_SUFFIXES = {".jsonl", ".ndjson"}
_CSV_SUFFIXES = {".csv", ".tsv"}
_PARQUET_SUFFIXES = {".parquet"}
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_RECORDS_PER_FILE = 200_000
MIN_TEXT_LEN = 40


@register_provider("local")
class LocalFilesProvider(SourceProvider):
    name = "local"
    description = ("local files/directories (option paths=[...]): reads "
                   "user-provided text, JSONL, JSON, CSV and Parquet files "
                   "offline; honors include/exclude globs; never touches "
                   "the network")
    tags = {"files", "offline", "structured"}
    requires_network = False

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        raw_paths = opts.get("paths") or []
        if isinstance(raw_paths, str):
            raw_paths = [raw_paths]
        include = [str(g) for g in (opts.get("include") or [])]
        exclude = [str(g) for g in (opts.get("exclude") or [])]
        max_files = int(opts.get("max_files", 50000))
        default_license = str(opts.get("license", ""))
        text_key = str(opts.get("text_field", ""))

        files: list[Path] = []
        for raw in raw_paths:
            p = Path(raw).expanduser()
            if p.is_dir():
                for root, _dirs, names in os.walk(p):
                    for n in sorted(names):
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
            suffix = path.suffix.lower()
            if exclude and any(fnmatch.fnmatch(path.name, g) for g in exclude):
                continue
            if include and not any(fnmatch.fnmatch(path.name, g)
                                   for g in include):
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue

            if suffix in _JSONL_SUFFIXES:
                gen = self._iter_jsonl(path, text_key)
            elif suffix == ".json":
                gen = self._iter_json(path, text_key)
            elif suffix in _CSV_SUFFIXES:
                gen = self._iter_csv(path, text_key)
            elif suffix in _PARQUET_SUFFIXES:
                gen = self._iter_parquet(path, text_key)
            elif suffix in _TEXT_SUFFIXES:
                gen = self._iter_text(path)
            else:
                continue
            produced += 1
            async for item in gen:
                if ctx.should_stop():
                    return
                item.meta.setdefault("license", default_license)
                yield item

    # ------------------------------------------------------------ helpers
    def _base_meta(self, path: Path, idx: int, fmt: str) -> dict:
        return {
            "source_id": str(path),
            "title": f"{path.stem}#{idx}" if idx else path.stem[:200],
            "path": str(path),
            "format": fmt,
        }

    @staticmethod
    def _uri(path: Path, fragment: str = "") -> str:
        return path.resolve().as_uri() + fragment

    async def _iter_text(self, path: Path) -> AsyncIterator[RawItem]:
        suffix = path.suffix.lower()
        try:
            body = path.read_bytes()
        except OSError as exc:
            log.debug("local: cannot read %s: %s", path, exc)
            return
        if not body.strip():
            return
        ctype = ("text/html" if suffix in (".html", ".htm")
                 else "text/markdown" if suffix in (".md", ".rst")
                 else "text/plain")
        yield RawItem(url=self._uri(path), provider=self.name, body=body,
                      content_type=ctype,
                      meta=self._base_meta(path, 0, ctype.split("/")[-1]))

    def _extract_text(self, obj, text_key: str) -> str:
        """Pull training text from a structured record (conservative)."""
        if isinstance(obj, str):
            return obj if len(obj) >= MIN_TEXT_LEN else ""
        if not isinstance(obj, dict):
            return ""
        if text_key:
            val = obj.get(text_key)
            if isinstance(val, str) and len(val) >= MIN_TEXT_LEN:
                return val
            instr = obj.get("instruction") or obj.get("question") or ""
            out = obj.get("output") or obj.get("answer") or ""
            if isinstance(instr, str) and isinstance(out, str) and out:
                return f"Q: {instr}\n\nA: {out}" if instr else out
            return ""
        # instruction+output pairs carry more information than the bare
        # answer alone, so they win when both are present
        instr = obj.get("instruction") or obj.get("question") or ""
        out = obj.get("output") or obj.get("answer") or ""
        if isinstance(instr, str) and isinstance(out, str) \
                and instr.strip() and out.strip():
            return f"Q: {instr}\n\nA: {out}"
        for key in ("text", "content", "body", "answer", "output",
                    "response", "completion"):
            val = obj.get(key)
            if isinstance(val, str) and len(val) >= MIN_TEXT_LEN:
                return val
        return ""

    async def _iter_jsonl(self, path: Path, text_key: str
                          ) -> AsyncIterator[RawItem]:
        n = 0
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if n >= MAX_RECORDS_PER_FILE:
                        return
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = self._extract_text(obj, text_key)
                    if not text:
                        continue
                    n += 1
                    yield RawItem(
                        url=self._uri(path, f"#line/{n}"),
                        provider=self.name,
                        body=json.dumps({"text": text}, ensure_ascii=False)
                        .encode("utf-8"),
                        content_type="application/json",
                        meta=self._base_meta(path, n, "jsonl"))
        except OSError as exc:
            log.debug("local: jsonl read failed %s: %s", path, exc)

    async def _iter_json(self, path: Path, text_key: str
                         ) -> AsyncIterator[RawItem]:
        try:
            payload = json.loads(path.read_bytes().decode("utf-8",
                                                          "replace"))
        except (json.JSONDecodeError, OSError):
            return
        records: list = payload if isinstance(payload, list) else [payload]
        n = 0
        for obj in records:
            if n >= MAX_RECORDS_PER_FILE:
                return
            text = self._extract_text(obj, text_key)
            if not text:
                continue
            n += 1
            yield RawItem(
                url=self._uri(path, f"#item/{n}"),
                provider=self.name,
                body=json.dumps({"text": text}, ensure_ascii=False)
                .encode("utf-8"),
                content_type="application/json",
                meta=self._base_meta(path, n, "json"))

    def _csv_text_column(self, header: list[str], sample_rows: list[list]
                         ) -> int:
        """Pick the column with the most long-text values (heuristic)."""
        if text_idx := next((i for i, h in enumerate(header)
                             if h.lower() in ("text", "content", "body",
                                              "answer", "response")), None):
            return text_idx
        best_idx, best_score = 0, -1.0
        for i in range(len(header)):
            long_vals = sum(1 for row in sample_rows
                            if i < len(row) and len(row[i]) >= MIN_TEXT_LEN)
            score = long_vals / max(1, len(sample_rows))
            if score > best_score:
                best_idx, best_score = i, score
        return best_idx

    async def _iter_csv(self, path: Path, text_key: str
                        ) -> AsyncIterator[RawItem]:
        import csv as _csv
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        try:
            with open(path, "r", encoding="utf-8", errors="replace",
                      newline="") as fh:
                reader = _csv.reader(fh, delimiter=delimiter)
                header = next(reader, None)
                if not header:
                    return
                sample = [row for _, row in zip(range(50), reader)]
                idx = self._csv_text_column(header, sample)
                rows_iter = iter(sample + list(reader))
                n = 0
                for row in rows_iter:
                    if n >= MAX_RECORDS_PER_FILE:
                        return
                    if idx < len(row):
                        text = (row[idx] or "").strip()
                        if len(text) >= MIN_TEXT_LEN:
                            n += 1
                            yield RawItem(
                                url=self._uri(path, f"#row/{n}"),
                                provider=self.name,
                                body=json.dumps({"text": text},
                                                ensure_ascii=False)
                                .encode("utf-8"),
                                content_type="application/json",
                                meta=self._base_meta(path, n, "csv"))
        except (OSError, _csv.Error) as exc:
            log.debug("local: csv read failed %s: %s", path, exc)

    async def _iter_parquet(self, path: Path, text_key: str
                            ) -> AsyncIterator[RawItem]:
        """Row-group streaming via the optional pyarrow extra."""
        try:
            import pyarrow.parquet as pq
        except ImportError:
            log.warning("local: parquet file %s skipped (pyarrow not "
                        "installed; enable the 'parquet' extra)", path)
            return
        try:
            pf = pq.ParquetFile(str(path))
            columns = pf.schema_arrow.names
            text_col = text_key if text_key in columns else next(
                (c for c in ("text", "content", "body", "answer", "output")
                 if c in columns), None)
            n = 0
            for batch in pf.iter_batches(batch_size=1000):
                if n >= MAX_RECORDS_PER_FILE:
                    return
                if batch.num_rows == 0:
                    continue
                if text_col and text_col in batch.schema.names:
                    col = batch.column(text_col)
                    for i in range(batch.num_rows):
                        if n >= MAX_RECORDS_PER_FILE:
                            return
                        val = col[i].as_py()
                        if isinstance(val, str) and len(val) >= MIN_TEXT_LEN:
                            n += 1
                            yield RawItem(
                                url=self._uri(path, f"#row/{n}"),
                                provider=self.name,
                                body=json.dumps({"text": val},
                                                ensure_ascii=False)
                                .encode("utf-8"),
                                content_type="application/json",
                                meta=self._base_meta(path, n, "parquet"))
                else:
                    for i in range(batch.num_rows):
                        row = {c: batch.column(c)[i].as_py()
                               for c in batch.schema.names}
                        text = self._extract_text(row, text_key)
                        if text:
                            n += 1
                            yield RawItem(
                                url=self._uri(path, f"#row/{n}"),
                                provider=self.name,
                                body=json.dumps({"text": text},
                                                ensure_ascii=False)
                                .encode("utf-8"),
                                content_type="application/json",
                                meta=self._base_meta(path, n, "parquet"))
        except Exception as exc:  # noqa: BLE001 - corrupted parquet degrades
            log.debug("local: parquet read failed %s: %s", path, exc)
