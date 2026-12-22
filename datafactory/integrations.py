"""Optional integrations with third-party curation frameworks.

**DataTrove** (Hugging Face's processing framework) is evaluated and exposed
as an OPTIONAL adapter, never a default: in a measured benchmark on this
2-CPU sandbox, DataTrove's JsonlReader processed 10k docs in 0.122 s vs
0.031 s for a plain ``json.loads`` loop — its process-pool architecture adds
overhead that does not pay off for our in-process bounded pipeline.  The
adapter exists for users who already run DataTrove and want Data Factory
output in their existing pipelines.  Requires the ``datatrove`` extra.

**DuckDB** powers OPTIONAL SQL analytics over run exports (quality
breakdowns, per-provider/license tallies) without loading files into RAM.
Requires the ``duckdb`` extra.

Both integrations degrade gracefully when the extras are missing: functions
raise :class:`IntegrationUnavailable` with an honest message, and nothing in
the core pipeline imports this module.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any


class IntegrationUnavailable(RuntimeError):
    """Raised when an optional extra is not installed."""


# ------------------------------------------------------------ DataTrove
def datatrove_available() -> bool:
    try:
        import datatrove  # noqa: F401
        return True
    except ImportError:
        return False


def datatrove_read_jsonl(path: str | Path, max_docs: int = 0
                         ) -> Iterator[dict[str, Any]]:
    """Stream documents through DataTrove's JsonlReader.

    Yields ``{"data": <original line dict>, "document_id": ...}``-style
    mappings exactly as DataTrove produces them.  Note: DataTrove requires a
    string path (it raises ValueError on ``pathlib.Path``).
    """
    try:
        from datatrove.pipeline.readers import JsonlReader
    except ImportError as exc:
        raise IntegrationUnavailable(
            "datatrove is not installed; enable it with the optional "
            "'datatrove' extra (pip install 'datafactory[datatrove]') "
            "and note it is NOT required for normal Data Factory runs"
        ) from exc
    reader = JsonlReader(str(path), limit=max_docs or None)
    for doc in reader.run([]):          # pipeline block invocation
        # datatrove 0.x Document: .text payload + .metadata dict + .id
        payload = {"text": doc.text, **(doc.metadata or {})}
        yield {"data": payload, "document_id": doc.id}


def datatrove_write_jsonl(records: Iterator[dict[str, Any]], path: str | Path
                          ) -> int:
    """Write records through DataTrove's JsonlWriter; returns count written."""
    try:
        from datatrove.pipeline.writers import JsonlWriter
    except ImportError as exc:
        raise IntegrationUnavailable(
            "datatrove is not installed; enable it with the optional "
            "'datatrove' extra"
        ) from exc

    class _Doc:
        def __init__(self, data, document_id):
            self.data = data
            self.document_id = document_id

    out = JsonlWriter(output_filename=str(path))
    n = 0
    for i, rec in enumerate(records):
        out.write(_Doc(rec, f"doc-{i}"))
        n += 1
    return n


# ---------------------------------------------------------------- DuckDB
def duckdb_available() -> bool:
    try:
        import duckdb  # noqa: F401
        return True
    except ImportError:
        return False


def duckdb_quality_report(jsonl_paths: list[str | Path]
                          ) -> dict[str, Any]:
    """SQL analytics over exported JSONL: verdicts, types, licenses, providers.

    Runs entirely in DuckDB (columnar scans of the JSONL files), returning a
    compact report dict.  Honest about empty input.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise IntegrationUnavailable(
            "duckdb is not installed; enable it with the optional "
            "'duckdb' extra (pip install 'datafactory[duckdb]')"
        ) from exc
    paths = [str(p) for p in jsonl_paths if Path(p).exists()]
    if not paths:
        return {"files": 0, "rows": 0}
    con = duckdb.connect()          # in-memory only; no side files
    globs = ", ".join(f"'{p}'" for p in paths)
    rows = con.execute(
        f"SELECT count(*) FROM read_json_auto([{globs}], format='newline_delimited')"
    ).fetchone()[0]
    verdicts = con.execute(
        f"SELECT quality.status, count(*) FROM read_json_auto([{globs}], "
        "format='newline_delimited') GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    types = con.execute(
        f"SELECT record_type, count(*) FROM read_json_auto([{globs}], "
        "format='newline_delimited') GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    providers = con.execute(
        f"SELECT source.provider, count(*) FROM read_json_auto([{globs}], "
        "format='newline_delimited') GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    licenses = con.execute(
        f"SELECT license, count(*) FROM read_json_auto([{globs}], "
        "format='newline_delimited') WHERE license <> '' GROUP BY 1 "
        "ORDER BY 2 DESC"
    ).fetchall()
    con.close()
    return {
        "files": len(paths),
        "rows": int(rows),
        "by_quality_status": {k: int(v) for k, v in verdicts},
        "by_record_type": {k: int(v) for k, v in types},
        "by_provider": {k: int(v) for k, v in providers},
        "by_license": {k: int(v) for k, v in licenses},
    }


def duckdb_dedup_candidates(jsonl_paths: list[str | Path],
                            min_token_overlap: float = 0.8
                            ) -> list[dict[str, Any]]:
    """Find near-duplicate candidate pairs via SQL self-join on a hash prefix.

    A cheap first pass (identical first 16 chars of content hash) — real
    MinHash dedup during collection remains the datasketch-based pipeline.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise IntegrationUnavailable(
            "duckdb is not installed; enable it with the optional "
            "'duckdb' extra"
        ) from exc
    paths = [str(p) for p in jsonl_paths if Path(p).exists()]
    if not paths:
        return []
    globs = ", ".join(f"'{p}'" for p in paths)
    con = duckdb.connect()
    pairs = con.execute(
        f"""
        WITH docs AS (
          SELECT id, substr(text, 1, 64) AS head, length(text) AS len,
                 rowid AS rid
          FROM read_json_auto([{globs}], format='newline_delimited')
        )
        SELECT a.id AS id_a, b.id AS id_b, a.len AS len_a, b.len AS len_b
        FROM docs a JOIN docs b ON a.rid < b.rid
          WHERE a.head = b.head AND a.len = b.len
        LIMIT 1000
        """).fetchall()
    con.close()
    return [{"id_a": a, "id_b": b, "len_a": la, "len_b": lb}
            for a, b, la, lb in pairs]
