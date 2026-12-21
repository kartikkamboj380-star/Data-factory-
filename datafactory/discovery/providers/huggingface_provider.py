"""Hugging Face datasets provider — cards AND actual dataset rows (spec §3).

Uses the public HF API:
  * dataset search    GET {endpoint}/api/datasets?search=...
  * dataset card      GET {endpoint}/datasets/{id}/raw/main/README.md
  * dataset info      GET {endpoint}/api/datasets/{id}   (files, license,
                      gating flag)
  * actual data files GET {endpoint}/datasets/{id}/resolve/main/{path}
                      (JSON / JSONL / CSV / Parquet / text — streamed with
                      a byte cap, parsed row-by-row with row limits)

Provenance: every row records dataset id, file, row index and per-file row
counts (meta -> record extraction -> audit sidecar), plus license.

Access rules (spec §3): public datasets only; gated datasets are skipped
with a clear reason unless a token is supplied via the environment
(``token_env``, default ``HF_TOKEN``) — never through source code or chat.
If the host is unreachable the provider logs and yields nothing; the run
continues with other providers.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, topic_keywords)

log = logging.getLogger("datafactory.provider.hf")

DEFAULT_ENDPOINT = "https://huggingface.co"
ROW_EXTENSIONS = (".jsonl", ".ndjson", ".json", ".csv", ".parquet",
                  ".txt", ".text", ".md")
_FILE_PRIORITY = {".parquet": 0, ".csv": 1, ".jsonl": 2, ".ndjson": 2,
                  ".json": 3, ".txt": 4, ".text": 4, ".md": 5}
_SKIP_NAME_PARTS = ("readme", "license", "modelcard", "model-card")


# ------------------------------------------------------------ row parsing
def pick_row_files(siblings: list[Any], max_files: int = 2,
                   extensions: tuple[str, ...] = ROW_EXTENSIONS) -> list[str]:
    """Choose downloadable data files (spec §3): real rows, not cards."""
    found: list[str] = []
    for s in siblings:
        name = ""
        if isinstance(s, dict):
            name = str(s.get("rfilename") or s.get("path") or "")
        elif isinstance(s, str):
            name = s
        low = name.lower()
        if not name or any(x in low for x in _SKIP_NAME_PARTS):
            continue
        if not low.endswith(extensions):
            continue
        found.append(name)
    found.sort(key=lambda n: _FILE_PRIORITY.get(Path(n).suffix.lower(), 9))
    return found[:max_files]


def parse_rows(filename: str, data: bytes, max_rows: int) -> list[dict]:
    """Parse a dataset file into row dicts — bounded by ``max_rows``.

    Supports JSON, JSONL, CSV, Parquet (pyarrow when installed) and plain
    text (paragraph split).  Never raises; a bad file yields [].
    """
    ext = Path(filename).suffix.lower()
    rows: list[dict] = []
    try:
        if ext in (".jsonl", ".ndjson"):
            for line in data.decode("utf-8", "replace").splitlines():
                if len(rows) >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
        elif ext == ".json":
            payload = json.loads(data.decode("utf-8", "replace"))
            if isinstance(payload, dict):
                for key in ("data", "rows", "examples", "train"):
                    if isinstance(payload.get(key), list):
                        payload = payload[key]
                        break
                else:
                    payload = [payload]
            if isinstance(payload, dict):
                payload = [payload]
            rows = [r for r in payload[:max_rows] if isinstance(r, dict)]
        elif ext == ".csv":
            reader = csv.DictReader(
                io.StringIO(data.decode("utf-8", "replace")))
            for i, r in enumerate(reader):
                if i >= max_rows:
                    break
                rows.append({k: v for k, v in r.items() if k is not None})
        elif ext == ".parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
                table = pq.read_table(pa.BufferReader(data))
                rows = [r for r in table.to_pylist()[:max_rows]
                        if isinstance(r, dict)]
            except ImportError:  # pragma: no cover
                log.info("pyarrow unavailable; skipping parquet file %s",
                         filename)
                return []
        elif ext in (".txt", ".text", ".md"):
            text = data.decode("utf-8", "replace")
            paras = [p.strip() for p in re.split(r"\n\s*\n", text)
                     if len(p.strip()) > 60]
            rows = [{"text": p} for p in paras[:max_rows]]
    except Exception as exc:  # noqa: BLE001 - one bad file must not kill a run
        log.debug("row parse failed for %s: %s", filename, exc)
        return []
    return rows[:max_rows]


def _scalar(value: Any, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False)[:limit]
    except (TypeError, ValueError):  # pragma: no cover
        return str(value)[:limit]


_Q_KEYS = ("question", "query", "prompt")
_A_KEYS = ("answer", "response", "completion", "output", "solution")


def row_to_text(row: dict) -> tuple[str, str, str]:
    """Convert one dataset row to (text, question, title).

    Genuine question/answer shaped rows become QA records (question kept
    for the task schema); everything else becomes labelled key/value text.
    Nothing is invented — only the row's own values are used.
    """
    lower = {str(k).lower(): k for k in row}
    qk = next((lower[k] for k in _Q_KEYS if k in lower), None)
    ak = next((lower[k] for k in _A_KEYS if k in lower), None)
    if qk is not None and ak is not None:
        question = _scalar(row[qk], 600)
        answer = _scalar(row[ak])
        if question and answer:
            return answer, question, question[:300]
    parts: list[str] = []
    for k, v in row.items():
        s = _scalar(v)
        if s:
            parts.append(f"{k}: {s[:4000]}")
    text = "\n".join(parts).strip()
    title = ""
    for v in row.values():
        if isinstance(v, str) and v.strip():
            title = v.strip()[:300]
            break
    return text, "", title


# --------------------------------------------------------------- provider
@register_provider("huggingface")
class HuggingFaceProvider(SourceProvider):
    name = "huggingface"
    description = ("Hugging Face open datasets: search, README cards, "
                   "license metadata AND actual dataset rows "
                   "(JSON/JSONL/CSV/Parquet/text)")
    tags = {"datasets", "api", "rows"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        query = opts.get("query") or " ".join(keywords[:3])
        max_results = int(opts.get("max_results", 100))
        concurrency = int(opts.get("concurrency", 4))
        endpoint = str(opts.get("endpoint") or DEFAULT_ENDPOINT).rstrip("/")
        want_rows = bool(opts.get("rows", True))

        url = f"{endpoint}/api/datasets?search={quote(str(query))}" \
              f"&limit={max_results}&full=1"
        res = await ctx.fetcher.fetch(url, check_robots=False,
                                      headers=self._auth_headers(opts))
        if not res.ok:
            log.info("huggingface search unreachable/failed: %s",
                     res.error or res.status)
            return
        try:
            datasets = json.loads(res.body)
        except json.JSONDecodeError:
            return
        if not isinstance(datasets, list):
            return
        log.info("huggingface: %d datasets matched", len(datasets))
        sem = asyncio.Semaphore(concurrency)

        async def one(ds: dict) -> list[RawItem]:
            async with sem:
                if ctx.should_stop():
                    return []
                ds_id = str(ds.get("id", ""))
                if not ds_id:
                    return []
                license_field = self._license_of(ds)
                items: list[RawItem] = []
                card = await self._fetch_card(ctx, ds_id, endpoint, opts)
                items.append(self._card_item(ds_id, ds, card, license_field,
                                             endpoint))
                if want_rows and not ctx.should_stop():
                    rows_items = await self._fetch_rows(
                        ctx, ds_id, license_field, endpoint, opts)
                    items.extend(rows_items)
                    if rows_items:
                        log.info("huggingface %s: %d row items",
                                 ds_id, len(rows_items))
                return items

        tasks = [asyncio.create_task(one(d)) for d in datasets[:max_results]]
        try:
            for coro in asyncio.as_completed(tasks):
                batch = await coro
                for item in batch:
                    if item is not None:
                        yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _auth_headers(opts: dict) -> dict[str, str]:
        """Credential ONLY from the runtime environment (spec §3) —
        never from source code or chat."""
        env_name = str(opts.get("token_env") or "HF_TOKEN")
        token = os.environ.get(env_name, "") if env_name else ""
        return {"Authorization": f"Bearer {token}"} if token else {}

    @staticmethod
    def _license_of(ds: dict) -> str:
        for t in ds.get("tags") or []:
            if isinstance(t, str) and t.startswith(("license:", "license_")):
                return t.split(":", 1)[-1]
        card_data = ds.get("cardData") or {}
        if isinstance(card_data, dict) and card_data.get("license"):
            return str(card_data["license"])
        return ""

    async def _fetch_card(self, ctx: DiscoveryContext, ds_id: str,
                          endpoint: str, opts: dict) -> bytes | None:
        card_url = f"{endpoint}/datasets/{ds_id}/raw/main/README.md"
        card = await ctx.fetcher.fetch(card_url, check_robots=False,
                                       headers=self._auth_headers(opts))
        return card.body if card.ok and card.body else None

    @staticmethod
    def _card_item(ds_id: str, ds: dict, card: bytes | None,
                   license_field: str, endpoint: str) -> RawItem:
        if card:
            body = card
        else:
            body = json.dumps({
                "id": ds_id,
                "description": ds.get("description") or "",
                "tags": ds.get("tags") or [],
            }, ensure_ascii=False).encode()
        return RawItem(
            url=f"{endpoint}/datasets/{ds_id}",
            provider="huggingface", body=body,
            content_type="text/markdown",
            meta={"source_id": ds_id, "license": license_field,
                  "title": ds_id, "downloads": ds.get("downloads", 0),
                  "kind": "dataset_card"},
        )

    async def _fetch_rows(self, ctx: DiscoveryContext, ds_id: str,
                          license_field: str, endpoint: str,
                          opts: dict) -> list[RawItem]:
        """Download actual dataset files and emit one item per row."""
        max_files = int(opts.get("max_files_per_dataset", 2))
        max_rows = int(opts.get("max_rows_per_file", 50))
        max_file_bytes = int(opts.get("max_file_bytes", 8 * 1024 * 1024))
        headers = self._auth_headers(opts)

        info_url = f"{endpoint}/api/datasets/{quote(ds_id, safe='/')}"
        info_res = await ctx.fetcher.fetch(info_url, check_robots=False,
                                           headers=headers)
        if not info_res.ok:
            reason = ("gated_or_unauthorized" if info_res.status in (401, 403)
                      else f"info_http_{info_res.status or 'unreachable'}")
            log.info("huggingface %s: skipping rows (%s)", ds_id, reason)
            return []
        try:
            info = json.loads(info_res.body)
        except json.JSONDecodeError:
            return []
        if info.get("gated") and not headers:
            # Never bypass access control (spec §3): skip with a reason.
            log.info("huggingface %s: gated dataset, no credentials — "
                     "skipping rows", ds_id)
            return []
        if not license_field:
            license_field = self._license_of(
                {"cardData": info.get("cardData") or {}})

        files = pick_row_files(info.get("siblings") or [], max_files)
        if not files:
            log.info("huggingface %s: no downloadable data files", ds_id)
            return []

        parsed: list[tuple[str, list[dict]]] = []
        row_counts: dict[str, int] = {}
        for path in files:
            if ctx.should_stop():
                break
            file_url = (f"{endpoint}/datasets/{ds_id}/resolve/main/"
                        f"{quote(path)}")
            fres = await ctx.fetcher.fetch(file_url, check_robots=False,
                                           headers=headers,
                                           max_bytes=max_file_bytes)
            if not fres.ok:
                log.info("huggingface %s: file %s failed (%s)",
                         ds_id, path, fres.error or fres.status)
                continue
            rows = parse_rows(path, fres.body, max_rows)
            if rows:
                parsed.append((path, rows))
                row_counts[path] = len(rows)
        if not parsed:
            return []

        items: list[RawItem] = []
        for path, rows in parsed:
            for i, row in enumerate(rows):
                if ctx.should_stop():
                    return items
                text, question, title = row_to_text(row)
                if len(text.strip()) < 80:
                    continue      # below the pipeline's minimum (spec §5)
                items.append(RawItem(
                    url=(f"{endpoint}/datasets/{ds_id}/resolve/main/"
                         f"{quote(path)}#row{i}"),
                    provider=self.name,
                    body=text.encode("utf-8"),
                    content_type="qa" if question else "text/plain",
                    meta={
                        "source_id": f"{ds_id}:{path}:{i}",
                        "license": license_field,
                        "title": title or ds_id,
                        "question": question,
                        "kind": "dataset_row",
                        "hf": {
                            "dataset": ds_id,
                            "file": path,
                            "row": i,
                            "file_rows": row_counts.get(path, 0),
                            "row_counts": dict(row_counts),
                        },
                    },
                ))
        return items
