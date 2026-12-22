"""Hugging Face datasets provider — search, cards AND streaming rows.

Three capabilities, all over documented public HTTP APIs (no heavy
dependencies required):

1. **dataset search**   ``GET https://huggingface.co/api/datasets?search=…``
2. **dataset cards**    ``GET https://huggingface.co/datasets/{id}/raw/main/README.md``
3. **streaming rows**   ``GET https://datasets-server.huggingface.co/rows
                        ?dataset={id}&config={c}&split={s}&offset={n}&length=100``

The rows endpoint is a real incremental stream: each page of ~100 rows is
fetched lazily while the pipeline consumes it, the offset cursor is recorded
for checkpoint/resume, and no full dataset download is required.  Splits and
configs are discovered via ``GET /splits?dataset={id}``.  Gated/private
datasets are skipped unless HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is set and
authorized — 401/403 responses are reported, never retried as crashes.

Notes recorded honestly in the run report:
* streaming rows still transfers data as it is consumed (streaming ≠ zero
  downloading; it avoids full upfront downloads);
* when the datasets-server cannot serve a dataset (private, unsupported
  format), the provider falls back to the dataset card only and records why.

When the optional ``hf`` extra (``datasets`` library) is installed it is NOT
required for this provider — the HTTP path works standalone.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
from collections.abc import AsyncIterator

from ..base import (
    DiscoveryContext,
    RawItem,
    SourceProvider,
    register_provider,
    relevance_score,
    topic_keywords,
)

log = logging.getLogger("datafactory.provider.hf")

API = "https://huggingface.co/api/datasets"
SPLITS_API = "https://datasets-server.huggingface.co/splits"
ROWS_API = "https://datasets-server.huggingface.co/rows"
ROW_PAGE = 100


def _hf_headers() -> dict[str, str]:
    token = (os.environ.get("HF_TOKEN")
             or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "")
    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _license_from_tags(tags: list) -> str:
    for t in tags or []:
        if isinstance(t, str) and t.startswith(("license:", "license_")):
            return t.split(":", 1)[-1]
    return ""


@register_provider("huggingface")
class HuggingFaceProvider(SourceProvider):
    name = "huggingface"
    description = ("Hugging Face open datasets: topic search, dataset cards, "
                   "and STREAMING row access via the datasets-server rows API "
                   "(incremental pages + checkpoint cursors; gated datasets "
                   "require HF_TOKEN)")
    tags = {"datasets", "api", "streaming"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        # base URL overrides (tests/self-hosted mirrors): when a bare base
        # URL is given, the documented default paths are appended.
        global API, SPLITS_API, ROWS_API
        hub = str(opts.get("hub_base_url", "")).rstrip("/")
        if hub and urllib.parse.urlparse(hub).path in ("", "/"):
            hub += "/api/datasets"
            API = hub
        splits = str(opts.get("splits_base_url", "")).rstrip("/")
        if splits and urllib.parse.urlparse(splits).path in ("", "/"):
            splits += "/splits"
            SPLITS_API = splits
        rows = str(opts.get("rows_base_url", "")).rstrip("/")
        if rows and urllib.parse.urlparse(rows).path in ("", "/"):
            rows += "/rows"
            ROWS_API = rows
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        query = opts.get("query") or " ".join(keywords[:3])
        max_results = int(opts.get("max_results", 100))
        stream_rows = bool(opts.get("stream_rows", True))
        rows_per_dataset = int(opts.get("rows_per_dataset", 500))
        cards = bool(opts.get("cards", True))

        url = f"{API}?search={query}&limit={max_results}&full=1"
        res = await ctx.fetcher.fetch(url, headers=_hf_headers(),
                                      check_robots=False)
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

        for ds in datasets[:max_results]:
            if ctx.should_stop():
                return
            ds_id = ds.get("id", "")
            license_field = _license_from_tags(ds.get("tags") or [])
            base_meta = {
                "source_id": ds_id,
                "license": license_field,
                "title": ds_id,
                "downloads": ds.get("downloads", 0),
                "likes": ds.get("likes", 0),
            }
            if stream_rows and rows_per_dataset > 0:
                produced = 0
                async for item in self._stream_dataset_rows(
                        ds_id, ctx, rows_per_dataset, license_field):
                    produced += 1
                    yield item
                if produced:
                    continue          # rows served; card optional
                log.info("hf: no rows streamed for %s; falling back to card",
                         ds_id)
            if cards:
                card = await self._dataset_card(ds_id, ctx, base_meta,
                                                keywords)
                if card is not None:
                    yield card

    # ------------------------------------------------------- streaming rows
    async def _stream_dataset_rows(
            self, ds_id: str, ctx: DiscoveryContext, max_rows: int,
            license_field: str) -> AsyncIterator[RawItem]:
        """Stream rows incrementally with checkpointable offset cursors."""
        splits = await self._first_splits(ds_id, ctx)
        if not splits:
            return
        config, split = splits
        offset = 0
        fetched = 0
        while fetched < max_rows and not ctx.should_stop():
            page = min(ROW_PAGE, max_rows - fetched)
            url = (f"{ROWS_API}?dataset={ds_id}&config={config}"
                   f"&split={split}&offset={offset}&length={page}")
            res = await ctx.fetcher.fetch(url, headers=_hf_headers(),
                                          check_robots=False)
            if res.status in (401, 403):
                log.info("hf: %s gated/unauthorized; skipping rows", ds_id)
                return
            if not res.ok:
                log.info("hf: rows fetch for %s failed (%s); stopping rows",
                         ds_id, res.error or res.status)
                return
            try:
                payload = json.loads(res.body)
            except json.JSONDecodeError:
                return
            rows = payload.get("rows") or []
            if not rows:
                return
            for row in rows:
                row_data = row.get("row") or {}
                text = _row_to_text(row_data)
                if not text:
                    continue
                fetched += 1
                yield RawItem(
                    url=f"https://huggingface.co/datasets/{ds_id}"
                        f"/row/{row.get('row_idx', offset)}",
                    provider=self.name,
                    body=json.dumps({
                        "text": text,
                        "dataset": ds_id,
                        "row_idx": row.get("row_idx", offset),
                    }, ensure_ascii=False).encode("utf-8"),
                    content_type="application/json",
                    meta={
                        "source_id": ds_id,
                        "license": license_field,
                        "title": ds_id,
                        "split": f"{config}/{split}",
                        "row_offset": offset,
                        "streamed": True,
                    },
                )
                if fetched >= max_rows:
                    return
            offset += len(rows)
            if len(rows) < page:
                return                  # exhausted split

    async def _first_splits(self, ds_id: str,
                            ctx: DiscoveryContext) -> tuple[str, str] | None:
        url = f"{SPLITS_API}?dataset={ds_id}"
        res = await ctx.fetcher.fetch(url, headers=_hf_headers(),
                                      check_robots=False)
        if not res.ok:
            return None
        try:
            payload = json.loads(res.body)
        except json.JSONDecodeError:
            return None
        for split_item in payload.get("splits") or []:
            config = split_item.get("config", "")
            split = split_item.get("split", "")
            if config and split:
                return config, split
        return None

    # ------------------------------------------------------- dataset card
    async def _dataset_card(self, ds_id: str, ctx: DiscoveryContext,
                            base_meta: dict, keywords: list[str]
                            ) -> RawItem | None:
        card_url = f"https://huggingface.co/datasets/{ds_id}/raw/main/README.md"
        card = await ctx.fetcher.fetch(card_url, check_robots=False)
        if card.ok and card.body:
            body = card.body
        else:
            body = json.dumps({
                "id": ds_id,
                "description": base_meta.get("description") or "",
                "tags": [],
            }, ensure_ascii=False).encode()
        return RawItem(
            url=f"https://huggingface.co/datasets/{ds_id}",
            provider=self.name, body=body,
            content_type="text/markdown",
            meta={**base_meta,
                  "relevance": relevance_score(ds_id, keywords)},
        )


def _row_to_text(row: dict) -> str:
    """Flatten a dataset row into training text (conservative)."""
    if not isinstance(row, dict):
        return ""
    for key in ("text", "content", "instruction", "question", "answer",
                "response", "body"):
        val = row.get(key)
        if isinstance(val, str) and len(val.strip()) >= 80:
            return val
    # instruction+output pairs
    instr = row.get("instruction") or row.get("question") or ""
    out = row.get("output") or row.get("answer") or row.get("response") or ""
    if isinstance(instr, str) and isinstance(out, str) \
            and len(instr) >= 12 and len(out) >= 40:
        return f"Q: {instr}\n\nA: {out}"
    return ""
