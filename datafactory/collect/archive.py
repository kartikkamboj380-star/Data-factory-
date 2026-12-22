"""Large web-archive support (Common Crawl).

Implements the real CDX Server API (``index.commoncrawl.org``) plus ranged
WARC record downloads from ``data.commoncrawl.org``.  When the environment
cannot reach those hosts the provider degrades gracefully (reported as
'unreachable') instead of failing the job.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger("datafactory.archive")

DEFAULT_CDX_INDEX = "https://index.commoncrawl.org/collinfo.json"


@dataclass
class CrawlSnapshot:
    """One CDX row describing a captured URL."""
    url: str
    timestamp: str
    mime: str
    status: str
    digest: str
    offset: int
    length: int
    filename: str
    collection: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class CommonCrawlClient:
    """Client for CDX index queries and WARC record retrieval."""

    def __init__(self, client: httpx.AsyncClient | None = None,
                 index_url: str = DEFAULT_CDX_INDEX,
                 timeout: float = 30.0):
        self._client = client or httpx.AsyncClient(timeout=timeout,
                                                   follow_redirects=True)
        self._owns = client is None
        self.index_url = index_url
        self._collections: list[dict[str, Any]] | None = None

    async def close(self) -> None:
        if self._owns:
            await self._client.aclose()

    async def collections(self) -> list[dict[str, Any]]:
        """List available CC collections (newest first)."""
        if self._collections is None:
            resp = await self._client.get(self.index_url)
            resp.raise_for_status()
            self._collections = resp.json()
        return self._collections

    async def cdx_query(self, match: str, *, collection: str | None = None,
                        limit: int = 100, from_: str = "",
                        to: str = "", filter_status: str = "200",
                        page: int = 0, pageSize: int = 5) -> list[CrawlSnapshot]:
        """Query the CDX index for URLs matching ``match``.

        ``match`` supports CDX wildcards, e.g. ``example.com/*`` or
        ``*.python.org/docs/*``.
        """
        if collection is None:
            colls = await self.collections()
            if not colls:
                return []
            collection = colls[0]["id"]
        params: dict[str, Any] = {
            "url": match, "output": "json", "limit": limit,
            "page": page, "pageSize": pageSize,
        }
        if filter_status:
            params["filter"] = f"status:{filter_status}"
        if from_:
            params["from"] = from_
        if to:
            params["to"] = to
        endpoint = f"https://index.commoncrawl.org/{collection}-index"
        try:
            resp = await self._client.get(endpoint, params=params)
        except httpx.HTTPError as exc:
            log.debug("CDX query failed: %s", exc)
            return []
        if resp.status_code != 200 or not resp.text.strip():
            return []
        snapshots: list[CrawlSnapshot] = []
        for line in resp.text.splitlines():
            line = line.strip()
            if not line or line.startswith("{") and '"error"' in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                snapshots.append(CrawlSnapshot(
                    url=row["url"], timestamp=row.get("timestamp", ""),
                    mime=row.get("mime", ""), status=row.get("status", ""),
                    digest=row.get("digest", ""),
                    offset=int(row.get("offset", 0)),
                    length=int(row.get("length", 0)),
                    filename=row.get("filename", ""),
                    collection=collection,
                    extra={"warc_type": row.get("warc_type", ""),
                           "mime_detected": row.get("mime-detected", "")},
                ))
            except (KeyError, ValueError):
                continue
        return snapshots

    async def fetch_record(self, snap: CrawlSnapshot,
                           max_bytes: int = 5 * 1024 * 1024) -> bytes | None:
        """Download one WARC record via a byte-range GET and unwrap gzip."""
        if not snap.filename or snap.length <= 0:
            return None
        url = f"https://data.commoncrawl.org/{snap.filename}"
        start = snap.offset
        end = snap.offset + snap.length - 1
        headers = {"Range": f"bytes={start}-{end}"}
        try:
            resp = await self._client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            log.debug("WARC range fetch failed: %s", exc)
            return None
        if resp.status_code not in (200, 206):
            return None
        data = resp.content
        try:
            data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
        except (OSError, EOFError):
            pass  # already plain
        return _warc_payload(data)[:max_bytes]

    async def fetch_matching(self, match: str, *, limit: int = 50,
                             collection: str | None = None
                             ) -> list[tuple[CrawlSnapshot, bytes]]:
        """Convenience: query CDX then download the payloads."""
        snaps = await self.cdx_query(match, collection=collection, limit=limit)
        out: list[tuple[CrawlSnapshot, bytes]] = []
        for snap in snaps:
            payload = await self.fetch_record(snap)
            if payload:
                out.append((snap, payload))
        return out


def _warc_payload(record: bytes) -> bytes:
    """Strip WARC/HTTP headers from a decompressed WARC record."""
    sep = b"\r\n\r\n"
    idx = record.find(sep)
    if idx == -1:
        return record
    body = record[idx + len(sep):]
    # Some records are HTTP responses: strip their headers too.
    if body.startswith(b"HTTP/"):
        idx2 = body.find(sep)
        if idx2 != -1:
            body = body[idx2 + len(sep):]
    # Trailing WARC record terminator
    end = body.rfind(b"\r\n\r\n")
    if end != -1 and len(body) - end <= 6:
        body = body[:end]
    return body


def iter_warc_records(data: bytes) -> Iterator[bytes]:
    """Yield individual WARC records from a (concatenated) buffer."""
    marker = b"WARC/"
    pos = 0
    while True:
        start = data.find(marker, pos)
        if start == -1:
            return
        nxt = data.find(marker, start + 5)
        chunk = data[start:nxt] if nxt != -1 else data[start:]
        yield chunk
        pos = nxt if nxt != -1 else len(data)
