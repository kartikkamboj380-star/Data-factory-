"""Turn raw payloads (HTML / markdown / JSON APIs) into normalized Records.

This is the boundary between collection and everything downstream: after
this function each record has clean text, a title, provenance metadata and
extraction details — ready for cleaning and verification.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..discovery.base import RawItem
from ..records import Record
from ..util import now_iso
from .html_extract import extract_main_content
from .structured_extract import (extract_json_ld, jsonld_to_text,
                                 npm_json_to_fields, pypi_json_to_fields,
                                 looks_like_npm, looks_like_pypi)

log = logging.getLogger("datafactory.normalize")

_FRONT_MATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.S)


def _host(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1).lower() if m else ""


def _base_record(item: RawItem) -> Record:
    rec = Record(
        source_url=item.url,
        source_provider=item.provider,
        source_host=_host(item.url),
        source_id=str(item.meta.get("source_id", "")),
        license=str(item.meta.get("license", "")),
        collected_at=str(item.meta.get("collected_at") or now_iso()),
        content_bytes=len(item.body),
        http_status=int(item.meta.get("status", 200)),
        title=str(item.meta.get("title", ""))[:500],
    )
    return rec


def extract_records_from_raw(item: RawItem, topic: str = "",
                             max_chunk_chars: int = 180_000) -> list[Record]:
    """Dispatch by content type / payload shape. Never raises.

    Records longer than ``max_chunk_chars`` are split at paragraph
    boundaries into multiple records (same provenance, part-numbered
    titles) instead of being rejected downstream as 'too_long'.
    """
    try:
        records = _extract(item, topic)
    except Exception as exc:  # noqa: BLE001 - one bad payload must not kill a run
        log.debug("extraction failed for %s: %s", item.url, exc)
        rec = _base_record(item)
        rec.verdict = "INVALID"
        rec.verdict_reasons.append(f"extraction_error:{type(exc).__name__}")
        return [rec]
    out: list[Record] = []
    for rec in records:
        # carry provider metadata (dataset config/split/file/row counts,
        # package ids, ...) into every record for the audit trail (spec §3/§4)
        if item.meta:
            rec.extraction.setdefault("provider_meta", _trim_meta(item.meta))
        out.extend(split_record(rec, max_chunk_chars))
    return out


def _trim_meta(meta: dict[str, Any], max_keys: int = 30,
               max_len: int = 400) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, (k, v) in enumerate(meta.items()):
        if i >= max_keys:
            break
        out[str(k)[:100]] = v if isinstance(v, (int, float, bool)) \
            else str(v)[:max_len]
    return out


def split_record(rec: Record, max_chars: int) -> list[Record]:
    """Split an oversized record at paragraph boundaries."""
    text = rec.text or ""
    if len(text) <= max_chars:
        return [rec]
    import dataclasses
    chunks: list[str] = []
    current = ""
    for para in text.split("\n\n"):
        if len(current) + len(para) + 2 > max_chars and current:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
        # pathological single paragraph longer than the limit
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars:]
    if current.strip():
        chunks.append(current)
    out = []
    total = len(chunks)
    for i, chunk in enumerate(chunks, 1):
        part = dataclasses.replace(
            rec, text=chunk,
            title=(f"{rec.title} (part {i}/{total})" if total > 1
                   else rec.title))
        part.id = ""          # recompute: chunk content differs
        part.finalize()
        part.extraction = {**rec.extraction, "chunk": i, "chunks": total}
        out.append(part)
    return out


def _extract(item: RawItem, topic: str) -> list[Record]:
    body = item.body
    ctype = (item.content_type or "").lower()
    if not body:
        return []

    # ------------------------------------------------------------- JSON
    if "json" in ctype or body.lstrip()[:1] in (b"{", b"["):
        payload = None
        try:
            payload = json.loads(body.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            if "json" in ctype:
                return []          # declared JSON that is broken
            # plain text that merely starts with a brace -> fall through
        if payload is None:
            pass                  # handle as HTML / plain text below
        elif isinstance(payload, dict) and (looks_like_pypi(payload)
                                            or looks_like_npm(payload)):
            fields = (pypi_json_to_fields(payload) if looks_like_pypi(payload)
                      else npm_json_to_fields(payload))
            if not fields.get("body"):
                return []
            # HTML bodies (common in PyPI long descriptions) -> main content
            body = str(fields["body"])
            ctype = str(fields.get("content_type", ""))
            if ctype.startswith("text/html") or re.search(
                    r"<(p|div|h[1-6]|article|pre)\b", body[:3000], re.I):
                extraction = extract_main_content(body, url=item.url)
                if len(extraction.text) > 80:
                    fields["body"] = extraction.text
                    fields["content_type"] = "text/markdown"
            rec = _json_api_record(item, fields, topic)
            if len(rec.text) < 80:
                return []
            return [rec]
        elif isinstance(payload, dict):
            # generic JSON: try common shapes
            text = (payload.get("text") or payload.get("content")
                    or payload.get("body") or payload.get("readme") or "")
            if isinstance(text, str) and len(text) > 100:
                rec = _base_record(item)
                rec.text = text
                rec.title = rec.title or str(payload.get("title")
                                             or payload.get("name") or "")[:500]
                rec.content_type = "markdown" if payload.get("readme") else "text"
                rec.topic = topic
                rec.extracted_at = now_iso()
                rec.extraction = {"extractor": "json-fields"}
                return [rec.finalize()]
            return []
        elif payload is not None:
            return []              # real JSON without a usable shape

    # ------------------------------------------------------------- HTML
    if "html" in ctype or body.lstrip()[:1] == b"<":
        html = body.decode("utf-8", "replace")
        extraction = extract_main_content(html, url=item.url)
        records: list[Record] = []
        text = extraction.text
        # JSON-LD article bodies add useful structured content
        for obj in extract_json_ld(html):
            ld_text = jsonld_to_text(obj)
            if ld_text and len(ld_text) > 100 and ld_text not in text:
                if len(ld_text) > len(text):
                    text = ld_text
        if len(text) < 80:
            return []
        rec = _base_record(item)
        rec.text = text
        rec.title = (rec.title or extraction.title)[:500]
        rec.content_type = "markdown" if "```" in text else "text"
        rec.topic = topic
        rec.language = _guess_language(item)
        rec.extracted_at = now_iso()
        rec.extraction = {
            **extraction.meta,
            "word_count": extraction.word_count,
            "code_blocks": extraction.code_blocks,
            "description": extraction.description[:500],
        }
        records.append(rec.finalize())
        return records

    # ------------------------------------------------- plain text / markdown
    text = body.decode("utf-8", "replace")
    text = _FRONT_MATTER_RE.sub("", text, count=1)
    if len(text.strip()) < 80:
        return []
    rec = _base_record(item)
    rec.text = text.strip()
    if item.content_type in ("qa", "code"):
        # structured row (HF dataset row) or a raw source file (spec §3/§6)
        rec.content_type = item.content_type
    else:
        rec.content_type = "markdown" if ctype in ("text/markdown",
                                                   "text/x-markdown") \
            or text.lstrip().startswith(("#", "```")) else "text"
    rec.topic = topic
    rec.extracted_at = now_iso()
    rec.extraction = {"extractor": "plaintext",
                      "content_type_header": item.content_type}
    return [rec.finalize()]


def _json_api_record(item: RawItem, fields: dict[str, Any],
                     topic: str) -> Record:
    rec = _base_record(item)
    body_text = str(fields.get("body") or "")
    parts = []
    if fields.get("summary"):
        parts.append(str(fields["summary"]).strip())
    if body_text:
        parts.append(body_text.strip())
    rec.text = "\n\n".join(p for p in parts if p)
    rec.title = str(fields.get("title") or rec.title)[:500]
    if fields.get("license") and not rec.license:
        rec.license = str(fields["license"])[:200]
    rec.content_type = ("markdown"
                        if str(fields.get("content_type", "")).startswith(
                            ("text/markdown", "text/x-markdown"))
                        or rec.text.lstrip().startswith("#") else "text")
    rec.topic = topic
    rec.extracted_at = now_iso()
    keywords = fields.get("keywords") or []
    rec.extraction = {
        "extractor": "json-api",
        "keywords": keywords[:20],
        "url": fields.get("url", ""),
        **({"extra": fields.get("extra", {})} if fields.get("extra") else {}),
    }
    return rec.finalize()


def _guess_language(item: RawItem) -> str:
    meta = item.meta or {}
    lang = meta.get("language")
    if isinstance(lang, str) and lang:
        return lang.lower()
    return "en"
