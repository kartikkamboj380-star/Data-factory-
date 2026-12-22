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
from ..licensing import normalize_license
from ..records import Record
from ..util import now_iso
from .html_extract import extract_main_content
from .markup import clean_markdown, looks_like_rst, rst_to_markdown
from .structured_extract import (extract_json_ld, jsonld_to_text,
                                 npm_json_to_fields, pypi_json_to_fields,
                                 looks_like_npm, looks_like_pypi)

log = logging.getLogger("datafactory.normalize")

_FRONT_MATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.S)
_MARKDOWN_TYPES = ("text/markdown", "text/x-markdown")
_RST_TYPES = ("text/x-rst", "text/prs.fallenstein.rst")
_HTML_BODY_RE = re.compile(r"<(p|div|h[1-6]|article|pre)\b", re.I)


def _unix_lines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _squash(text: str) -> str:
    return "".join(re.findall(r"\w+", text.lower()))


def _to_markdown(text: str, ctype: str,
                 labels: dict[str, str] | None = None,
                 substitutions: dict[str, str] | None = None) -> str:
    """Markdown/RST source -> clean markdown (never through the HTML parser)."""
    if ctype.startswith(_RST_TYPES) or looks_like_rst(text):
        text = rst_to_markdown(text, labels, substitutions)
    return clean_markdown(text)


def _host(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1).lower() if m else ""


def _base_record(item: RawItem) -> Record:
    rec = Record(
        source_url=item.url,
        source_provider=item.provider,
        source_host=_host(item.url),
        source_id=str(item.meta.get("source_id", "")),
        license=normalize_license(str(item.meta.get("license", "")))[:200],
        collected_at=str(item.meta.get("collected_at") or now_iso()),
        content_bytes=len(item.body),
        http_status=int(item.meta.get("status", 200)),
        title=str(item.meta.get("title", ""))[:500],
    )
    return rec


_LICENSE_SOURCES = {"github": "repository_license_api",
                    "reference": "curated_source_list",
                    "reference_library": "curated_source_list",
                    "pypi": "package_metadata", "npm": "package_metadata",
                    "huggingface": "dataset_card_metadata",
                    "local": "local_configuration"}


def _license_evidence(item: RawItem) -> dict[str, str]:
    """Where a license statement came from (kept even if unrecognised)."""
    raw = str(item.meta.get("license") or "").strip()
    if not raw:
        return {}
    return {"raw": raw[:200],
            "url": str(item.meta.get("license_url") or item.url),
            "source": _LICENSE_SOURCES.get(item.provider,
                                           "provider_metadata")}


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
    repo_language = str(item.meta.get("language") or "")
    evidence = _license_evidence(item)
    for rec in records:
        if evidence:
            rec.extraction.setdefault("license_evidence", evidence)
        if repo_language:
            # a repository's *programming* language, not the text's language
            rec.extraction.setdefault("repo_language", repo_language)
        out.extend(split_record(rec, max_chunk_chars))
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
        # each part needs its own metadata: cleaning one part must not
        # mark the others
        part = dataclasses.replace(
            rec, text=chunk,
            title=(f"{rec.title} (part {i}/{total})" if total > 1
                   else rec.title),
            fields=dict(rec.fields), checks=dict(rec.checks),
            quality_scores=dict(rec.quality_scores),
            verdict_reasons=list(rec.verdict_reasons),
            verification_evidence=list(rec.verification_evidence))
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

    is_markup = ctype.startswith(_MARKDOWN_TYPES + _RST_TYPES)

    # ------------------------------------------------------------- JSON
    payload: Any = None
    looks_json = not is_markup and body.lstrip()[:1] in (b"{", b"[")
    if "json" in ctype or looks_json:
        try:
            payload = json.loads(body.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            if "json" in ctype:
                return []
            # plain text that merely starts with "[" or "{"
    if payload is not None:
        if isinstance(payload, dict) and (looks_like_pypi(payload)
                                          or looks_like_npm(payload)):
            fields = (pypi_json_to_fields(payload) if looks_like_pypi(payload)
                      else npm_json_to_fields(payload))
            if not fields.get("body"):
                return []
            body = str(fields["body"])
            ctype = str(fields.get("content_type", "")).lower()
            declared_markup = ctype.startswith(_MARKDOWN_TYPES + _RST_TYPES)
            # HTML bodies (some PyPI long descriptions) -> main content.
            # Markdown/RST with embedded HTML must not go this way: the HTML
            # parser loses its structure and code indentation.
            if ctype.startswith("text/html") or (
                    not declared_markup and not ctype.startswith("text/plain")
                    and body.lstrip().startswith("<")
                    and _HTML_BODY_RE.search(body[:3000])):
                extraction = extract_main_content(body, url=item.url)
                if len(extraction.text) > 80:
                    fields["body"] = extraction.text
                    fields["content_type"] = "text/markdown"
            elif declared_markup or not ctype or looks_like_rst(body):
                fields["body"] = _to_markdown(body, ctype)
                fields["content_type"] = "text/markdown"
            rec = _json_api_record(item, fields, topic)
            if len(rec.text) < 80:
                return []
            return [rec]
        # generic JSON: try common shapes
        if isinstance(payload, dict):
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

    # ------------------------------------------------------------- HTML
    if "html" in ctype or (not is_markup and body.lstrip()[:1] == b"<"):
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
    text = _unix_lines(body.decode("utf-8", "replace"))
    text = _FRONT_MATTER_RE.sub("", text, count=1)
    if is_markup:
        text = _to_markdown(text, ctype, item.meta.get("rst_labels"),
                            item.meta.get("rst_substitutions"))
    if len(text.strip()) < 80:
        return []
    rec = _base_record(item)
    rec.text = text.strip()
    if not rec.title:
        heading = re.match(r"#{1,3} +(.+)", rec.text)
        rec.title = heading.group(1).strip()[:500] if heading else ""
    rec.content_type = "markdown" if is_markup \
        or text.lstrip().startswith(("#", "```")) else "text"
    rec.topic = topic
    rec.extracted_at = now_iso()
    rec.extraction = {"extractor": "plaintext",
                      "content_type_header": item.content_type}
    return [rec.finalize()]


def _json_api_record(item: RawItem, fields: dict[str, Any],
                     topic: str) -> Record:
    rec = _base_record(item)
    body_text = _unix_lines(str(fields.get("body") or "")).strip()
    summary = _unix_lines(str(fields.get("summary") or "")).strip()
    # descriptions often open with the summary; say it once
    if summary and _squash(summary) in _squash(body_text[:2000]):
        summary = ""
    rec.text = "\n\n".join(p for p in (summary, body_text) if p)
    rec.title = str(fields.get("title") or rec.title)[:500]
    if fields.get("license") and not rec.license:
        rec.license = normalize_license(str(fields["license"]))[:200]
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
