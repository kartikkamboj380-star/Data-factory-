"""Structured-data extraction: JSON-LD, OpenGraph and provider JSON APIs."""

from __future__ import annotations

import json
import logging
from typing import Any

from bs4 import BeautifulSoup

log = logging.getLogger("datafactory.structured")


def extract_json_ld(html: str) -> list[dict[str, Any]]:
    """Pull JSON-LD objects out of an HTML document (best effort)."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, Any]] = []
    for tag in soup.find_all("script", type="application/ld+json"):
        raw = tag.string or tag.get_text() or ""
        raw = raw.strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict):
                out.append(item)
    return out


def jsonld_to_text(obj: dict[str, Any]) -> str:
    """Flatten a JSON-LD object into readable text (articleBody etc.)."""
    parts: list[str] = []
    for key in ("headline", "name", "articleBody", "text", "description",
                "abstract", "about"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    if isinstance(obj.get("author"), dict):
        author = obj["author"].get("name")
        if author:
            parts.append(f"Author: {author}")
    return "\n\n".join(parts)


# --------------------------------------------------------------- JSON APIs
def pypi_json_to_fields(payload: dict[str, Any]) -> dict[str, Any]:
    # full PyPI API nests everything under "info"; the provider's slim
    # payload is flat — support both shapes
    info = payload.get("info") if isinstance(payload.get("info"), dict) \
        else payload
    return {
        "title": info.get("name") or "",
        "summary": info.get("summary") or "",
        "body": info.get("description") or "",
        "content_type": (info.get("description_content_type") or "").split(";")[0],
        "license": info.get("license") or "",
        "keywords": _as_list(info.get("keywords")),
        "url": info.get("home_page") or "",
        "extra": {"version": info.get("version") or "",
                  "requires_python": info.get("requires_python") or "",
                  "author": info.get("author") or "",
                  "project_urls": info.get("project_urls") or {}},
    }


def npm_json_to_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": payload.get("name") or "",
        "summary": payload.get("description") or "",
        "body": payload.get("readme") or "",
        "content_type": "text/markdown",
        "license": payload.get("license") or "",
        "keywords": _as_list(payload.get("keywords")),
        "url": (payload.get("links") or {}).get("homepage")
        or (payload.get("links") or {}).get("repository") or "",
        "extra": {"versions": payload.get("versions") or [],
                  "date": payload.get("date") or "",
                  "relevance": payload.get("_relevance", 0.0)},
    }


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [t.strip() for t in value.replace(",", " ").split() if t.strip()]
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


def looks_like_pypi(payload: dict[str, Any]) -> bool:
    """Full PyPI JSON API (``info`` key) or the provider's slim shape."""
    if "info" in payload and isinstance(payload.get("info"), dict) \
            and "description" in (payload.get("info") or {}):
        return True
    # slim shape produced by the pypi provider
    return ("description_content_type" in payload
            or "project_urls" in payload
            or "requires_python" in payload) and "name" in payload


def looks_like_npm(payload: dict[str, Any]) -> bool:
    return ("readme" in payload
            or ("versions" in payload and "name" in payload
                and "description" in payload))
