"""Deterministic, leakage-free train/validation/test assignment.

Records are grouped by their source project before splitting: all chunks of
one repository or package (and same-named mirrors such as a GitHub repository
and its PyPI package) land in the same split.  Curated reference collections
are grouped per document instead: one large manual would otherwise put most
of a dataset into whichever split it hashes to.  Duplicates were already removed
dataset-wide, so they cannot straddle splits either.  The assignment depends
only on the group key and the seed, so it is stable across runs and resumes.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterable

from ..discovery.reference_sources import CURATED_PROVIDERS
from ..records import Record

SPLITS = ("train", "validation", "test")


def project_name(source_id: str) -> str:
    """``owner/My_Tool`` and ``my-tool`` name the same project."""
    return source_id.rstrip("/").rsplit("/", 1)[-1].lower().replace("_", "-")


# public suffixes that must not be split at the last dot
_PUBLIC_2LD = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "co.in", "com.br",
    "co.jp", "com.cn", "co.za", "com.mx", "org.in", "net.in", "com.sg",
})


def registrable_host(url: str) -> str:
    """Registrable domain of a URL (last 2-3 host labels)."""
    from urllib.parse import urlparse
    host = (urlparse(url or "").netloc or "").lower().removeprefix("www.")
    if not host:
        return ""
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if ".".join(parts[-2:]) in _PUBLIC_2LD and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def group_key(rec: Record) -> str:
    """The unit that must never straddle train / validation / test.

    1. curated reference collections group per document, so one large manual
       cannot dominate whichever split it hashes to;
    2. a named source project/repository (``owner/repo``, ``pkg``) keeps every
       chunk of one project in one split;
    3. otherwise the **registrable domain** of the source URL - grouping by
       full URL made every crawled page its own group, so one site could and
       did appear in both train and test;
    4. finally the record id.
    """
    if rec.source_provider in CURATED_PROVIDERS:
        url = rec.source_url.split("#", 1)[0].split("?", 1)[0]
        return f"doc:{url.lower()}" if url else rec.id
    if rec.source_id:
        return project_name(rec.source_id)
    host = registrable_host(rec.source_url)
    if host:
        return f"domain:{host}"
    return rec.id


def split_for(rec: Record, ratios: list[float], seed: int = 0) -> str:
    """Which split ``rec`` belongs to, given (train, validation, test)."""
    digest = hashlib.sha256(f"{seed}:{group_key(rec)}".encode()).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    bound = 0.0
    total = sum(ratios) or 1.0
    for name, ratio in zip(SPLITS, ratios):
        bound += ratio / total
        if position < bound:
            return name
    return SPLITS[0]


def assignment(rows: Iterable[dict]) -> dict[str, set[str]]:
    """group_key -> the set of splits it appears in, from joinable rows."""
    out: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group, split = row.get("group_key") or "", row.get("split") or ""
        if group and split:
            out[group].add(split)
    return dict(out)


def split_leakage(rows: Iterable[dict]) -> dict[str, object]:
    """Prove no source group appears in more than one split.

    ``leak_free: true`` requires an empty ``leaked_groups``; anything else is
    a defect to fix, not a number to publish.
    """
    groups = assignment(rows)
    leaked = {g: sorted(sp) for g, sp in sorted(groups.items())
              if len(sp) > 1}
    return {
        "groups": len(groups),
        "groups_per_split": {sp: sum(1 for v in groups.values() if sp in v)
                             for sp in SPLITS},
        "leaked_group_count": len(leaked),
        "leaked_groups": dict(list(leaked.items())[:50]),
        "leak_free": not leaked,
        "grouping": "curated=per document; named source=project; "
                    "otherwise registrable domain",
    }
