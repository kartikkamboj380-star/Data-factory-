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

from ..discovery.reference_sources import CURATED_PROVIDERS
from ..records import Record

SPLITS = ("train", "validation", "test")


def project_name(source_id: str) -> str:
    """``owner/My_Tool`` and ``my-tool`` name the same project."""
    return source_id.rstrip("/").rsplit("/", 1)[-1].lower().replace("_", "-")


def group_key(rec: Record) -> str:
    if rec.source_id and rec.source_provider not in CURATED_PROVIDERS:
        return project_name(rec.source_id)
    url = rec.source_url.split("#", 1)[0].split("?", 1)[0]
    return url.lower() or rec.id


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
