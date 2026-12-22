"""Duplicate detection: exact hashing + MinHash LSH near-duplicates.

Incremental and disk-backed: signatures live in sqlite (DedupIndex), so the
memory footprint is O(records currently in flight), never O(dataset).
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Collection

_WORD_RE = re.compile(r"[a-z0-9+#]+", re.IGNORECASE)


def normalize_for_dedup(text: str) -> str:
    """Aggressive-but-safe normalization for exact-duplicate matching."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_key(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8",
                                                           "replace")).hexdigest()


def tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def jaccard(a: set, b: Collection, threshold: float | None = None) -> float:
    """``b`` may be any collection of distinct items (e.g. a stored array).

    With ``threshold``, pairs whose size ratio already proves a lower
    Jaccard bound below it short-circuit to 0.0 without the intersection:
    ``|A&B| <= min(|A|,|B|)`` and ``|AuB| >= max(|A|,|B|)``, so
    ``J < min/max`` whenever the sizes are too far apart.  Exactness is
    preserved -- a skipped pair can never reach the threshold.
    """
    if not a or not b:
        return 0.0
    la, lb = len(a), len(b)
    if threshold is not None and (la < lb and la < threshold * lb
                                  or lb < la and lb < threshold * la):
        return 0.0
    inter = len(a.intersection(b))
    return inter / (la + lb - inter)


_EMPTY = 1 << 32          # above every 32-bit hash value


class MinHasher:
    """MinHash signatures over word tokens with banded LSH lookup.

    One-permutation hashing with "optimal densification" (Shrivastava, ICML
    2017): one hash per token picks a bin and a value, each bin keeps its
    minimum, and an empty bin borrows from the first non-empty bin of a fixed
    pseudo-random order.  It estimates similarity like ``num_perm``
    independent permutations at about a tenth of the cost.

    * signature slots are grouped into ``bands`` bands
    * band signatures are stored in sqlite, a bucket keeping every record;
      candidates sharing the most bands are confirmed with the *exact*
      Jaccard similarity of the token sets, so estimation noise can never
      delete a record
    """

    # bounds the per-token cache (~200 bytes per entry, ~20 MB when full)
    _CACHE_CAP = 100_000

    def __init__(self, num_perm: int = 128, bands: int = 16):
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        # fixed seed: a resumed run reproduces identical signatures
        rng = random.Random(0x5EED)
        self._probes = [rng.sample(range(num_perm), num_perm)
                        for _ in range(num_perm)]
        self._cache: dict[str, tuple[int, int]] = {}

    def _token_entry(self, token: str) -> tuple[int, int]:
        """(32-bit token hash, bin) from independent halves of one digest."""
        entry = self._cache.get(token)
        if entry is None:
            digest = hashlib.md5(token.encode()).digest()
            entry = (int.from_bytes(digest[:4], "big"),
                     int.from_bytes(digest[4:8], "big") % self.num_perm)
            if len(self._cache) < self._CACHE_CAP:
                self._cache[token] = entry
        return entry

    def sketch(self, text: str) -> tuple[list[int], set[int]]:
        """(MinHash signature, token-hash set) of ``text``."""
        words = tokens(text)
        if not words:
            return [0] * self.num_perm, set()
        sig = [_EMPTY] * self.num_perm
        hashes = set()
        cached = self._cache.get      # vocabulary repeats across records
        for word in words:
            value, slot = cached(word) or self._token_entry(word)
            hashes.add(value)
            if value < sig[slot]:    # noqa: PLR1730 - hot loop
                sig[slot] = value
        if _EMPTY in sig:
            sig = self._densify(sig)
        return sig, hashes

    def _densify(self, sig: list[int]) -> list[int]:
        filled = list(sig)
        for i, value in enumerate(sig):
            if value == _EMPTY:
                filled[i] = next(sig[j] for j in self._probes[i]
                                 if sig[j] != _EMPTY)
        return filled

    def signature(self, text: str) -> list[int]:
        return self.sketch(text)[0]

    def bands_of(self, sig: list[int]) -> list[str]:
        return [
            hashlib.md5(repr(sig[i:i + self.rows]).encode()).hexdigest()
            for i in range(0, self.num_perm, self.rows)
        ]

    def similarity(self, a: list[int], b: list[int]) -> float:
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / self.num_perm

    def find_near_dup(self, index, text: str, record_id: str,
                      threshold: float = 0.85, kind: str = "") -> str | None:
        """Return the id of a near-duplicate already in the index, else None.

        ``kind`` selects the index namespace (see ``DedupIndex``); a record
        that is not a duplicate is added to it.
        """
        sig, toks = self.sketch(text)
        if not toks:
            return None             # nothing to compare (exact dedup applies)
        bands = self.bands_of(sig)
        for hit in index.lookup_bands(bands, kind):
            # its own entry (a record replayed after a crash) is not a dup
            if hit == record_id:
                continue
            other = index.get_tokens(hit)
            if other and jaccard(toks, other, threshold) >= threshold:
                return hit
            # band collision without true similarity -> not a duplicate
        index.add_bands(bands, record_id, kind)
        index.set_tokens(record_id, toks)
        return None


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def task_key(rec) -> str:
    """Content key over the *meaningful task* of a structured record.

    For typed records (coding_qa / qa / instruction / ...) only the fields
    that define the task participate — boilerplate and page chrome are
    excluded — so two pages wrapping the same example collide while genuinely
    different answers do not.
    """
    f = getattr(rec, "fields", None) or {}
    rtype = getattr(rec, "record_type", "document")
    code_norm = re.sub(r"[ \t]+", " ", str(f.get("code", "")))
    if rtype in ("coding_qa",):
        basis = f"{f.get('instruction', '')}|{code_norm}"
    elif rtype in ("qa", "gk", "math", "reasoning", "mcq"):
        basis = f"{f.get('question', '')}|{f.get('answer', '')}"
    elif rtype == "instruction":
        basis = f"{f.get('instruction', '')}|{f.get('output', '')}"
    elif rtype in ("code", "code_completion"):
        basis = code_norm
    else:
        basis = rec.text or ""
    return hashlib.sha256(_norm_ws(basis)[:20000].encode(
        "utf-8", "replace")).hexdigest()
