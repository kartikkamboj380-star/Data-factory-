"""Duplicate detection: exact hashing + MinHash LSH near-duplicates.

Incremental and disk-backed: signatures live in sqlite (DedupIndex), so the
memory footprint is O(records currently in flight), never O(dataset).
"""

from __future__ import annotations

import hashlib
import random
import re
from array import array

_WORD_RE = re.compile(r"[a-z0-9+#]+", re.I)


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


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class MinHasher:
    """MinHash over word-token sets with banded LSH lookup.

    * ``num_perm`` signature slots, grouped into ``bands`` bands
    * band signatures stored in sqlite; a candidate sharing a band is
      confirmed with the *exact* Jaccard similarity of the token sets, so
      estimation noise can never delete a record
    """

    _MASK = (1 << 64) - 1
    # bounds the per-token cache (~450 bytes per entry, ~23 MB when full)
    _CACHE_CAP = 50_000

    def __init__(self, num_perm: int = 64, bands: int = 16):
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        # Multiply-shift hash family: independent random odd a and random b
        # per permutation.  The seed is fixed so a resumed run reproduces
        # identical signatures.
        rng = random.Random(0x5EED)
        self._pairs = [(rng.getrandbits(64) | 1, rng.getrandbits(64))
                       for _ in range(num_perm)]
        self._cache: dict[str, tuple[int, array]] = {}

    def _token_entry(self, token: str) -> tuple[int, array]:
        """(32-bit token hash, the token's value under every permutation)."""
        entry = self._cache.get(token)
        if entry is None:
            th = int.from_bytes(hashlib.md5(token.encode()).digest()[:8],
                                "big")
            mask = self._MASK
            entry = (th >> 32, array(
                "I", [((a * th + b) & mask) >> 32 for a, b in self._pairs]))
            if len(self._cache) < self._CACHE_CAP:
                self._cache[token] = entry
        return entry

    def sketch(self, text: str) -> tuple[list[int], set[int]]:
        """(MinHash signature, token-hash set) of ``text``."""
        hs = tokens(text)
        if not hs:
            return [0] * self.num_perm, set()
        # Vocabulary repeats heavily across records, so each token is permuted
        # once; the per-record minimum then runs in C (zip + min).
        entries = [self._token_entry(t) for t in hs]
        return (list(map(min, zip(*[vec for _, vec in entries]))),
                {th for th, _ in entries})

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
            if other and jaccard(toks, other) >= threshold:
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
