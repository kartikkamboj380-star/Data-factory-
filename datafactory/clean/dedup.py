"""Duplicate detection: exact hashing + MinHash LSH near-duplicates.

Incremental and disk-backed: signatures live in sqlite (DedupIndex), so the
memory footprint is O(records currently in flight), never O(dataset).
"""

from __future__ import annotations

import hashlib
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

    * num_perm signature slots, grouped into `bands` bands
    * band signatures stored in sqlite; on a hit we verify with the true
      Jaccard estimate (matching permutation ratio) before declaring a dup
    """

    _MASK = (1 << 64) - 1
    # bounds the per-token cache (~600 bytes per entry, ~30 MB when full)
    _CACHE_CAP = 50_000

    def __init__(self, num_perm: int = 64, bands: int = 16):
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        # deterministic per-instance coefficients (seeded by constants so a
        # resumed run reproduces identical signatures)
        self._a: list[int] = []
        self._b: list[int] = []
        for i in range(num_perm):
            self._a.append((0x9E3779B97F4A7C15 * (i + 1)) & self._MASK)
            self._b.append((0xC2B2AE3D27D4EB4F * (i + 1)) & self._MASK)
        self._pairs = list(zip(self._a, self._b))
        self._cache: dict[str, array] = {}

    def _token_vector(self, token: str) -> array:
        """The token's hash under every permutation."""
        th = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "big")
        mask = self._MASK
        return array("Q", [(a * th + b) & mask for a, b in self._pairs])

    def signature(self, text: str) -> list[int]:
        hs = tokens(text)
        if not hs:
            return [0] * self.num_perm
        # Vocabulary repeats heavily across records, so each token is permuted
        # once; the per-record minimum then runs in C (zip + min).
        cache = self._cache
        vectors = []
        for t in hs:
            vec = cache.get(t)
            if vec is None:
                vec = self._token_vector(t)
                if len(cache) < self._CACHE_CAP:
                    cache[t] = vec
            vectors.append(vec)
        return list(map(min, zip(*vectors)))

    def bands_of(self, sig: list[int]) -> list[str]:
        out = []
        for b in range(self.bands):
            chunk = sig[b * self.rows:(b + 1) * self.rows]
            out.append(hashlib.sha256(
                ",".join(map(str, chunk)).encode()).hexdigest()[:32])
        return out

    @staticmethod
    def similarity(sig_a: list[int], sig_b: list[int]) -> float:
        if not sig_a or len(sig_a) != len(sig_b):
            return 0.0
        return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)

    def find_near_dup(self, index, text: str, record_id: str,
                      threshold: float = 0.85, kind: str = "") -> str | None:
        """Return the id of a near-duplicate already in the index, else None.

        ``kind`` selects the index namespace (see ``DedupIndex``); a record
        that is not a duplicate is added to it.
        """
        sig = self.signature(text)
        bands = self.bands_of(sig)
        for hit in index.lookup_bands(bands, kind):
            # its own entry (a record replayed after a crash) is not a dup
            if hit == record_id:
                continue
            stored = index.get_signature(hit)
            if stored is not None and self.similarity(sig, stored) >= threshold:
                return hit
            # band collision without true similarity -> not a duplicate
        index.add_bands(bands, record_id, kind)
        index.set_signature(record_id, sig)
        return None


# ------------------------------------------------ task-content dedup keys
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
