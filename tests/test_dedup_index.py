"""Near-duplicate index: indexed lookups, identical signatures, safe commits."""

from __future__ import annotations

import hashlib
import random
import sqlite3
import statistics

from datafactory.clean import CleanPipeline
from datafactory.clean.dedup import MinHasher, jaccard, tokens
from datafactory.config import QualityConfig
from datafactory.records import Record
from datafactory.storage import DedupIndex


def _reference_signature(hasher: MinHasher, text: str) -> list[int]:
    """One permutation: digest bytes 0-4 are the value, 4-8 pick the bin."""
    words = tokens(text)
    if not words:
        return [0] * hasher.num_perm
    bins: dict[int, int] = {}
    for word in words:
        digest = hashlib.md5(word.encode()).digest()
        slot = int.from_bytes(digest[4:8], "big") % hasher.num_perm
        value = int.from_bytes(digest[:4], "big")
        bins[slot] = min(value, bins.get(slot, value))
    return [bins[i] if i in bins else
            bins[next(j for j in hasher._probes[i] if j in bins)]
            for i in range(hasher.num_perm)]


def test_signature_matches_reference_definition():
    hasher = MinHasher()
    texts = [
        "",
        "!!!",
        "word",                                    # 63 densified bins
        "def add(a, b):\n    return a + b",
        "Python lists are mutable; tuples are immutable. " * 20,
        "  ".join(f"token{i}" for i in range(3000)),
    ]
    for text in texts:
        assert hasher.signature(text) == _reference_signature(hasher, text)
        # second call is served from the token cache
        assert hasher.signature(text) == _reference_signature(hasher, text)


def test_signature_is_unaffected_by_a_full_token_cache():
    hasher = MinHasher()
    hasher._CACHE_CAP = 3
    text = "alpha beta gamma delta epsilon zeta eta theta"
    assert hasher.signature(text) == _reference_signature(hasher, text)
    assert len(hasher._cache) == 3


def _pair(rng: random.Random, similarity: float) -> tuple[str, str]:
    """Two 150-token texts whose token sets have ~the given Jaccard."""
    words = rng.sample(range(100_000), 300)
    shared = int(150 * 2 * similarity / (1 + similarity))
    common, rest = words[:shared], words[shared:]
    only = 150 - shared
    a = common + rest[:only]
    b = common + rest[only:2 * only]
    return (" ".join(f"w{w}" for w in a), " ".join(f"w{w}" for w in b))


def test_estimate_has_the_error_of_independent_permutations():
    """v0.4.0's 64 permutations were all multiples of one linear function
    (sd ~0.13 instead of ~0.05), so it deleted distinct records."""
    hasher = MinHasher()
    rng = random.Random(1)
    errors = []
    for _ in range(200):
        a, b = _pair(rng, 0.7)
        true = jaccard(tokens(a), tokens(b))
        est = hasher.similarity(hasher.signature(a), hasher.signature(b))
        errors.append(est - true)
    assert abs(statistics.mean(errors)) < 0.02
    assert statistics.pstdev(errors) < 0.075       # binomial: ~0.057


def test_near_duplicates_are_confirmed_on_exact_similarity(tmp_path):
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    rng = random.Random(2)
    false_positives = missed = 0
    for i in range(150):
        below = i % 2 == 0
        a, b = _pair(rng, 0.78 if below else 0.9)
        assert hasher.find_near_dup(index, a, f"a{i}") is None
        hit = hasher.find_near_dup(index, b, f"b{i}")
        if below:
            false_positives += hit is not None
        else:
            missed += hit != f"a{i}"
    assert false_positives == 0
    assert missed == 0


def test_band_lookup_uses_the_primary_key(tmp_path):
    index = DedupIndex(tmp_path / "d.db")
    index.add_bands(["x"] * 16, "r1")
    index.close()
    con = sqlite3.connect(tmp_path / "d.db")
    plan = con.execute(
        "EXPLAIN QUERY PLAN SELECT record_id FROM bands "
        "WHERE band=? AND sig=?", ("0", "x")).fetchall()
    con.close()
    detail = " ".join(row[-1] for row in plan)
    assert "SEARCH" in detail and "SCAN" not in detail


def test_dissimilar_bucket_neighbour_does_not_hide_a_duplicate(tmp_path):
    """The first colliding record may be unrelated; later bands must count."""
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    text = " ".join(f"word{i}" for i in range(80))
    near = text + " extra"
    bands = hasher.bands_of(hasher.signature(text))

    # an unrelated record occupies the first bucket of the incoming text
    index.add_bands([bands[0]], "unrelated")
    index.set_tokens("unrelated", {1, 2, 3})
    assert hasher.find_near_dup(index, text, "original") is None
    assert hasher.find_near_dup(index, near, "copy") == "original"


def test_record_replayed_after_a_crash_is_not_its_own_duplicate(tmp_path):
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    text = " ".join(f"word{i}" for i in range(60))
    assert hasher.find_near_dup(index, text, "a") is None
    assert hasher.find_near_dup(index, text, "a") is None
    assert hasher.find_near_dup(index, text, "b") == "a"


def test_namespaces_are_independent(tmp_path):
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    text = " ".join(f"word{i}" for i in range(60))
    assert hasher.find_near_dup(index, text, "doc") is None
    assert hasher.find_near_dup(index, text, "child", kind="r") is None
    assert hasher.find_near_dup(index, text, "doc2") == "doc"
    assert hasher.find_near_dup(index, text, "child2", kind="r") == "child"


def test_deferred_commit_discards_uncommitted_writes(tmp_path):
    path = tmp_path / "d.db"
    index = DedupIndex(path, autocommit=False)
    index.add_exact("kept", "r1")
    assert index.seen_exact("kept") == "r1"    # visible inside the batch
    index.commit()
    index.add_exact("lost", "r2")
    index.close()                              # e.g. the process died

    reopened = DedupIndex(path)
    assert reopened.seen_exact("kept") == "r1"
    assert reopened.seen_exact("lost") is None
    reopened.close()


# ------------------------------------- a document vs. the records cut from it
QA_PAGE = """How do I reverse a list in Python without modifying the original?

You can use slicing with a negative step. The expression items[::-1] returns a new
list containing the elements in reverse order while leaving the original untouched.

```python
items = [1, 2, 3, 4]
reversed_items = items[::-1]
print(reversed_items)
print(items)
```
"""


def test_page_that_is_one_example_keeps_its_record(tmp_path):
    """v0.4.0 rejected the child as a near copy of its own parent page, then
    rejected the parent because every child was a duplicate: 0 records."""
    index = DedupIndex(tmp_path / "d.db")
    pipeline = CleanPipeline(QualityConfig(), index)
    out = pipeline.process([Record(source_url="https://example.org/a",
                                   title="t", text=QA_PAGE).finalize()])
    assert [c.record_type for c in out.kept] == ["coding_qa"]
    assert not out.rejected

    # the same page from another URL is still caught
    again = pipeline.process([Record(source_url="https://mirror.example/a",
                                     title="t",
                                     text=QA_PAGE + "\nThanks!").finalize()])
    assert not again.kept
    reasons = [r for _, rs in again.rejected for r in rs]
    assert reasons and reasons[0].startswith("duplicate")


def test_unrelated_records_in_every_bucket_do_not_hide_a_duplicate(tmp_path):
    """A bucket that keeps only its first record loses every later duplicate
    once unrelated records got there first (common with templated text)."""
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    text = " ".join(f"word{i}" for i in range(80))
    index.add_bands(hasher.bands_of(hasher.signature(text)), "unrelated")
    index.set_tokens("unrelated", {1, 2, 3})
    assert hasher.find_near_dup(index, text, "original") is None
    assert hasher.find_near_dup(index, text + " extra", "copy") == "original"


def test_candidates_sharing_most_buckets_are_checked_first(tmp_path):
    hasher = MinHasher()
    index = DedupIndex(tmp_path / "d.db")
    index._MAX_CANDIDATES = 1
    text = " ".join(f"word{i}" for i in range(80))
    bands = hasher.bands_of(hasher.signature(text))
    for n in range(5):                # each shares only the first bucket
        index.add_bands([bands[0]], f"crowd{n}")
    index.add_bands(bands, "original")
    assert index.lookup_bands(bands) == ["original"]


def test_token_cache_is_bounded_and_cleared_on_rollback(tmp_path):
    index = DedupIndex(tmp_path / "d.db", autocommit=False)
    index._TOKEN_CACHE = 2
    for n in range(3):
        index.set_tokens(f"r{n}", {n, n + 10})
    assert len(index._token_cache) == 2
    assert [list(index.get_tokens(f"r{n}")) for n in range(3)] == [
        [0, 10], [1, 11], [2, 12]]
    index.rollback()
    assert index.get_tokens("r0") is None
