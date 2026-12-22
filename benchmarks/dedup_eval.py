"""Precision/recall of the layered duplicate detection on labelled pairs.

Base documents are sections of this repository's README and docs (real prose)
plus generated tutorials/notes/Q&A from ``corpus.py`` (templated, so distinct
documents share whole sentences: hard negatives).  Positive pairs are minor
edits of one document; negative pairs are different documents.

    python benchmarks/dedup_eval.py [--out benchmarks/results/dedup.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import corpus

from datafactory.clean.dedup import MinHasher, exact_key, jaccard, tokens
from datafactory.storage.chunkstore import DedupIndex

SEED = 20261222
THRESHOLD = 0.85
_VOCAB = ["buffer", "socket", "widget", "vector", "kernel", "schema", "lambda",
          "tensor", "cursor", "daemon", "branch", "signal", "thread", "record",
          "packet", "stream", "module", "header", "digest", "filter"]
_FOOTER = ("\n\nThanks for reading! Leave a comment below and share this "
           "article with your colleagues.")
_LICENSE = ("\n\nLicense: MIT. Copyright (c) the authors. Permission is hereby "
            "granted, free of charge, to any person obtaining a copy of this "
            "software and associated documentation files.")


def base_documents(rng: random.Random) -> list[str]:
    docs: list[str] = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        section: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## "]:
            if line.startswith("## ") and section:
                text = "\n".join(section).strip()
                if len(text.split()) >= 80:
                    docs.append(text)
                section = []
            section.append(line)
    for i in range(60):
        kind = (corpus._tutorial, corpus._prose, corpus._qa)[i % 3]
        docs.append(kind(rng, i))
    return docs


def _replace_words(text: str, share: float, rng: random.Random) -> str:
    words = text.split(" ")
    spots = [i for i, w in enumerate(words) if w.isalpha()]
    for i in rng.sample(spots, max(2, int(len(spots) * share))):
        words[i] = rng.choice(_VOCAB)
    return " ".join(words)


def _reorder(text: str, rng: random.Random) -> str:
    blocks = text.split("\n\n")
    if len(blocks) > 2:
        i, j = rng.sample(range(1, len(blocks)), 2)
        blocks[i], blocks[j] = blocks[j], blocks[i]
    return "\n\n".join(blocks)


def labelled_pairs(seed: int = SEED) -> list[tuple[str, bool, str, str]]:
    """(category, is_duplicate, first, second)."""
    rng = random.Random(seed)
    docs = base_documents(rng)
    pairs: list[tuple[str, bool, str, str]] = []
    for doc in docs:
        _head, _, rest = doc.partition("\n")
        positives = {
            "exact": doc,
            "whitespace_case": doc.replace(". ", ".  ").replace(
                "\n\n", "\n \n\n").title(),
            "footer": doc + _FOOTER,
            "title": "## Updated notes\n" + rest,
            "reordered": _reorder(doc, rng),
            "edits_1pct": _replace_words(doc, 0.01, rng),
            "edits_3pct": _replace_words(doc, 0.03, rng),
            "truncated_5pct": doc[: int(len(doc) * 0.95)],
        }
        pairs += [(name, True, doc, variant)
                  for name, variant in positives.items()]
    n = len(docs)
    for i, doc in enumerate(docs):
        other = docs[(i + 1 + rng.randrange(n - 1)) % n]
        if other == doc:
            continue
        half = doc[: len(doc) // 2] + other[len(other) // 2:]
        pairs += [("different", False, doc, other),
                  ("half_shared", False, doc, half),
                  ("same_footer", False, doc + _LICENSE, other + _LICENSE)]
    tutorials = [corpus._tutorial(rng, 1000 + i) for i in range(120)]
    pairs += [("same_template", False, a, b)
              for a, b in zip(tutorials[::2], tutorials[1::2])]
    return pairs


def is_duplicate(hasher: MinHasher, index: DedupIndex, first: str,
                 second: str, n: int) -> bool:
    """Feed ``first`` then ``second`` through the pipeline's two layers."""
    a, b, kind = f"a{n}", f"b{n}", f"pair{n}"
    key = exact_key(first)
    hasher.find_near_dup(index, first, a, threshold=THRESHOLD, kind=kind)
    if exact_key(second) == key:
        return True
    return hasher.find_near_dup(index, second, b, threshold=THRESHOLD,
                                kind=kind) == a


def controlled_recall(hasher: MinHasher, trials: int = 400,
                      seed: int = SEED) -> list[dict[str, float]]:
    """Share of pairs found when their token Jaccard is just above the
    threshold, where LSH banding can miss.  ``b`` is ``a`` with ``replaced``
    of its ``tokens`` swapped: J = (tokens-replaced)/(tokens+replaced)."""
    rng = random.Random(seed)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        index = DedupIndex(Path(tmp) / "c.sqlite", autocommit=False)
        for size, replaced in ((13, 1), (25, 2), (25, 1), (40, 3), (60, 4),
                               (150, 11), (300, 23), (300, 8)):
            found = 0
            for t in range(trials):
                words = [f"w{w}" for w in rng.sample(range(10**6),
                                                     size + replaced)]
                a = " ".join(words[:size])
                b = " ".join(words[replaced:])
                kind = f"c{size}-{replaced}-{t}"
                hasher.find_near_dup(index, a, kind + "a", kind=kind,
                                     threshold=THRESHOLD)
                found += hasher.find_near_dup(
                    index, b, kind + "b", kind=kind,
                    threshold=THRESHOLD) is not None
            rows.append({"tokens": size,
                         "jaccard": round((size - replaced)
                                          / (size + replaced), 3),
                         "found": round(found / trials, 4)})
        index.close()
    return rows


def crowded_recall(hasher: MinHasher, docs: int = 800, queries: int = 300,
                   seed: int = SEED) -> dict[str, float]:
    """Recall in one shared index full of templated sections, where many
    unrelated records collide; truth is exhaustive Jaccard comparison."""
    rng = random.Random(seed)
    sections = [part for i in range(docs)
                for part in corpus._tutorial(rng, i).split("\n## ")]
    probes = [_replace_words(s, 0.01, rng)
              for s in rng.sample(sections, queries)]
    kept: list[set[str]] = []
    truth = found = 0
    with tempfile.TemporaryDirectory() as tmp:
        index = DedupIndex(Path(tmp) / "w.sqlite", autocommit=False)
        for n, text in enumerate(sections + probes):
            words = tokens(text)
            expected = any(jaccard(words, other) >= THRESHOLD
                           for other in kept)
            hit = hasher.find_near_dup(index, text, f"r{n}",
                                       threshold=THRESHOLD)
            truth += expected
            found += expected and hit is not None
            if hit is None:
                kept.append(words)
        index.close()
    return {"records": len(sections) + queries, "duplicates": truth,
            "recall": round(found / truth, 4) if truth else 1.0}


def evaluate(hasher: MinHasher | None = None,
             seed: int = SEED) -> dict[str, object]:
    hasher = hasher or MinHasher()
    pairs = labelled_pairs(seed)
    categories: dict[str, dict[str, int]] = {}
    above = [0, 0]                       # detected, total with J >= threshold
    with tempfile.TemporaryDirectory() as tmp:
        index = DedupIndex(Path(tmp) / "dedup.sqlite", autocommit=False)
        for n, (name, duplicate, first, second) in enumerate(pairs):
            found = is_duplicate(hasher, index, first, second, n)
            row = categories.setdefault(
                name, {"pairs": 0, "flagged": 0, "duplicate": int(duplicate)})
            row["pairs"] += 1
            row["flagged"] += found
            similarity = jaccard(tokens(first), tokens(second))
            if similarity >= THRESHOLD:
                above[0] += found
                above[1] += 1
        index.close()
    tp = sum(r["flagged"] for r in categories.values() if r["duplicate"])
    fp = sum(r["flagged"] for r in categories.values() if not r["duplicate"])
    positives = sum(r["pairs"] for r in categories.values() if r["duplicate"])
    return {
        "seed": seed, "threshold": THRESHOLD, "pairs": len(pairs),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
        "recall": round(tp / positives, 4),
        "false_positives": fp,
        "recall_of_pairs_above_threshold": round(above[0] / above[1], 4),
        "pairs_above_threshold": above[1],
        "categories": categories,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    started = time.process_time()
    result = evaluate()
    result["cpu_s"] = round(time.process_time() - started, 3)
    result["controlled_recall"] = controlled_recall(MinHasher())
    result["crowded_recall"] = crowded_recall(MinHasher())
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
