"""Deterministic benchmark corpus (no network, no engine imports).

Writes ``n_docs`` markdown/text files that look like the mix the engine sees in
practice: distinct Python tutorials with code, Q&A pages, API-style notes,
non-English pages, exact and near duplicates, and junk (badge READMEs, dataset
cards, link lists, ads, gibberish).  The same ``(n_docs, seed)`` always yields
byte-identical files, so two engine versions can be compared on identical
input.

    python benchmarks/corpus.py --out /tmp/corpus-4000 --docs 4000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261222

_VERBS = ["parse", "merge", "sort", "filter", "cache", "stream", "validate",
          "encode", "decode", "group", "flatten", "rotate", "batch", "retry",
          "schedule", "index", "serialize", "normalize", "aggregate", "walk"]
_NOUNS = ["records", "events", "matrices", "tokens", "invoices", "graphs",
          "queues", "intervals", "paths", "sessions", "packets", "orders",
          "profiles", "snapshots", "readings", "tickets", "ledgers", "sensors"]
_CONTEXTS = ["a web service", "a command line tool", "a data pipeline",
             "a game server", "a monitoring agent", "a billing job",
             "a desktop application", "a research notebook", "an API client",
             "an embedded logger", "a background worker", "a test harness"]
_QUALITIES = ["memory usage", "latency", "readability", "correctness",
              "throughput", "error handling", "testability", "determinism"]
_CONCEPTS = ["list comprehension", "generator expression", "dictionary lookup",
             "context manager", "decorator", "dataclass", "exception chaining",
             "slicing", "set membership", "heap queue", "binary search",
             "recursion", "iterator protocol", "keyword arguments", "f-string"]


def _words(rng: random.Random, n: int) -> str:
    """Pseudo-vocabulary makes documents lexically distinct."""
    cons, vows = "bcdfgklmnprstvz", "aeiou"
    out = []
    for _ in range(n):
        out.append("".join(rng.choice(cons) + rng.choice(vows)
                           for _ in range(rng.randint(2, 3))))
    return " ".join(out)


def _paragraph(rng: random.Random, verb: str, noun: str) -> str:
    ctx = rng.choice(_CONTEXTS)
    q = rng.choice(_QUALITIES)
    concept = rng.choice(_CONCEPTS)
    templates = [
        (f"When you {verb} {noun} inside {ctx}, the first decision is how much "
         f"{q} matters compared with raw speed."),
        (f"A {concept} keeps the {noun} step small, and it makes the {verb} "
         f"logic easy to test in isolation."),
        (f"The {_words(rng, 2)} subsystem passes {noun} to this function, so it "
         f"has to accept empty input without raising an error."),
        (f"In practice the {noun} arrive in bursts, which is why the example "
         f"processes them one at a time instead of loading everything."),
        ("If the input contains duplicates, decide early whether to keep the "
         "first value or the last one and document that choice."),
        (f"The variable names follow the {_words(rng, 1)} convention used by "
         f"the rest of the {ctx.split()[-1]} codebase."),
        (f"Measure the {q} with realistic {noun} before optimising, because a "
         f"profile often disagrees with intuition."),
        ("This approach works for beginners and scales to advanced use when "
         "you replace the list with a generator."),
    ]
    return " ".join(rng.sample(templates, rng.randint(3, 5)))


def _code(rng: random.Random, verb: str, noun: str) -> str:
    name = f"{verb}_{noun}_{_words(rng, 1)}"
    k = rng.randint(2, 97)
    variants = [
        (f"def {name}(items, limit={k}):\n"
         f"    \"\"\"Return at most ``limit`` unique {noun}.\"\"\"\n"
         f"    seen = set()\n"
         f"    result = []\n"
         f"    for item in items:\n"
         f"        if item in seen:\n"
         f"            continue\n"
         f"        seen.add(item)\n"
         f"        result.append(item)\n"
         f"        if len(result) == limit:\n"
         f"            break\n"
         f"    return result\n"),
        (f"def {name}(values):\n"
         f"    total = 0\n"
         f"    for index, value in enumerate(values, start=1):\n"
         f"        if index % {k} == 0:\n"
         f"            total += value * 2\n"
         f"        else:\n"
         f"            total += value\n"
         f"    return total\n"),
        (f"from collections import Counter\n\n\n"
         f"def {name}(values):\n"
         f"    counts = Counter(values)\n"
         f"    return [key for key, count in counts.most_common({k % 7 + 1})\n"
         f"            if count > 1]\n"),
    ]
    return rng.choice(variants)


def _tutorial(rng: random.Random, i: int) -> str:
    verb, noun = rng.choice(_VERBS), rng.choice(_NOUNS)
    ctx = rng.choice(_CONTEXTS)
    parts = [f"# How to {verb} {noun} in Python for {ctx}",
             _paragraph(rng, verb, noun),
             "## Implementation", _paragraph(rng, verb, noun),
             "```python\n" + _code(rng, verb, noun) + "```",
             _paragraph(rng, verb, noun),
             f"## Testing the {noun} helper", _paragraph(rng, verb, noun),
             ("```python\n>>> data = [3, 1, 3, 2]\n>>> sorted(set(data))\n"
              "[1, 2, 3]\n>>> len(data)\n4\n```"),
             f"## Performance notes for {noun}", _paragraph(rng, verb, noun),
             f"Reference tag {i}: {_words(rng, 12)}."]
    return "\n\n".join(parts) + "\n"


def _qa(rng: random.Random, i: int) -> str:
    verb, noun = rng.choice(_VERBS), rng.choice(_NOUNS)
    q = f"How do I {verb} {noun} without using too much memory in Python?"
    return (f"## {q}\n\n{_paragraph(rng, verb, noun)} "
            f"{_paragraph(rng, verb, noun)} Ticket {i}: {_words(rng, 10)}.\n")


def _prose(rng: random.Random, i: int) -> str:
    verb, noun = rng.choice(_VERBS), rng.choice(_NOUNS)
    paras = [f"# Notes on {noun} handling ({_words(rng, 2)})"]
    paras += [_paragraph(rng, verb, noun) + f" {_words(rng, 8)}."
              for _ in range(rng.randint(3, 6))]
    return "\n\n".join(paras) + "\n"


def _spanish(rng: random.Random, i: int) -> str:
    return ("# Guía de listas en Python\n\n"
            "Las listas de Python son colecciones ordenadas que permiten "
            "guardar varios valores en una sola variable. Puedes recorrerlas "
            "con un bucle for y añadir elementos nuevos con el método append. "
            f"Número de referencia {i}: {_words(rng, 10)}.\n")


def _junk(rng: random.Random, i: int) -> str:
    kind = rng.randrange(5)
    if kind == 0:  # badge-heavy README
        return ("# " + _words(rng, 2) + "\n\n"
                + " ".join(f"[![b{j}](https://img.example/{j}.svg)]"
                           f"(https://example.com/{j})" for j in range(6))
                + f"\n\nInstall with pip install pkg{i}. MIT licensed.\n")
    if kind == 1:  # dataset card
        return ("# Dataset card for corpus\n\nThis dataset card describes the "
                "dataset. license: cc-by-4.0\ntask_categories: text-generation"
                "\nsize_categories: 10K<n<100K\nUse load_dataset('x') with the "
                f"train split and validation split. {_words(rng, 40)}\n")
    if kind == 2:  # link list
        return "# Awesome links\n\n" + "\n".join(
            f"- [{_words(rng, 2)}](https://example.com/{i}/{j})"
            for j in range(25)) + "\n"
    if kind == 3:  # advertisement
        return ("Buy now! Limited time offer, 50% off. Add to cart and checkout "
                "now. Subscribe to our newsletter for the best deals on "
                f"courses. Click here to win. {_words(rng, 60)}.\n")
    return " ".join(rng.choice(["xq7", "zz!", "q1", "#wq", "!!!", "0x2f"])
                    for _ in range(200)) + "\n"


_KINDS = [(_tutorial, 0.50), (_qa, 0.15), (_prose, 0.14), (_spanish, 0.03),
          (_junk, 0.08)]
DUP_FRACTION = 0.05
NEAR_DUP_FRACTION = 0.05


def build_corpus(out_dir: Path, n_docs: int, seed: int = SEED) -> dict:
    """Write the corpus and return a manifest with its content hash."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    kinds, weights = zip(*_KINDS)
    originals: list[str] = []
    digest = hashlib.sha256()
    total = 0
    counts: dict[str, int] = {}
    for i in range(n_docs):
        roll = rng.random()
        if originals and roll < DUP_FRACTION:
            body, label = rng.choice(originals), "exact_dup"
        elif originals and roll < DUP_FRACTION + NEAR_DUP_FRACTION:
            src = rng.choice(originals)
            body = src.replace("the", "that", 1) + "\nMinor edit.\n"
            label = "near_dup"
        else:
            idx = rng.choices(range(len(kinds)), weights=weights)[0]
            body = kinds[idx](rng, i)
            label = kinds[idx].__name__.strip("_")
            if label in ("tutorial", "qa", "prose"):
                originals.append(body)
        counts[label] = counts.get(label, 0) + 1
        data = body.encode("utf-8")
        (out_dir / f"doc-{i:06d}.md").write_bytes(data)
        digest.update(data)
        total += len(data)
    manifest = {"n_docs": n_docs, "seed": seed, "bytes": total,
                "sha256": digest.hexdigest(), "kinds": counts}
    (out_dir.parent / f"{out_dir.name}.manifest.json").write_text(
        json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    print(json.dumps(build_corpus(args.out, args.docs, args.seed), indent=2))


if __name__ == "__main__":
    main()
