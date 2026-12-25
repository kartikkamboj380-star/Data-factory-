"""Measure the local NLU on the labelled request set (held-out splits).

Reports, per field:
  * categorical fields - exact-match accuracy + macro precision/recall/F1
    over the gold classes;
  * set-valued fields  - micro precision/recall/F1 over items, plus exact set
    match accuracy;
and overall request-level exact-match accuracy (all asserted fields correct).

Nothing here trains a model, so the train/dev/test split exists to keep the
held-out discipline honest and to leave clean data for a future classifier.
The local NLU was authored against the ontology, so these numbers are
*evaluation* numbers, not a claim of 100% general language understanding.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datafactory.agent.nlu.local.understander import understand  # noqa: E402

FIXTURES = ROOT / "data" / "nlu_requests.jsonl"
SET_FIELDS = ("difficulty", "content_types", "natural_languages")
CAT_FIELDS = ("task", "topic", "programming_language", "region",
              "target_size", "quality_profile")
SAFE = {"csharp": "c#", "cpp": "c++", "javascript": "javascript"}


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(l) for l in
            FIXTURES.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if split is None or r["split"] == split]


def predicted(field: str, result) -> object:
    contract = result.contract
    slots = result.slots
    if field == "topic":
        return slots["topic"].value or ""
    if field == "task":
        return slots["task"].value or ""
    if field == "programming_language":
        val = contract.get("programming_language") or ""
        return SAFE.get(val, val)
    if field == "difficulty":
        return list(contract.get("difficulty") or [])
    if field == "content_types":
        return list(contract.get("content_types") or [])
    if field == "natural_languages":
        return list(contract.get("natural_languages") or [])
    if field == "region":
        return contract.get("region") or ""
    if field == "target_size":
        return contract.get("target_size") or ""
    if field == "quality_profile":
        return contract.get("quality_profile") or ""
    raise KeyError(field)


def cat_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Accuracy + macro P/R/F1 over gold classes for a categorical field."""
    if not pairs:
        return {}
    classes = sorted({g for g, _ in pairs if g})
    correct = sum(1 for g, p in pairs if g == p)
    per_class = {}
    for cls in classes:
        tp = sum(1 for g, p in pairs if g == cls and p == cls)
        fp = sum(1 for g, p in pairs if g != cls and p == cls)
        fn = sum(1 for g, p in pairs if g == cls and p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if prec + rec else 0.0
        per_class[cls] = {"precision": round(prec, 3), "recall": round(rec, 3),
                          "f1": round(f1, 3), "support": tp + fn}
    macro = {k: round(sum(c[k] for c in per_class.values()) / len(per_class), 3)
             for k in ("precision", "recall", "f1")}
    return {"n": len(pairs), "accuracy": round(correct / len(pairs), 3),
            "macro_precision": macro["precision"],
            "macro_recall": macro["recall"], "macro_f1": macro["f1"],
            "per_class": per_class}


def set_metrics(pairs: list[tuple[set, set]]) -> dict:
    """Micro item-level P/R/F1 + exact set match for set-valued fields."""
    if not pairs:
        return {}
    tp = fp = fn = 0
    exact = 0
    for gold, pred in pairs:
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        exact += int(gold == pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": len(pairs), "micro_precision": round(prec, 3),
            "micro_recall": round(rec, 3), "micro_f1": round(f1, 3),
            "exact_set_accuracy": round(exact / len(pairs), 3),
            "items_gold": tp + fn, "items_pred": tp + fp,
            "items_correct": tp}


def evaluate(rows: list[dict]) -> dict:
    cat_pairs: dict[str, list] = defaultdict(list)
    set_pairs: dict[str, list] = defaultdict(list)
    clarify = []
    exclusions = []
    misses: list[dict] = []
    ran = 0
    for row in rows:
        result = understand(row["text"])
        ran += 1
        expect = row["expect"]
        row_bad = []
        if "clarifies" in expect:
            got = result.needs_clarification
            clarify.append((bool(expect["clarifies"]), got))
            if got != bool(expect["clarifies"]):
                row_bad.append(f"clarifies: expected "
                               f"{expect['clarifies']} got {got}")
        for field in CAT_FIELDS:
            if field not in expect:
                continue
            gold = expect[field] or ""
            pred = predicted(field, result) or ""
            cat_pairs[field].append((str(gold), str(pred)))
            if str(gold) != str(pred):
                row_bad.append(f"{field}: gold={gold!r} pred={pred!r}")
        for field in SET_FIELDS:
            if field not in expect:
                continue
            gold = set(expect[field])
            pred = set(predicted(field, result) or [])
            set_pairs[field].append((gold, pred))
            if gold != pred:
                row_bad.append(f"{field}: gold={sorted(gold)} "
                               f"pred={sorted(pred)}")
        if "exclusion_contains" in expect:
            joined = " | ".join(result.slots["exclusions"].value or [])
            ok = expect["exclusion_contains"].lower() in joined.lower()
            exclusions.append((True, ok))
            if not ok:
                row_bad.append(f"exclusion_contains: "
                               f"{expect['exclusion_contains']!r} not in "
                               f"{joined!r}")
        if row_bad:
            misses.append({"id": row["id"], "text": row["text"],
                           "split": row["split"], "group": row["group"],
                           "problems": row_bad})
    fully_correct = ran - len(misses)
    out: dict = {
        "fixtures": ran,
        "request_exact_accuracy": round(fully_correct / ran, 3) if ran else 0,
        "categorical": {f: cat_metrics(p) for f, p in sorted(cat_pairs.items())},
        "set_valued": {f: set_metrics(p) for f, p in sorted(set_pairs.items())},
        "clarification": {"n": len(clarify),
                          "accuracy": (round(sum(g == p for g, p in clarify)
                                             / len(clarify), 3)
                                       if clarify else None)},
        "exclusion_capture": {"n": len(exclusions),
                              "accuracy": (round(sum(p for _, p in exclusions)
                                                 / len(exclusions), 3)
                                           if exclusions else None)},
        "mismatch_count": len(misses),
        "mismatches": misses[:40],
    }
    return out


def main() -> int:
    all_rows = load()
    test_rows = load("test")
    report = {
        "engine": "datafactory.agent.nlu.local (layered NLU, no LLM)",
        "fixture_file": "data/nlu_requests.jsonl",
        "counts": {"all": len(all_rows), "test": len(test_rows),
                   "dev": len(load("dev")), "train": len(load("train"))},
        "held_out_test": evaluate(test_rows),
        "stress_unseen_paraphrases": evaluate(load("stress")),
        "all_fixtures": evaluate(all_rows),
        "note": ("evaluation only - no classifier is trained, so no test "
                 "leakage is possible; train/dev/test splits are kept for a "
                 "future learned layer"),
    }
    out = ROOT / "benchmarks" / "results" / "nlu-eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    t = report["held_out_test"]
    print(f"fixtures: all={len(all_rows)} test={len(test_rows)}")
    print(f"HELD-OUT request exact accuracy : {t['request_exact_accuracy']}")
    print(f"mismatches (test)               : {t['mismatch_count']}")
    for field, m in t["categorical"].items():
        print(f"  {field:20s} acc={m['accuracy']:.3f} "
              f"P={m['macro_precision']:.3f} R={m['macro_recall']:.3f} "
              f"F1={m['macro_f1']:.3f} n={m['n']}")
    for field, m in t["set_valued"].items():
        print(f"  {field:20s} setAcc={m['exact_set_accuracy']:.3f} "
              f"P={m['micro_precision']:.3f} R={m['micro_recall']:.3f} "
              f"F1={m['micro_f1']:.3f} n={m['n']}")
    print(f"  clarification     acc={t['clarification']['accuracy']} "
          f"n={t['clarification']['n']}")
    print(f"  exclusion capture acc={t['exclusion_capture']['accuracy']} "
          f"n={t['exclusion_capture']['n']}")
    st = report["stress_unseen_paraphrases"]
    print(f"STRESS (phrasings the rules were not written against): "
          f"exact={st['request_exact_accuracy']} "
          f"({st['fixtures'] - st['mismatch_count']}/{st['fixtures']})")
    for m in st["mismatches"]:
        print(f"    - {m['text'][:52]!r}: {m['problems']}")
    print(f"\nwrote {out.relative_to(ROOT)}")
    for m in t["mismatches"][:12]:
        print(f"  - {m['id']} [{m['group']}] {m['text'][:46]!r}")
        for p in m["problems"]:
            print(f"      {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
