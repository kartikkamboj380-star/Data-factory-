#!/usr/bin/env python3
"""NLU evaluation benchmark: run the 132-instruction corpus and write the
metrics artifact.

Honesty: this evaluates the *deterministic understanding layer* — which is
what actually executes when no AI provider is reachable (the recorded
fallback).  It does NOT measure a real LLM; see docs/nlu.md for the honest
model-availability statement.  The AI mapping layer is unit-tested with a
scripted provider in tests/test_nlu_corpus.py.

Usage:
    python benchmarks/bench_nlu.py [--out benchmarks/results/nlu-corpus.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_nlu_corpus import CORPUS, evaluate_corpus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/nlu-corpus.json")
    args = ap.parse_args()

    result = evaluate_corpus()
    result["corpus_size"] = len(CORPUS)
    result["evaluated_layer"] = "deterministic (recorded AI fallback)"
    result["real_model"] = None
    result["real_model_note"] = (
        "no LLM API key or downloadable local model weights available in "
        "this environment; the AI provider adapters are tested end-to-end "
        "against real HTTP request/response semantics (httpx.MockTransport) "
        "and the honest probe reports 'not available' when unconfigured")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"corpus: {result['corpus_size']} instructions "
          f"({result['evaluated_layer']})")
    print(f"intent accuracy : {result['intent_accuracy']:.4f} "
          f"({result['intent_cases']} intent-bearing cases)")
    print(f"field accuracy  : {result['field_accuracy']:.4f} "
          f"({result['field_checks']} field checks)")
    print(f"crashed         : {result['crashed']}")
    print("per-category:")
    for cat, acc in result["per_category"].items():
        print(f"  {cat:24} {acc:.4f}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
