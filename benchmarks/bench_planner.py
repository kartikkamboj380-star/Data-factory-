"""Planner benchmark: natural-language parsing + query generation latency.

Deterministic microbenchmark (no network, no model): parses the mission's
example requests plus a taxonomy-heavy and a generic-topic request, and
times full structured-plan generation with per-subtopic query plans.

    python benchmarks/bench_planner.py --repeats 20 --out results/planner.json

Reports milliseconds per request (median + spread).  The planner is pure
CPU regex/lookup work — latency should stay in the sub-millisecond range,
which is what makes plan preview interactive.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from datafactory.agent.planner import build_plan
from datafactory.config import Config

EXAMPLES = [
    "I want a Python dataset.",
    "Create an advanced C++ programming dataset.",
    "Collect Indian general knowledge for AI training.",
    "Build a beginner-to-expert Rust dataset with coding questions and "
    "answers.",
    "मुझे पायथन प्रोग्रामिंग डेटासेट चाहिए",
    "Create a 500 MB Python dataset containing beginner-to-advanced "
    "programming knowledge, source code, tutorials, questions and answers "
    "and examples",
    "Create a bicycle maintenance dataset",
    "Create a 10 GB C#/.NET dataset covering LINQ and ASP.NET",
]


def time_planning(repeats: int) -> dict:
    per_request: dict[str, list[float]] = {}
    cfg = Config()
    for _ in range(repeats):
        for req in EXAMPLES:
            t0 = time.perf_counter()
            plan = build_plan(req, cfg)
            _ = plan.structured()          # includes schema validation
            ms = (time.perf_counter() - t0) * 1000
            per_request.setdefault(req[:60], []).append(ms)
    summary = {}
    for req, samples in per_request.items():
        summary[req] = {
            "median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3),
            "max_ms": round(max(samples), 3),
        }
    overall = [ms for samples in per_request.values() for ms in samples]
    return {
        "requests": len(EXAMPLES),
        "repeats": repeats,
        "median_ms_per_request": round(statistics.median(overall), 3),
        "p95_ms_per_request": round(sorted(overall)[int(len(overall) * .95)],
                                    3),
        "per_request": summary,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "note": "deterministic planner; no LLM, no network, offline",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = time_planning(args.repeats)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
