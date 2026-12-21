# v1 vs v2 benchmark (measured)

Reproducible benchmark comparing the shipped v1 snapshot against the v2 tree
on an identical synthetic workload. **All numbers below were measured in this
sandbox — nothing is estimated.**

## How to reproduce

```bash
# v1 snapshot (git) — run from outside the repo so cwd cannot shadow imports
git archive <v1-commit> | tar -x -C /tmp/df-old

# same script, same fixture, both trees
python3 benchmarks/bench_run.py --pages 800 --out /tmp/bench-new.json \
    --workdir /tmp/df-bench-new
PYTHONPATH=/tmp/df-old python3 benchmarks/bench_run.py --pages 800 \
    --out /tmp/bench-old.json --workdir /tmp/df-bench-old

# network-latency scenarios (simulated RTT per request)
python3 benchmarks/bench_run.py --pages 600 --latency-ms 1  ...
python3 benchmarks/bench_run.py --pages 600 --latency-ms 25 ...
```

The script seeds a deterministic local HTTP site (N linked HTML pages with
lesson prose), runs the full 12-stage pipeline via `Orchestrator`, and records
wall time, records exported, bytes per stage, throughput, and peak RSS.

Environment: 2 vCPU, 3.85 GiB RAM, Python 3.11, no GPU (nvidia-smi absent).

## Scenario A — local site, no latency, 800 pages (CPU/extraction bound)

| metric              | v1 (shipped)   | v2 (this tree) |
|---------------------|----------------|----------------|
| wall seconds        | **14.10**      | 14.77          |
| records exported    | 801            | 801            |
| records/sec         | 56.80          | 54.23          |
| raw bytes (input)   | 5,005,721      | 5,005,721      |
| exported bytes      | 4,863,264      | 4,405,491      |
| peak RSS            | 104.3 MB       | 105.7 MB       |

v2 pays **≈5% wall-time overhead** for the additional per-record work it now
performs: credential redaction, safety filtering, quality scores (relevance /
completeness / clarity / depth / structure), near-dup Jaccard, task-schema
conversion + validation, and the separate provenance sidecar. The exported
payload is **9% smaller** because clean rows no longer carry inline crawler
metadata (provenance lives in `provenance-*.jsonl`).

## Scenario B — 1 ms simulated RTT, 600 pages

| metric           | v1    | v2    |
|------------------|-------|-------|
| wall seconds     | 10.31 | 11.56 |
| records exported | 601   | 601   |
| records/sec      | 58.28 | 51.99 |

Same conclusion as A: v2 trades ~12% wall time on this short synthetic run for
its extra verification work; the adaptive tuner had too little wall time
(≈11 s, one 5 s window) to ramp concurrency materially.

## Scenario C — 25 ms simulated RTT, 600 pages (correctness matters most)

| metric           | v1 (shipped)             | v2 (this tree) |
|------------------|--------------------------|----------------|
| records exported | **1 of 601 (bug)**       | **601**        |
| wall seconds     | 2.10 (exited prematurely)| 10.08          |
| tuner decisions  | n/a                      | 1              |

**Finding:** v1's crawl loop checks `active == 0 and frontier_pending() == 0`
but never tracks `active` — with per-request latency ≳25 ms it observes an
empty frontier while the first page is still in flight and shuts the crawl
down after a single record. The same defect existed in this tree until this
benchmark exposed it; the worker now increments/decrements an in-flight guard
(`crawler.py`), and the run above shows all 601 pages exported.

## Honest conclusions

1. **Correctness:** v2 fixes a premature-crawl-termination race that silently
   destroyed output under network latency (1/601 → 601/601 records).
2. **Throughput:** on this 2-CPU synthetic fixture v2 is **5–12% slower per
   equal workload** because it performs substantially more verification per
   record (redaction, scoring, syntax, schema validation, provenance split).
   No throughput *improvement* claim is made where none was measured.
3. **Memory:** peak RSS is at parity (≈100–106 MB both trees).
4. **Lean exports:** clean training rows are ~9% smaller; raw/cleaned stage
   bytes grow slightly (more checks retain their own artifacts).
5. Where v2's performance machinery pays off — adaptive ramping under sustained
   latency, micro-batch extraction on CPU-heavy payloads, GPU paths — needs
   longer or heavier runs than this fixture; those knobs are exercised by
   `tests/test_tuning.py` and `tests/test_runtime.py` instead.

Raw result JSONs: `/tmp/bench-{old,new}.json`, `/tmp/bench-{old,new}-lat1.json`,
`/tmp/bench-new-lat.json` (regenerate with the commands above).
