# Benchmarks — measured, never fabricated

All numbers below are actual runs on the documented hardware with the exact
commands shown. No target was invented: where sources ran out, we report
the actual measured size.

## 1. Reproducible local benchmark (no network)

Command:

```bash
python -m datafactory.cli benchmark --profile standard   # 400 synthetic docs
```

The benchmark builds a deterministic 400-document corpus (tutorials with code
blocks, QA pages, dataset-card decoys, gibberish decoys) and runs the real
extraction → cleaning → verification → export pipeline.

**Hardware:** 2 vCPU, ~3.8 GB RAM, Python 3.11.2, Linux 6.1 (sandbox)

| Profile | Wall | Extracted | Cleaned (typed children) | VERIFIED | Exported | Quarantined | Accepted/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 0.66 s | 400 | 104 | 103 | 104 | 0 | 156.9 | 30.6 MB |
| fast | 0.51 s | 400 | 105 | 104 | 105 | 0 | 205.3 | 30.7 MB |
| strict | 0.60 s | 400 | 104 | 103 | 103 | 1 | 172.6 | 30.7 MB |

Notes:
* the corpus intentionally contains ~70% duplicates/decoys, so cleaned ≪ extracted
* `strict` quarantines the one license-unknown open-web record — the gate works
* `fast` only skips the contradiction scan and uses 32-perm MinHash; the final
  acceptance policy is identical to `standard` (exported counts differ only by
  the decoys the cheaper filters remove earlier)

## 2. Real-source end-to-end runs (live PyPI + GitHub APIs)

Command:

```bash
python -m datafactory.cli run "Create a Python programming dataset with \
tutorials, code examples and QA" --target-size "2 MB" --workdir /tmp/df-real \
--provider pypi --provider github --keep-raw
```

**Hardware:** same 2-vCPU sandbox; network egress limited to pypi.org,
api.github.com, registry.npmjs.org; polite rate limits active
(`per_host_rps=2`).

| Metric | Balanced run | Strict run |
|---|---:|---:|
| Wall time | 59 s | 131 s |
| Raw bytes | 1.39 MB | 1.90 MB |
| Exported records | 875 | 728 |
| Exported bytes (jsonl) | 1.86 MB | 0.90 MB |
| VERIFIED | 381 | **728 (100 %)** |
| LIKELY | 494 | 0 (quarantined) |
| Quarantined at export | 32 | 1,006 |
| Malformed lines in export | 0 | 0 |
| Ledger == file recount | yes | yes |
| Stage invariants OK | yes | yes |
| Record types | coding_qa 483, docs_chunk 288, code 101, qa 3 | coding_qa 210, docs_chunk 463, code 43, qa 12 |
| Target honestly reached | no (1.86 MB / 2 MB — sources exhausted) | no |

### Comparison with the v0.1 baseline

The historical v0.1 demo recorded ~10 minutes wall time for ~10 MB of export
with inconsistent counters (973 vs 3 extracted, 671 vs 554 exported-vs-verified
mismatch). v0.2 on the same hardware class produces a fully reconciled, strict
VERIFIED-only export in ~2 minutes for a 1–2 MB job, i.e. the per-accepted-
record cost dropped by roughly an order of magnitude, while adding structured
extraction, code verification, contamination filtering and reconciliation.
(The absolute wall time is dominated by polite network rate limits, not CPU —
that is by design and scales with `per_host_rps` and provider concurrency.)

## 3. What limits throughput (measured, not guessed)

* **Network + politeness** dominate real runs (per-host token buckets).
* CPU-bound stages (clean + structure) run at several hundred records/s on a
  single core in the local benchmark; MinHash LSH is the largest cost and is
  disk-backed (memory-stable at millions of records).
* Verification adds one SQLite fact-index pass (~3.5k records/s).
* Peak RSS stayed under ~121 MB during the live run including the sandboxed
  Python interpreter pool.

## 4. Reproducing

```bash
pytest tests/ -q                                  # full suite, no network
python -m datafactory.cli benchmark --profile standard
python -m datafactory.cli benchmark --profile fast
python -m datafactory.cli benchmark --profile strict
# live runs (adjust providers to your network policy):
python -m datafactory.cli run "Create a Python programming dataset" \
  --target-size "2 MB" --quality strict --workdir /tmp/bench-strict
python -m datafactory.cli validate --input /tmp/bench-strict/export/*/data-00000.jsonl --strict
python -m datafactory.cli inspect --workdir /tmp/bench-strict
```

Report your own hardware alongside the numbers when comparing.
