# Evaluation calibration — the gold set and what it measures

The evaluation stage decides, for every candidate record, whether it enters
the export, is quarantined with a reason, or is left pending. Those decisions
are themselves software and can regress silently. The gold evaluation set
(`datafactory/quality/golden.py`) measures them the way a benchmark measures
speed: a versioned, hand-labelled sample, run offline and deterministically,
with numbers reported per gate.

## What it contains

`GOLD_VERSION 1.0.0` — 36 original, hand-written cases across 14 gates:

| Gate | Positive (must pass) | Negative (must fail) |
|---|---|---|
| structure | prose, fenced code | too-short text, repeated-line fetch loops |
| encoding | accented unicode | mojibake above the replacement-ratio floor |
| boilerplate | content with light chrome | pure navigation/cookie page |
| spam | text that mentions "free software" | marketing call block |
| relevance | on-topic Python prose | recipe text (off-topic) |
| language | English prose for `["en"]` | Spanish / Hindi for `["en"]`, code-only honesty |
| contamination | tutorial mentioning Hugging Face | dataset/model card |
| prompt_injection | security *discussion* | "ignore previous instructions" block |
| stale (Python 2) | prose discussing py2 history | `print`/`xrange` statement code |
| safety | discussing why `rm -rf /` is dangerous | recommending it as a cleanup step |
| dedup exact | first arrival | identical second arrival |
| dedup near | a genuinely different valid answer | ~90% similar paraphrase |
| verdict | code passes syntax (LIKELY), corroboration (VERIFIED) | syntax error (INVALID), planted contradiction (UNCERTAIN) |
| policy | MIT-licensed chunk admitted | unknown license, NoDerivatives license |

## What is measured

Per gate: precision, recall, false accepts (a bad record judged good — the
error that ships wrong training data), false rejects (a good record thrown
away), and exact-reason match. Plus overall accuracy.

```
datafactory benchmark --gold            # JSON report to stdout
datafactory benchmark --gold --out r.json
```

CI (`tests/test_gold_eval.py`) asserts the floors: **0 false accepts on
every gate**, precision/recall ≥ 0.9 per gate, overall accuracy ≥ 0.95, and
verdict honesty (VERIFIED only with corroboration, contradiction →
UNCERTAIN, syntax error → INVALID).

## Current measurement (v0.5.0, gold v1.0.0)

- accuracy **1.000** — 36/36 exact
- false accepts **0**, false rejects **0**
- verdict gate: INVALID / UNCERTAIN / VERIFIED / LIKELY all match expectation

## Limitations (honest scope)

- 36 cases is a *smoke* sample, not a statistical audit: floors in CI are
  regression alarms, not evidence of 100% real-world quality. A stratified
  manual audit over live exports remains the only way to estimate true
  field precision/recall, and it should report its sample size and
  confidence — see `docs/QUALITY_AUDIT.md` for the 205-record audit
  performed for PR #7.
- Gold cases are original sentences written for this repository; they can
  drift from the distribution of real crawled pages. New failure patterns
  found in live runs should become gold cases (with a `GOLD_VERSION` bump
  in the same commit).
- The gate configurations used by the runner (thresholds, keyword lists)
  mirror the pipeline defaults; if you change defaults materially, re-run
  `datafactory benchmark --gold` and review any misses before merging.
