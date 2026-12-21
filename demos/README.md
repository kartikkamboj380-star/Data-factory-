# Demonstrations

This directory records end-to-end runs of DATA FACTORY against **real,
public, permitted sources**.

## Run 1 — smoke test (PyPI, small)

```bash
datafactory run "Create a Python programming dataset with tutorials and examples" \
  --config config/smoke.yaml
```

Result: see `smoke-report.md` (12 packages → verified/exported dataset with
manifest + checksums).

## Run 2 — pause / resume (PyPI, live SIGINT)

```bash
datafactory run "Create a Python programming dataset" --config config/pause-test.yaml
# ... SIGINT after ~12s ...
datafactory resume --config config/pause-test.yaml
```

Result: 40 records checkpointed at pause, skipped idempotently on resume
(`skipped_resume=40`), final export with zero duplicate ids.

## Run 3 — main demonstration (100 MB, PyPI + GitHub + npm) ✅ target reached

```bash
datafactory run \
  "Create a 100 MB Python programming dataset containing beginner-to-advanced \
programming knowledge, source code, tutorials, questions, answers and examples" \
  --config config/demo.yaml
```

Sources: PyPI JSON API (package documentation), GitHub REST API
(star-ranked repository READMEs, license-aware), npm registry (READMEs).

**Result** (see `demo-report.md` + `demo-manifest.json`):

| metric | value |
|---|---|
| target | 100 MB |
| exported (primary jsonl) | **102.30 MB — target reached** |
| exported (jsonl + parquet) | 136.51 MB |
| records exported | 7,706 |
| raw → extracted → cleaned → verified | 198.03 → 165.78 → 105.17 → 105.45 MB |
| rejected during cleaning | 1,749 (656 near-dup, 76 exact-dup, 678 too-few-words, 219 link-stuffed, 162 off-topic, …) |
| verification | VERIFIED 6,811 (337 cross-source corroborated) · UNCERTAIN 895 · INVALID 0 |
| sources | pypi 4,221 · npm 2,399 · github 1,086 |
| licenses | MIT 3,543 · Apache 833 · BSD 27 · unknown 875 · … (per-record) |
| pause/resume skips | 4,098 already-processed items skipped without refetching |
| SHA-256 checksums | verified against manifest |

A subsequent identical run re-executed idempotently and produced the same
7,706 records with zero duplicates.

### Environment scope

The build sandbox allows outbound traffic only to `pypi.org`,
`github.com` / `api.github.com` / `codeload.github.com` and
`registry.npmjs.org`. The generic web crawler, search-engine discovery,
Common Crawl and Hugging Face providers are fully implemented and are
exercised by the automated tests (local fixture site for the crawler);
they activate automatically when their hosts are reachable and otherwise
degrade gracefully with an explicit note in the run report.
