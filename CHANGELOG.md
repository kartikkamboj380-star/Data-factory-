# Changelog

## 0.2.0 — Quality & Trust upgrade

### Added
* **Structured record system** (`extract/structuring.py`, `schemas.py`):
  documents are split into typed records (`coding_qa`, `qa`, `code`,
  `docs_chunk`, `gk`, `math`, `mcq`, …) with validated `fields`,
  content-derived `topic`/`subtopic` labels and difficulty estimates.
  Versioned schemas (`schema_version 2.0`) validate every export; adapters
  export `chat` and `instruction/input/output` formats.
* **Quality states + policy** (`records.py`, `quality/policy.py`): `VERIFIED` /
  `LIKELY` / `UNCERTAIN` / `INVALID`(=REJECTED) / `NOT_RUN`;
  `--quality strict|balanced|fast` with a single export acceptance gate.
  Strict mode exports only VERIFIED records and quarantines everything else
  with reason codes.
* **Code verification** (`quality/code_verify.py`): Python AST syntax checks +
  conservative undefined-name scan; optional sandboxed execution in a
  resource-limited subprocess; honest `NOT_RUN` for languages without a parser
  (optional `tree-sitter-languages` extra adds real parsing).
* **Metrics registry** (`report/metrics.py`): per-stage ledgers with arithmetic
  invariants, atomic `metrics.json`, and final reconciliation by recounting
  the actual export files.
* **Contamination checks** (`clean/quality_checks.py`): dataset-card /
  model-card / promotional / SEO keyword-stuffing detection (conservative,
  multi-signal).
* **Safe archives** (`collect/archive_safe.py`): streaming downloads with gzip
  trailer validation, checksum support, sandboxed tar extraction (path
  traversal, symlink, file-count and byte caps); GitHub provider now collects
  repo archives with cache + retry + README-API fallback (fixes the historical
  `EOFError` crash).
* **License normalization** (`licensing.py`): SPDX ids, name forms, compound
  expressions and license-text fingerprints; family classification;
  license report in the manifest; unknown licenses quarantined in strict mode.
* **Secrets scanning** (`quality/code_verify.py: scan_and_redact_secrets`):
  credentials are redacted before export and flagged.
* **Content-addressed cache** (`storage/cache.py`) with hard budget + eviction;
  `cleanup` CLI command; retention policy (`retention.keep_raw`,
  `retention.keep_intermediate`) applied automatically after successful export;
  disk-headroom guard before runs.
* **New CLI commands**: `inspect`, `validate`, `benchmark`, `cleanup`; new
  flags: `--quality`, `--language`, `--region`, `--keep-raw`,
  `--keep-intermediate`, `--cache-dir`, `--max-cache-size`, `--adapter`.
* **New provider**: `local` (offline files/directories, include/exclude globs).
* **Planner upgrades**: GK dataset type, India/region context, natural-language
  scope (`--language hi,en`), short topic labels, subtopic coverage plans,
  language→dataset-type inference.
* **Benchmarks** (`benchmark.py`, `BENCHMARKS.md`): reproducible local
  benchmark with standard/fast/strict profiles.
* **CI**: GitHub Actions matrix (3.10–3.12) + pip-audit + detect-secrets.
* **Docs**: `BENCHMARKS.md`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`,
  `.env.example`; README and architecture/configuration docs rewritten.

### Fixed (regression-tested)
* Dataset-card contamination leak (R1), near-duplicate code-example leak (R2),
  unstructured single-blob records (R3), prompt-copying `topic` field (R4),
  GitHub truncated-archive `EOFError` (R5), report/counter disagreement (R6),
  non-VERIFIED records in VERIFIED exports (R7), license-unknown records
  marked VERIFIED (R8).

### Changed
* Export schema is now the canonical v2 view (`schemas.export_view`) with
  `record_type`, `fields`, `subtopic`, `difficulty`, `region`,
  `verification_evidence`, `schema_version`.
* `UNCERTAIN` for "primary source without license" downgraded to `LIKELY`
  (strong evidence, incomplete provenance) — strict mode quarantines it.
* Stage files deleted after successful export unless
  `--keep-raw`/`--keep-intermediate` (verified stage + export are always kept).

## 0.1.0 — initial public engine
* async provider/crawler engine (pypi, npm, github, huggingface, common crawl,
  docs, web), MinHash dedup, corroboration verifier, sharded exports with
  manifest, sqlite checkpoints with pause/resume, LLM tool-calling planner.
