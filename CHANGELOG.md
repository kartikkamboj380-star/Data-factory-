# Changelog

## 0.3.0 (2026-12-21)

**General-topic planner, more real connectors, streaming HF rows, honest
hardware profiles.**

### Added
- `datafactory create` UX: `--topic --target-size --language --record-types
  --difficulty --quality --hardware --max-ram-mb --format --output`; `plan`
  dry-run (plan + resource estimate, no collection); `doctor` hardware report.
- General topic planner: subject taxonomies (~15 domains) + generic fallback
  (topic nouns + generic axes), per-subtopic byte budgets, record-type and
  difficulty parsing from natural-language instructions.
- GitLab provider (REST API v4 project search + READMEs; `GITLAB_TOKEN`
  optional; self-hosted via `base_url`), crates.io / NuGet / Maven Central
  registry providers with language-aware selection.
- Hugging Face provider streaming rows via the datasets-server rows API
  (incremental pages, offset cursors, gated-dataset fallback to cards,
  `HF_TOKEN` support).
- Local provider: JSONL, JSON, CSV/TSV and Parquet inputs (row-group
  streaming with pyarrow), instruction+output pair records.
- `NOT_CHECKED` quality state; nested `source{}`/`quality{}` and
  `prompt`/`content` fields in exported records.
- Prompt-injection detection (weighted multi-signal, quarantine on threshold).
- Hardware module: `HardwareProfile.detect`, collection budgets (disk ≤
  min(3×target, 60% free), RAM ≤ 70% available), honest GPU reporting via
  nvidia-smi, `doctor` command, orchestrator auto-tuning (batch size default
  only; explicit config wins).
- Run identity: `run_id`, engine version, git commit in every manifest;
  complete effective-config sidecar (`effective_config.json`).
- Coverage report (per-subtopic records vs budgets) and shortfall report with
  concrete next steps when the target is missed.
- Optional integrations, all measured and opt-in: trafilatura extractor
  (preferred when installed), DataTrove adapter (`datatrove_read_jsonl`),
  DuckDB SQL analytics (`duckdb_quality_report`). Extras `web`, `hf`,
  `datatrove`, `duckdb`, `gpu`, `review` split from base.
- `datafactory/integrations.py` with graceful `IntegrationUnavailable` errors.
- Version consistency: package and `datafactory.__version__` both 0.3.0.

### Changed
- Web extraction prefers trafilatura (measured 1.3 ms/doc vs 2.7 ms for the
  built-in readability-lite on the same fixtures; code blocks and boilerplate
  behavior equal) and falls back gracefully when the extra is absent.
- DataTrove deliberately NOT default: JsonlReader measured 0.122 s/10k docs
  vs 0.031 s plain json.loads loop on this 2-CPU sandbox.
- Provider registry selection prunes other-language registries (Rust plans
  get crates.io, Java plans get Maven, .NET plans get NuGet).
- Tests: 126 → 157 (provider fixtures, HF streaming pagination/gating,
  hardware, planner taxonomies, local structured formats, prompt injection,
  nested export schema, integrations, effective config).

## 0.2.0 (2026-12-21)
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
