# DATA FACTORY

**Autonomous, quality-first training-data factory — any subject, strict verification, honest reports.**

DATA FACTORY turns a plain-English instruction into a real, verified, deduplicated dataset:

```
"Create a 500 MB Python dataset from beginner to advanced"
"Create an Indian GK dataset in Hindi and English"
"Create a world history question-answer dataset"
"Create a C# dataset covering .NET, OOP and LINQ"
```

It plans the collection strategy, discovers permitted public sources, crawls/downloads
them, extracts **structured training records** (not text blobs), cleans errors,
detects duplicates, verifies quality with explicit evidence, and exports a
sharded dataset with a reconciled manifest — reporting only measured numbers.
Quality always beats target size: nothing unverified is ever silently labeled
correct, and nothing is padded to hit a quota.

---

## What is new in v0.2 (quality & trust upgrade)

| Area | Upgrade |
|---|---|
| **Structured records** | Documents are split into typed records (`coding_qa`, `qa`, `code`, `docs_chunk`, `gk`, `math`, `mcq`, …) with fields (`instruction`, `code`, `explanation`, `question`, `answer`), validated against versioned schemas before export. `topic`/`subtopic` labels come from content — **never** the user prompt. |
| **Quality states** | `VERIFIED` / `LIKELY` / `UNCERTAIN` / `INVALID` (=REJECTED) / `NOT_RUN` with per-decision reason codes and machine-readable `verification_evidence`. |
| **Strict mode** | `--quality strict` exports **only VERIFIED records** (single acceptance gate + license policy + schema validation). Quarantined records are counted with reasons, never silently dropped. |
| **Code verification** | Python: AST syntax checks + conservative undefined-name scan (always); optional sandboxed execution in a resource-limited subprocess (`RLIMIT_CPU/AS/NPROC`, isolated `-I -S` interpreter) — untrusted code never runs in-process. Other languages: honest `NOT_RUN` unless the optional `tree-sitter` extra is installed. |
| **Multi-stage dedup** | exact content hash → normalized-text hash → task-content keys (instruction+code / question+answer) → MinHash+LSH near-dup → final export pass. Duplicate clusters carry `duplicate_of` provenance. Different *valid* solutions are preserved, not merged. |
| **Contamination filter** | dataset cards, model cards, benchmark ads, promotional/SEO text and keyword stuffing are rejected with conservative multi-signal evidence. |
| **Trustworthy counters** | one authoritative metrics registry with per-stage ledgers and arithmetic invariants (`in == accepted+rejected+quarantined+skipped`); the final export is **recounted from the actual files** and compared to the ledger before the manifest is written. `metrics.json` (atomic + checksummed) ships with every export. |
| **GitHub archive fix** | repo tarballs stream to disk, gzip completeness is verified (the historical `EOFError: Compressed file ended before the end-of-stream marker was reached` is now a reported, retried, degraded path), extraction is sandboxed (path traversal / symlink / size caps), and archives are cached content-addressed. |
| **License hygiene** | SPDX normalization (exact ids, name forms, compound expressions, license-text fingerprints), family classification (permissive/copyleft/non-commercial/unknown), strict quarantine for unknown licenses, license report per export. |
| **Secrets safety** | API keys/tokens/private keys found in content are redacted before export and flagged; `.env.example` documents every variable as a placeholder. |
| **Storage** | retention policy deletes raw/intermediate stages after a successful export (`--keep-raw` / `--keep-intermediate` to override), content-addressed cache with hard budget + LRU eviction, `cleanup` command, disk-headroom guard before a run starts. |
| **New CLI** | `inspect` (recount export files, schema-validate, storage by stage), `validate --input x.jsonl --strict`, `cleanup`, `benchmark --profile {standard,fast,strict}`, plus `--quality`, `--language hi,en`, `--region IN`, `--adapter chat|instruction_io` on `run`. |
| **New provider** | `local` — offline collection from user-provided files/directories (include/exclude globs, size caps). |

---

## Installation

Requires **Python ≥ 3.10** (tested on 3.11). CPU-only; no GPU needed.

```bash
git clone <repo-url> Data-factory-
cd Data-factory-
pip install -r requirements.txt      # httpx, beautifulsoup4, lxml, PyYAML
pip install pyarrow                  # optional: parquet export
pip install tree-sitter-languages    # optional: syntax checks for non-Python code
pip install -e .                     # installs the `datafactory` command
```

For development:

```bash
pip install pytest pytest-asyncio
pytest tests/ -q                     # 126 tests, no external network needed
```

---

## Quick start

```bash
# 1. write a default config (optional)
datafactory init --path config/default.yaml

# 2. list the built-in data sources
datafactory providers

# 3. run a job
datafactory run "Create a 500 MB Python programming dataset" \
    --target-size "500 MB" --quality strict

# inspect / validate / clean up afterwards
datafactory inspect --workdir workdir
datafactory validate --input workdir/export/<dataset>/data-00000.jsonl --strict
datafactory cleanup --workdir workdir --safe

# watch progress, then read the report
datafactory status --workdir workdir
datafactory report --workdir workdir
```

More real commands:

```bash
datafactory run "Create an Indian GK dataset in Hindi and English" \
    --language hi,en --region IN --target-size "200 MB"
datafactory run "Create a C# dataset covering .NET, OOP, LINQ and debugging" \
    --quality strict --target-size "300 MB"
datafactory run "Build a mixed instruction dataset" --adapter chat     # fine-tuning format
datafactory run "Collect from local files" --provider local \
    --workdir local-job          # set collect.cache_dir/provider paths in config
```

Pause any running job with **Ctrl+C** (SIGINT) — it checkpoints and exits.
Resume later with `datafactory resume --workdir workdir`.

### Quality profiles

| Profile | Final export contains | Early filters | Strict guarantee |
|---|---|---|---|
| `strict` | **VERIFIED only** (schema-valid, license known) | full suite | yes — quarantine with reasons |
| `balanced` (default) | VERIFIED + LIKELY | full suite | fast mode never weakens the gate |
| `fast` | VERIFIED + LIKELY (same gate as balanced) | cheaper (no contradiction scan, 32-perm MinHash) | acceptance unchanged |

`fast` only makes early filters cheaper — **it never silently weakens the final
acceptance policy**. If a requested dataset type cannot be fully verified
automatically (e.g. code in languages without a parser), those records are
marked `NOT_RUN`/`LIKELY` and strict mode quarantines them instead of
pretending they were verified.

### Demonstration (real sources)

```bash
datafactory run \
  "Create a 100 MB Python programming dataset containing beginner-to-advanced \
programming knowledge, source code, tutorials, questions, answers and examples" \
  --config config/demo.yaml
```

It collects from the **PyPI JSON API** and the **GitHub REST API** — public,
documented, permitted APIs — then cleans/verifies/exports with a manifest.

**Recorded v0.2 strict run** (2-CPU / 3.8 GB sandbox, 131 s wall time,
live network with polite rate limits):

```
raw 1.9 MB → extracted → cleaned → verified
strict export: 373 records, 903.49 KB — all VERIFIED, 0 malformed lines
ledger == writer count == file recount (reconciled=true)
invariants OK (per-stage in == accepted + rejected + quarantined + skipped)
```

**Recorded v0.2 balanced run** (2-CPU sandbox, 59 s wall time):

```
export: 875 records, 1.86 MB | VERIFIED 381, LIKELY 494, quarantined 32
record types: coding_qa 483, docs_chunk 288, code 101, qa 3
licenses (normalized): MIT 330+104, Apache-2.0 157, BSD-3-Clause 17, unknown 107
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for reproducible local benchmark numbers
and [`demos/`](demos/) for the archived v0.1 reports.

> **Environment note:** the build sandbox only allows egress to PyPI, GitHub
> and npm, so recorded runs use those sources. Every other provider (web
> crawl, search engines, Common Crawl, Hugging Face, local files) is fully
> implemented and activates automatically when its hosts are reachable.

---

## Architecture

```
instruction ──► planner (deterministic parse; optional LLM tool-call refinement)
                    │  Plan: topic label · type · subtopics · providers · policy
                    ▼
┌────────────────── ORCHESTRATOR (async, checkpointed) ──────────────────┐
│  provider tasks (pypi│npm│github│hf│cc│docs│web│local) ─► bounded queue │
│        │                                               │ backpressure  │
│        ▼                                               ▼               │
│   raw stage ◄── download (robots, rate-limit, retries, byte caps)      │
│        ▼  extract (readability-lite HTML / JSON API / markdown)        │
│   extracted stage                                                      │
│        ▼  clean batches (dedup LSH · encoding · spam · contamination…) │
│        ▼  structure (documents → typed records + topic labels)         │
│   cleaned stage  +  rejected store  +  corroboration index (sqlite)    │
│        ▼  verify (verdicts + evidence; code checks; corroboration)     │
│   verified stage                                                       │
│        ▼  export (policy gate + schema validation + final dedup pass)  │
│        ▼  recount files → reconcile ledger → metrics.json + manifest   │
│   export/<name>/{data-*, metrics.json, manifest.json, hf/}             │
└────────────────────────────────────────────────────────────────────────┘
         ▲
         └── JobState (sqlite): phase · counters · frontier · provider
             cursors · processed URLs · events  → pause/resume/recovery
```

Module layout (each concern isolated and independently upgradeable):

```
datafactory/
├── cli.py                 # run · resume · status · report · inspect · validate
│                          # benchmark · cleanup · providers · init
├── benchmark.py           # reproducible local benchmark (no network)
├── schemas.py             # versioned record-type schemas + validation + adapters
├── licensing.py           # SPDX normalization + family classification
├── config.py              # layered config: defaults → YAML → env → CLI
├── records.py             # canonical Record (typed fields + quality states)
├── agent/                 # planner · llm (optional) · tools · orchestrator
├── discovery/             # provider registry: pypi npm github hf cc docs web local
├── collect/               # fetcher · ratelimit · robots · crawler · sitemap
│                          # archive_safe (streaming + sandboxed extraction)
├── extract/               # html readability · JSON APIs · structuring (typed records)
├── clean/                 # pipeline · dedup (MinHash LSH + task keys) · quality checks
├── quality/               # verifier · code_verify (AST + sandbox) · policy (profiles)
├── storage/               # stage writers · checkpoint · cache (content-addressed)
├── export/                # writers (canonical + adapters) · manifest (reconciled)
└── report/                # live progress · markdown report · metrics · inspect
```

Design details: [`docs/architecture.md`](docs/architecture.md) ·
Configuration reference: [`docs/configuration.md`](docs/configuration.md) ·
Benchmarks: [`BENCHMARKS.md`](BENCHMARKS.md) ·
Changelog: [`CHANGELOG.md`](CHANGELOG.md) ·
Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## Regression guarantees

Every defect observed in the original engine's 10 MB run has a dedicated
regression test (`tests/test_regression_known_issues.py`):

| # | Historical defect | Fix + test |
|---|---|---|
| R1 | Hugging Face dataset-card text leaked into the dataset | `check_contamination` (multi-signal, conservative); genuine technical READMEs are kept |
| R2 | Two near-duplicate linked-list reversals both exported | task-content dedup keys + MinHash near-dup on structured children; different valid algorithms preserved |
| R3 | instruction/code/explanation embedded in one `content` string | typed records with validated `fields` |
| R4 | `topic` repeated the whole user prompt | content-derived short topic labels; prompt stays in job metadata |
| R5 | GitHub provider crashed with `EOFError` on truncated archives | streaming download + gzip trailer validation + safe retry + README-API fallback (tested against a live truncated server) |
| R6 | Report totals disagreed (973 vs 3; 671 vs 554) | single metrics registry, arithmetic invariants, file recount reconciliation (asserted in tests) |
| R7 | Non-VERIFIED records entered VERIFIED exports | strict profile = single acceptance gate (tested end-to-end) |
| R8 | License-unknown records marked VERIFIED | verifier caps at LIKELY; strict policy quarantines `license_unknown` |

---

## Dataset types & schemas

`programming` · `qa` · `instruction` · `conversational` · `reasoning` ·
`educational` · `math_science` · `technical_docs` · `gk` · `general`

Detected automatically from the instruction (see `datafactory/agent/planner.py`).
Language keywords (`python`, `c#`, `javascript`, `c++`, …) steer both source
selection and relevance filtering. Each record carries `record_type`,
`schema_version`, structured `fields`, `topic`/`subtopic`, `difficulty`,
`language`, `region`, license and full provenance. Export adapters convert to
`chat` messages or `instruction/input/output` without mixing provenance into
model-facing text.

Example exported record (canonical v2 schema):

```jsonc
{
  "id": "9f2c…", "record_type": "coding_qa", "schema_version": "2.0",
  "text": "…(canonical combined content)…",
  "fields": { "instruction": "How to reverse a linked list…",
              "code": "def reverse_list(head): …",
              "code_language": "python", "explanation": "…" },
  "topic": "How to reverse a linked list", "subtopic": "",
  "difficulty": "intermediate", "language": "en",
  "source_url": "https://…", "source_provider": "github",
  "license": "MIT", "verdict": "VERIFIED",
  "verdict_reasons": ["primary_source_complete_provenance"],
  "verification_evidence": [{"validator": "syntax_check", "status": "PASS", …}]
}
```

If the target size cannot be reached, the run still finishes successfully and
the report states the **actual** size plus the measured reason — the system
never pads with duplicates or filler text.

---

## Configuration

Layered: built-in defaults → `config/*.yaml` → environment
(`DATAFACTORY_SECTION__KEY=value`) → CLI flags. The most important knobs:

| Key | Default | Meaning |
|---|---|---|
| `quality_profile` | `balanced` | `strict` exports VERIFIED only |
| `target_size` | `100 MB` | collection stops when **cleaned** bytes reach it |
| `collect.max_raw_bytes` | `20 GB` | hard disk-safety ceiling |
| `collect.max_cache_bytes` | `2 GB` | content-addressed cache budget |
| `retention.keep_raw` | `false` | keep raw stage after successful export |
| `quality.near_dup_threshold` | `0.85` | MinHash Jaccard duplicate bar |
| `quality.code_verification` | `true` | static code checks |
| `quality.execute_code_tests` | `false` | opt-in sandboxed execution |
| `quality.min_relevance` | `0.03` | topic-overlap floor |
| `export.formats` | `[jsonl]` | jsonl/json/csv/txt/parquet |
| `export.adapter_format` | `""` | `""` \| `chat` \| `instruction_io` |
| `languages` / `region` | `""` | natural-language scope / regional context (e.g. `hi,en`, `IN`) |
| `network.per_host_rps` | `2.0` | polite per-host rate limit |
| `llm.enabled` | `false` | optional LLM plan refinement |

See [`docs/configuration.md`](docs/configuration.md) for the full list.

## LLM integration (optional)

DATA FACTORY runs fully without a model. To let a model refine the plan via
real tool calls:

```yaml
llm:
  enabled: true
  provider: openai_compat     # or: ollama
  base_url: http://localhost:11434/v1
  model: qwen2.5:14b
  api_key_env: DATAFACTORY_API_KEY
```

The model only touches the *plan* through implemented tools — crawling,
cleaning, storage and verification are ordinary code. An LLM is never the sole
correctness gate for records.

## Compliance & ethics

- Honors `robots.txt` (on by default), per-host rate limits and crawl delays
- Uses documented public APIs only; never authenticates as a user, never
  bypasses paywalls, CAPTCHAs or anti-bot controls
- Licenses normalized to SPDX; **unknown licenses are quarantined by default
  in strict mode**, not guessed; license family report included per export
- Secrets (API keys, tokens, private keys) are detected and redacted before
  export; never printed to logs; `.env.example` contains placeholders only
- Downloaded content is treated as untrusted *data*: prompt-injection-safe
  processing, no instructions from content are followed, untrusted code runs
  only in a resource-limited sandbox (or not at all)
- You are responsible for complying with the terms of the sources you enable

## Tests

```bash
pytest tests/ -q            # 126 tests: unit + integration (local HTTP fixtures)
```

Covered: all regression cases (R1–R8), structured extraction, code
verification + sandbox, schemas + adapters, quality policy gates, metrics
invariants + file reconciliation, archive safety (truncation, traversal,
symlinks, checksums), content-addressed cache, local provider, benchmark
consistency, retention cleanup, resume idempotence, crawler/robots/sitemap
against a local server, and full pipeline runs including budget-stop.

## License

MIT
