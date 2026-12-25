# DATA FACTORY

![DATA FACTORY — dataset pipeline: sources, NLP understanding, quality filtering, clean data plus provenance](assets/readme-hero.png)

*A dataset builder that understands a plain-language request, collects real
material from permitted sources, and ships a clean dataset with the provenance
file to back it up.*

I built this because the datasets I wanted did not exist in the shape I needed,
and the ones that did exist came with no way to check where the rows came from.
DATA FACTORY takes a request such as:

```
"I want Python data beginner to advanced."
"Python ka beginner se advanced data collect karo."     # Hinglish
"मुझे पायथन का डेटा चाहिए"                              # Hindi (Devanagari)
"Create C# data for beginners to advanced"               # C#, not Python
"I need Rust coding Q&A, not general Rust news."
```

It plans the collection strategy (a **versioned, validated structured plan**),
discovers permitted public sources, crawls/downloads them, extracts **structured
training records** (not text blobs), cleans errors, detects duplicates, verifies
quality with explicit evidence, and exports a **clean dataset plus a separate
provenance file** with a reconciled manifest — reporting only measured numbers.
Quality always beats target size: nothing unverified is ever silently labeled
correct, and nothing is padded to hit a quota.

---

## How it works

![DATA FACTORY pipeline: request, local NLU, plan, discovery, collection, extraction, cleaning, verification, export, quarantine](assets/data-factory-workflow.svg)

![Clean data rows and provenance rows kept in separate files joined by record id](assets/data-provenance-separation.svg)


```mermaid
flowchart LR
  A[Request text] --> B[L1 language id<br/>script + lexicon]
  B --> C[L2 normalize<br/>disclosed spelling]
  C --> D[L3 topic ontology<br/>synonyms + fuzzy]
  D --> E[L4 slots + confidence]
  E --> F{L5 JSON contract<br/>valid?}
  F -- no --> G[clarify / record fallback]
  F -- yes --> H[plan: providers, seeds, budgets]
  H --> I[collect: robots, rate limits,<br/>ETag cache]
  I --> J[extract + structure]
  J --> K[quality gates,<br/>dedup, difficulty evidence]
  K --> L[data-*.jsonl<br/>content only]
  K --> M[source-*.jsonl<br/>provenance]
  K --> N[quarantine.jsonl<br/>+ reasons]
  L --> O[canonical ledger]
  M --> O
  N --> O
  O --> P[inspect = metrics = manifest<br/>report]
```

## What is new in v0.8

**Request understanding is now a real local NLP layer, not a keyword matcher
called AI.** `datafactory/agent/nlu/local/` runs five layers — language
identification (Unicode script + romanized-Hindi lexicon, optional fastText),
normalization with *disclosed* spelling correction, a versioned topic/subtopic
ontology with synonyms, intent+slot extraction with per-field confidence, and a
strict JSON contract that must validate before providers are touched. The LLM
adapter from v0.7 stays available behind `ai.enabled`; with no API key the
planner reports `mode: "local_nlu"` and `llm_used: false`.

**Measured on `data/nlu_requests.jsonl` (236 labelled requests, EN/Hindi/
Hinglish/typos/ambiguous/adversarial):** held-out test split exact accuracy
**1.000** (89 rows, all asserted fields correct); a separate **stress** split of
phrasings the rules were *not* written against scores **0.950** (20 rows). Those
are conformance and robustness numbers for a rule/lexicon system — not a claim
of general language understanding. Reproduce with
`python benchmarks/nlu_eval.py`.

**Fixed: `inspect` reporting `PENDING` / `unknown provider` / `unknown license`
while the report and sidecar held real values.** Dataset rows intentionally
carry no provenance since v0.6, so counting provenance off them returned
defaults. `datafactory/report/ledger.py` now joins `data-*.jsonl` +
`source-*.jsonl` + `quarantine.jsonl` into one canonical per-record state and
inspect/metrics/artifacts all derive from it.

**Fixed: the `docs` provider exported zero.** It only crawls
`options["seed_urls"]` and the planner never set that key. Authoritative,
license-checked seeds now come from `datafactory/discovery/source_registry.py`
(docs.python.org tutorial/language reference/library/HOWTOs, PEPs, packaging
guide; pytest and mypy docs only when the request names them).

**Provider health.** Every provider outcome is now classified —
`disabled | misconfigured | unsupported | network_blocked | rate_limited |
auth_or_forbidden | api_failure | no_results | ok | stopped` — with an
actionable hint, so zero results say why.

**Audit artifacts written per export:** `curriculum_coverage.json` (topic ×
difficulty × content-type, substantive evidence only), `quality_metrics.json`,
`provider_health.json`, `hardware_report.json`, `plan.json`.

## What is new in v0.7 (AI-powered NLU)

| Area | Upgrade |
|---|---|
| **AI is now the primary understanding system** | A configurable LLM provider (`openai_compat` for OpenAI/vLLM/LM Studio/llama.cpp, `ollama` for local models, `anthropic`) converts the instruction into a **strictly validated JSON contract** (17 fields: topic, domain, language, difficulty, subtopics, content types, purpose, audience, region, natural languages, formats, size, quality, confidence, clarification, assumptions). Timeout, bounded retries, response caps; invalid model answers never reach the engine. The deterministic rule planner is kept **only as a recorded fallback** — every fallback carries `fallback_reason` in `planner_meta`, and `mode: "ai"` is claimed only after a real completion + validation. |
| **Clarification over invention** | When no subject can be inferred, the planner returns a clarification question and **no plan** (`needs_clarification` → `PlanningClarificationNeeded`); ambiguous deterministic requests raise `missing_topic`. The system never silently invents a subject. |
| **Synonyms, spelling, Hindi & Hinglish** | The understanding layer (AI when configured, hardened rules otherwise) handles synonyms and ranges (`fundamentals`, `novice`, `beginners then advanced`, `शुरुआत से उन्नत तक`), spelling mistakes (`pyton`, `pyhton`, `javascrip`, `beginers`, `advnaced` — every correction disclosed in `plan.notes`), Hindi Devanagari and romanized Hinglish (`mujhe python ka dataset beginner se advanced tak chahiye`). **Evaluated on a 132-instruction corpus**: intent accuracy **1.000**, field-level accuracy **1.000** over 320 checks, 0 crashes, 9/9 categories (`benchmarks/results/nlu-corpus.json`). |
| **Provider-agnostic & honest** | `planner_mode: auto\|ai\|deterministic` (`--planner` flag), per-provider models/keys/base URLs, real completion-based probing (`available: false` + reason when unreachable), response cache keyed by request+model+prompt version. **Honest model statement:** no LLM API key or downloadable local weights exist in this environment, so no real model was exercised here — the full adapter→schema→mapping pipeline is verified end-to-end against real local HTTP servers speaking the actual wire protocols (`tests/test_nlu_e2e_http.py`). See `docs/nlu.md`. |

---

## What is new in v0.6 (this release)

| Area | Upgrade |
|---|---|
| **Structured plan contract (§ planner)** | Every plan is now a **versioned, schema-validated document** (`plan --json`): intent, topic, domain, hierarchical subtopics with per-subtopic budgets **and query plans**, difficulty ranges, region, audience, purpose, formats, providers, trusted-source policy, ambiguities, assumptions and per-field evidence. The planner self-validates every plan. |
| **All the hard requests parse** | "I want a Python dataset." (first-person phrasing), "Create an advanced C++ programming dataset." (bare difficulty adjectives), "beginner-to-expert" ranges expand to the full level list, "coding questions and answers" → `coding_qa` record types while staying a programming dataset. Hindi/Devanagari requests are transliterated word-by-word and the **instruction language is recorded separately from the dataset's programming language**. Measured: **0.43 ms median per request** (p95 0.7 ms), fully offline — see `benchmarks/results/planner-v060.json`. |
| **Clean dataset + separate source file (non-negotiable)** | The export is now **two files**: `data-*.jsonl` carries **only** training content (id, record_type, schema 3.0, text/prompt/content, fields, topic, subtopic, language, difficulty, region, origin) — **zero** source URLs, licenses or quality metadata. `source-*.jsonl` maps every dataset id to provider, URL, license + family, retrieval timestamp, HTTP status and full verification evidence. Tests prove no provenance field can leak into dataset rows; the manifest reconciles both id sets, counts and checksums. |
| **Full export layout** | `export/<dataset>/` now contains `data-*.jsonl`, `source-*.jsonl`, `manifest.json` (with a `provenance` reconciliation block), `splits.json` (per-record train/validation/test ids), `quarantine.jsonl` (rejected/uncertain rows with reason codes), `README.md` (dataset card), `report.md`, `ATTRIBUTIONS.tsv`, `metrics.json` and the HF-compatible `hf/` layout. CSV/Parquet/HF rows keep stable ids so they join back to `source.jsonl`. |
| **Hardware-aware resources** | CPU detection honors **cgroup v2/v1 quotas and scheduler affinity** (containers, Kaggle, Colab), per-stage worker recommendations, and a **15 GiB RAM budget target** that auto-scales down on smaller machines. Modes: `auto | cpu | gpu | hybrid` via `--hardware`. |
| **Optional GPU acceleration** | New `datafactory/accel.py`: lazy torch probe, GPU-batched MinHash signatures and exact-Jaccard verification with **identical-semantics CPU fallback**. Opt-in (`quality.gpu_minhash`), never downloaded, never silently claimed: without a device every GPU stage reports NOT_RUN. |
| **CLI** | `--hardware/--mode auto|cpu|gpu|hybrid`, `--workers auto|N`, `--batch-size auto|N`, `--memory-budget 15GB`, `--device auto|cpu|cuda`, and `plan --json` (the full structured plan) + `--show-queries`. |
| **LLM assistance hardened** | Timeout, bounded retries with exponential backoff + jitter, response-size caps, tool-argument size limits, a plan cache keyed by normalized request + taxonomy version, and the plan records **how it was made** (`deterministic` / `llm_assisted` / `hybrid`). The deterministic planner remains the default and always works offline. |

---

## What is new in v0.5 (merged PR #6 + #7, measured on one machine)

| Area | Upgrade |
|---|---|
| **Curated reference collection (PR #7)** | `reference` / `reference_library` providers: license-checked manuals and tutorials (CPython, pytest, mypy, …) fetched from GitHub at pinned refs, round-robin across sources. RST conversion resolves hyperlink targets, inlines Sphinx `include`/`literalinclude`, keeps headerless table data rows, and strips directive markers inside table cells. Project-meta headings ("Citing and credits") and repo names no longer become record topics. |
| **Stale-content gate (PR #6)** | Python-2-only constructs (`print` statement, `xrange`, `except E, v`, py2 modules) are *flagged*: capped at LIKELY, excluded from current-Python exports unless `include_legacy_python2` opts in — legacy material is never silently presented as current training data. |
| **Gold evaluation calibration** | `datafactory benchmark --gold` runs a versioned, hand-labelled 36-case set across 14 gates and reports per-gate precision/recall/false-accepts/false-rejects. CI floors: 0 false accepts, P/R ≥ 0.9, verdict honesty (VERIFIED only with evidence). Measured: accuracy 1.000, 0 false accepts / 0 false rejects (see [docs/EVAL_CALIBRATION.md](docs/EVAL_CALIBRATION.md)). |
| **Layered language gate** | Dependency-free word-profile detector first; seeded langdetect consulted only for language-code requests; script gate as honest fallback. NoDetector license (ND) licenses are no longer redistributable. An English request naming no language restricts to English; `languages: any` restores collect-everything. |
| **Measured end-to-end speed** | Same 4000-doc corpus, 3-repeat median: main 42.19 s → **37.28 s (−11.6%)** while exporting **+54% more records** (effective records/s +75%) — with the extra quality gates running. Includes a fixed +50% integration pitfall (langdetect per record) and a Jaccard size-ratio early exit. [BENCHMARKS.md](BENCHMARKS.md) §0.2. |

---

## What is new in v0.3 (any-subject planner, more real connectors, honest hardware)

| Area | Upgrade |
|---|---|
| **General topic planner** | Subject taxonomies for ~15 domains (Python, Rust, C#/.NET, Java, C++, JavaScript, SQL, math, GK, cybersecurity, Blender/3D, game development, history, …) plus a **generic fallback** (topic nouns + generic axes) so *any* topic gets subtopics, per-subtopic byte budgets and coverage reporting. Explicit "covering X, Y" lists win; nothing is hard-coded to one subject. |
| **`create` UX** | `datafactory create --topic "Rust systems programming" --target-size 1GB --record-types qa,code --difficulty intermediate --quality strict --hardware auto --output run1` — no quoting gymnastics. `plan` dry-runs the plan + resource estimate (no collection), `doctor` prints the measured hardware report. |
| **New real connectors** | **GitLab** REST API v4 (project search + READMEs, `GITLAB_TOKEN` optional, self-hosted via `base_url`), **crates.io**, **NuGet** and **Maven Central** search APIs — registry selection follows the requested language ecosystem. All fixture-tested against a local mock server. |
| **HF streaming rows** | The Hugging Face provider streams **actual dataset rows** through the datasets-server `rows` API in incremental pages with offset cursors (never a full upfront download), falls back to dataset cards when a dataset is gated/unsupported, and uses `HF_TOKEN` for authorized access. Streaming still transfers data while consuming — see the honest note in the provider docs. |
| **Local structured formats** | The `local` provider now ingests **JSONL, JSON, CSV/TSV and Parquet** (row-group streaming with the optional pyarrow extra) in addition to text/markdown/html — including `instruction`+`output` pair records. |
| **Quality semantics** | New `NOT_CHECKED` state, nested `source{provider,url,repository_or_dataset,license,retrieved_at}` and `quality{status,checks_passed,checks_failed,evidence,reason_codes}` in every exported record, plus `prompt`/`content` convenience fields. **Prompt-injection detection** (weighted multi-signal) quarantines instruction-embedding attempts while keeping genuine security *discussion*. |
| **Hardware modes** | `datafactory doctor` / `--hardware auto|cpu|gpu` with measured CPU/RAM/disk/GPU detection (GPU only via a visible `nvidia-smi`), derived worker/batch/RAM/disk budgets with caps, graceful honest fallback when no GPU exists, and the hardware profile recorded in every manifest. |
| **Run identity & reproducibility** | Every manifest carries `run_id`, engine version and git commit; a complete **effective-config sidecar** (`effective_config.json`) is saved with each run. Coverage (per-subtopic) and shortfall reports state *why* a target was missed with concrete next steps. |
| **Optional curation extras** | Evaluated with measurements, integrated as opt-ins: **trafilatura** (preferred web extractor — 1.3 ms/doc vs 2.7 ms for the built-in, equal fixture quality), **DataTrove** adapter (optional — measured 0.122 s/10k docs vs 0.031 s for a plain loop, so *not* the default), **DuckDB** SQL analytics over exports, **datasketch** MinHash, pyarrow Parquet. Base install stays CPU-light. Extras: `web`, `datatrove`, `duckdb`, `parquet`, `treesitter`. |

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
| **New CLI** | `inspect` (recount export files, schema-validate, storage by stage), `validate --input x.jsonl --strict`, `cleanup`, `benchmark --profile {standard,fast,strict}` and `benchmark --gold` (evaluation calibration), plus `--quality`, `--language hi,en`, `--region IN`, `--adapter chat|instruction_io` on `run`. |
| **New provider** | `local` — offline collection from user-provided files/directories (include/exclude globs, size caps). |

---

## Installation

Requires **Python ≥ 3.10** (tested on 3.11). Everything runs on the CPU.
**No stage uses a GPU**: `doctor` and the manifest only report one if present.
Natural-language detection is built in (script ranges plus function-word
profiles; see `datafactory/quality/language.py`) and needs no extra.

```bash
git clone <repo-url> Data-factory-
cd Data-factory-
pip install -r requirements.txt      # httpx, beautifulsoup4, lxml, PyYAML
pip install pyarrow                  # optional: parquet export + local Parquet input
pip install tree-sitter-languages    # optional: syntax checks for non-Python code
pip install trafilatura              # optional: preferred web extractor
pip install -e .                     # installs the `datafactory` command
```

Optional extras (kept separate so the base install stays CPU-light):

```bash
pip install -e ".[web]"        # trafilatura extractor
pip install -e ".[parquet]"    # pyarrow
pip install -e ".[treesitter]" # syntax checks for non-Python code
pip install -e ".[datatrove]"  # optional DataTrove adapter (see note above)
pip install -e ".[duckdb]"     # SQL analytics over exports
```

For development:

```bash
pip install -e ".[dev]"
pytest tests/ -q                     # no external network needed
```

---

## Quick start

```bash
# 1. write a default config (optional)
datafactory init --path config/default.yaml

# 2. list the built-in data sources
datafactory providers

# 3. preview the structured plan (no collection happens)
datafactory plan "Build a beginner-to-expert Rust dataset with coding questions and answers" --json
datafactory plan --topic "Python programming" --target-size 500MB --show-queries

# 4. create a dataset (primary entry point - topic first, no quoting)
datafactory create --topic "Python programming beginner to advanced" \
    --target-size "500 MB" --quality strict --output workdir

# or the classic natural-language instruction
datafactory run "Create a 500 MB Python programming dataset" \
    --target-size "500 MB" --quality strict

# hardware/resource options (auto is the default; see Configuration)
datafactory run "Create a Rust dataset" --hardware auto --memory-budget 15GB \
    --workers auto --batch-size auto

# check the hardware/resources the run will use (CPU quota, RAM, disk, GPU)
datafactory doctor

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
datafactory create --topic "Indian GK" --language hi,en --record-types qa \
    --difficulty beginner --target-size "200 MB" --output gk-run

datafactory create --topic "C# and .NET covering LINQ and ASP.NET" \
    --quality strict --record-types qa,code --output csharp-run

datafactory create --topic "Rust systems programming" \
    --record-types qa,code,explanation --difficulty intermediate \
    --format jsonl --format parquet --output rust-run

datafactory create --topic "Python async programming" \
    --hardware auto --max-ram-mb 2048 --output async-run

# fine-tuning adapter export
datafactory run "Build a mixed instruction dataset" --adapter chat

# offline local collection (JSONL/JSON/CSV/Parquet/text) - set paths in config
datafactory create --topic "Python notes" --provider local \
    --output local-job      # provider_options.local.paths = ["/data/in"]
```

Pause any running job with **Ctrl+C** (SIGINT) — it checkpoints and exits.
Resume later with `datafactory resume --workdir workdir`.

### Quality profiles

| Profile | Final export contains | Early filters | Strict guarantee |
|---|---|---|---|
| `strict` | **VERIFIED only** (independent corroboration or sandboxed execution) | full suite | yes — quarantine with reasons |
| `balanced` (default) | VERIFIED + LIKELY | full suite | fast mode never weakens the gate |
| `fast` | VERIFIED + LIKELY (same gate as balanced) | cheaper (no contradiction scan, 32-perm MinHash) | acceptance unchanged |

`fast` only makes early filters cheaper — **it never silently weakens the final
acceptance policy**. If a requested dataset type cannot be fully verified
automatically (e.g. code in languages without a parser), those records are
marked `NOT_RUN`/`LIKELY` and strict mode quarantines them instead of
pretending they were verified.

**Verification semantics (v0.4):** complete provenance, HTTPS, package
metadata or a passing syntax check is **credible but not verified** — such
records are `LIKELY`. `VERIFIED` requires independent evidence:
corroboration across genuinely independent registrable domains (mirrors of
the same upstream site do not count) or code that passed sandboxed
execution. Records with dangerous-content flags (`chmod 777`, `shell=True`,
`curl | sh`, ...) are capped at `LIKELY` and quarantined in strict mode.

**Target size semantics (v0.4):** `target_size` is a **hard cap on final
exported bytes** — a record that would exceed it is skipped (counted,
`export_budget_exceeded`) and the export stops; reports include
`budget_exhausted` and `budget_skipped_records`. Set
`export.allow_overshoot: true` to restore unbounded export.

**Record-level quality (v0.4):** every record gets honest language
identification with confidence (unknown when uncertain), content-based code
language detection with other-language routing (no shell/Git-only records in
a Python dataset), navigation/marketing rejection, chunk-completeness
trimming, transparent difficulty classification with recorded evidence, and
dangerous-command flagging.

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
                    │  versioned structured plan: intent · topic · domain ·
                    │  hierarchical subtopics + queries · providers · budgets ·
                    │  evidence · assumptions · ambiguities (schema-validated)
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
│   export/<name>/{data-*  ←CLEAN,  source-* ←provenance, splits.json,   │
│                    quarantine.jsonl, README.md, report.md, manifest, hf}│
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
├── agent/                 # planner · nlu/ (AI NLU: providers, schema, AIPlanner) · llm (optional) · tools · orchestrator
├── discovery/             # provider registry: pypi npm github gitlab hf cc docs web
│                          # crates nuget maven local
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
selection and relevance filtering. Each dataset row carries `record_type`,
`schema_version`, structured `fields`, `topic`/`subtopic`, `difficulty`,
`language` and `region` — **and nothing else**: provenance lives in
`source.jsonl`. Export adapters convert to `chat` messages or
`instruction/input/output` without mixing provenance into model-facing text.

### Export layout (v0.6)

```
export/<dataset-name>/
    data-00000.jsonl      # CLEAN training rows (schema 3.0) — no provenance
    source-00000.jsonl    # provenance map: id -> provider/URL/license/timestamps/evidence
    manifest.json         # counts, checksums, provenance reconciliation
    splits.json           # per-record train/validation/test assignment
    quarantine.jsonl      # rejected/uncertain records with reason codes
    README.md             # dataset card
    report.md             # quality and execution report
    metrics.json          # authoritative per-stage ledgers
    ATTRIBUTIONS.tsv      # per-source URL + license + record count
    hf/                   # Hugging Face-compatible layout (optional)
    csv/ parquet/         # only when those formats were requested
```

**Dataset row** (schema 3.0 — training content only):

```jsonc
{
  "id": "9f2c…", "record_type": "coding_qa", "schema_version": "3.0",
  "text": "…(canonical combined content)…",
  "fields": { "instruction": "How to reverse a linked list…",
              "code": "def reverse_list(head): …",
              "code_language": "python", "explanation": "…" },
  "topic": "How to reverse a linked list", "subtopic": "",
  "difficulty": "intermediate", "language": "en",
  "prompt": "How do you reverse a linked list in Python?",
  "content": "Iterate…",
  "origin": "collected",          // or "synthetic" — never hidden
  "created_at": "2026-12-23T…"
}
```

**Source row** (same `id`, one provenance entry per input):

```jsonc
{
  "id": "9f2c…",
  "sources": [ { "provider": "github", "url": "https://…",
                  "repository_or_dataset": "user/repo",
                  "license": "MIT", "license_family": "permissive",
                  "retrieved_at": "2026-12-21T…", "http_status": 200,
                  "role": "primary" } ],
  "license_status": "declared",   // or "unknown" — never fabricated
  "verdict": "VERIFIED",
  "trust": { "source": {…}, "license": {…}, "topic_relevance": {…}, … },
  "quality": { "status": "VERIFIED", "checks_passed": ["syntax_check"],
                "evidence": […], "reason_codes": […] },
  "duplicate_of": "", "synthetic": false
}
```

`manifest.json["provenance"]` proves the contract on the real files: dataset
id set == source id set, no orphans, no missing provenance, no leaked fields,
checksums for both. See [`docs/data_schema.md`](docs/data_schema.md) for the
full specification and [`docs/evaluation.md`](docs/evaluation.md) for the
reason-code reference.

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
| `languages` / `region` | `""` | natural-language scope (`any` = every language; an English request naming none keeps English) / regional context (e.g. `hi,en`, `IN`) |
| `record_types` | `[]` | restrict export record types (`qa`, `code`, …) |
| `difficulty` | `""` | beginner/intermediate/advanced/expert focus |
| `hardware_mode` / `max_ram_mb` | `auto` / `0` | hardware profile + RAM cap |
| `network.per_host_rps` | `2.0` | polite per-host rate limit |
| `llm.enabled` | `false` | optional LLM plan refinement |
| `planner_mode` | `auto` | `ai`/`auto`/`deterministic` — AI NLU primary when enabled (v0.7) |
| `ai.enabled` | `false` | AI-powered NLU planner (provider/model configurable; recorded fallback) |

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

## Kaggle / Colab usage

Works CPU-only out of the box; `datafactory doctor` reports the hardware it
finds.  No stage uses a GPU yet, so a GPU machine runs no faster.

```bash
# 1. install (Colab: prepend !, e.g. !git clone ...; Kaggle: same in a cell)
git clone <repo-url> Data-factory- && cd Data-factory-
pip install -r requirements.txt && pip install -e .

# 2. pre-check resources and dry-run the plan (no collection)
datafactory doctor
datafactory plan --topic "Python programming" --target-size 500MB

# 3. collect to the ephemeral disk first (VMs: /tmp is local and fast)
datafactory create --topic "Python programming" --target-size 500MB \
    --output /tmp/ds-run --quality balanced

# 4. copy the deliverables to the persistent volume before the VM dies
cp -r /tmp/ds-run/export /content/output/        # Colab
cp -r /tmp/ds-run/export /kaggle/working/        # Kaggle

# 5. verify the artifact before uploading
datafactory validate --input /kaggle/working/python-programming/data-00000.jsonl --strict
```

Notes:
* the disk/memory pre-check runs **before** collection (the run aborts with a
  clear error when free disk < 3× target — no partial disk-fill);
* pause any run with **Ctrl+C** (it checkpoints) and resume with
  `datafactory resume --workdir /tmp/ds-run`;
* gated Hugging Face datasets need `HF_TOKEN` (Colab secrets /
  Kaggle secrets are respected via the environment variable);
* on Kaggle, turn the internet switch **on** and respect the site's ToS.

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
pytest tests/ -q            # 522 tests: unit + integration (local HTTP fixtures)
```

Covered: **dataset/source separation** (leak-proof dataset rows, id
reconciliation, joins back to source.jsonl), **planner extraction for the
mission examples** (English + Hindi, difficulty ranges, record types, query
diversity, plan-schema validation + migration), hardware quotas/budgets,
atomic writes, GPU optionality (honest NOT_RUN), LLM hardening (retry/
timeout/size caps), all regression cases (R1–R8), structured extraction, code
verification + sandbox, schemas + adapters, quality policy gates, metrics
invariants + file reconciliation, archive safety (truncation, traversal,
symlinks, checksums), content-addressed cache, local provider (text +
JSONL/JSON/CSV/Parquet), GitLab/crates/NuGet/Maven/HF-streaming fixtures,
prompt-injection defense, hardware profiles, planner taxonomies, benchmark
consistency, retention cleanup, resume idempotence, crawler/robots/sitemap
against a local server, and full pipeline runs including budget-stop.

## License

MIT
