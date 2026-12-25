# Changelog

## v0.7.0 (2026-12-23) — AI-powered NLU (AI primary, deterministic recorded fallback)

### Added
* `datafactory/agent/nlu/` — the AI NLU module: provider adapters
  (`openai_compat`, `ollama`, `anthropic`; injectable transport), the strict
  NLU JSON contract (`NLU_JSON_SCHEMA`, `validate_nlu_json` with all
  violations recorded), `extract_json` (fence/prose tolerant) and
  `AIPlanner` (`planner_mode: auto|ai|deterministic`, clarification path,
  response cache, honest fallback recording).
* `build_plan_auto` — the single honest planning entry point used by the
  CLI and the orchestrator; `PlanningClarificationNeeded` surfaces a
  clarification question verbatim and produces no plan.
* CLI `--planner auto|ai|deterministic` on `run` and `plan`;
  `plan --json` includes the `nlu` outcome block (mode, provider, model,
  confidence, fallback reason); `run` prints which planner will be used.
* `probe_provider` — a real tiny completion round-trip is the only
  availability proof; configuration alone never counts as a working model.
* 132-instruction evaluation corpus (`tests/test_nlu_corpus.py`,
  `benchmarks/bench_nlu.py` → `benchmarks/results/nlu-corpus.json`):
  English / Hindi (Devanagari) / romanized Hinglish / spelling variants /
  ambiguous requests. Deterministic-layer result: intent accuracy **1.000**
  (111 intent-bearing cases), field accuracy **1.000** (320 checks),
  0 crashes, 9/9 categories at 1.000.
* Deterministic hardening: whole-word spelling correction with disclosure
  (`pyton`→`python`, `beginers`→`beginners`, …), difficulty synonyms and
  ranges (`fundamentals`, `novice`, `beginners then advanced`),
  Hinglish romanization (`mujhe … chahiye`, `banao`, `sawal jawab`), "C
  plus plus"/"C sharp" language aliases, "go programming" disambiguation,
  ML taxonomy, history/polity domain, MCQ/trivia/FAQ record types, coding
  problems/solutions phrasing, "high quality" → strict profile (disclosed),
  subject-word priority over record-shape words, record-type priority
  (explicit spec > coding phrase > enumeration > noun scan).
* Docs: `docs/nlu.md` (architecture, JSON contract, honesty contract,
  configuration, honest model statement), configuration.md `ai` section.

### Honesty (explicit)
* No LLM API key and no downloadable local model weights exist in this
  development environment, so **no real model was exercised**. The AI
  provider path is verified end-to-end against real local HTTP servers
  speaking the actual OpenAI wire format (`tests/test_nlu_e2e_http.py`) and
  through the full httpx client stack (`tests/test_nlu_providers.py`).
  The corpus metrics above measure the deterministic layer — which is
  exactly what runs when no provider is reachable — plus scripted
  mapping-layer tests; nothing claims real-model accuracy.
* `planner_meta.mode == "ai"` only after a real completion + strict schema
  validation; every deterministic fallback records `fallback_reason`;
  invalid AI JSON never reaches the engine; ambiguous requests are flagged
  (`missing_topic`) or clarified, never invented.

## v0.6.0 (2026-12-23)

Final upgrade mission: structured planner, dataset/source separation,
hardware-aware resources. Tested on one machine (2 vCPU, 3.9 GB RAM, no GPU,
Python 3.11.2); 522 tests pass.

### Added

- **Versioned structured plan contract** (`agent/plan_schema.py`, plan
  version 1): intent, topic, domain, hierarchical subtopics with budgets and
  deterministic query plans, difficulty (ranges!), region, audience, purpose,
  record types, formats, providers with rationale + tiers, trusted-source
  policy, ambiguities, disclosed assumptions, per-field evidence with
  confidence, planner meta (mode/taxonomy version). Schema-validated on every
  plan; migration path for older persisted plans. `datafactory plan --json`
  prints it; `--show-queries` includes per-subtopic queries.
- **Planner extraction fixes** (all mission examples): "I want a Python
  dataset." no longer yields topic "I want Python"; "an advanced C++
  programming dataset" extracts difficulty; "beginner-to-expert" expands to
  the full level list; "coding questions and answers" maps to `coding_qa`
  record types while keeping the programming dataset type; "for AI training"
  extracts purpose; "in jsonl and csv" extracts formats; "for beginners"
  extracts audience; negative constraints ("without marketing pages") are
  preserved. Hindi/Devanagari requests transliterate word-by-word (a Hindi
  request still plans a Python dataset) and record the instruction language
  separately from the dataset's programming language. Measured 0.43 ms
  median / 0.70 ms p95 per request, fully offline.
- **Separate provenance file (non-negotiable contract)**: exports now write
  `data-*.jsonl` (clean training rows, schema **3.0**, zero provenance
  fields) plus `source-*.jsonl` (provider, URL, license + family, retrieval
  timestamp, http status, corroboration sources, full quality evidence,
  duplicate_of, pipeline version, synthetic marking). Export layout adds
  `splits.json` (per-record split ids), `quarantine.jsonl` (rejected rows
  with reason codes), `README.md` dataset card, and `report.md` inside the
  export dir. `manifest["provenance"]` reconciles dataset<->source id sets,
  counts, malformed lines and provenance leaks, with checksums for both file
  sets (`reconcile_provenance`).
- **Hardware awareness**: cgroup v2/v1 CPU-quota + sched-affinity detection
  (`usable_cores`), per-stage worker recommendations (`workers_for`), RAM
  budget with a 15 GiB target that auto-scales down on smaller machines,
  `auto|cpu|gpu|hybrid` hardware modes. CLI: `--hardware/--mode`,
  `--workers auto|N`, `--batch-size auto|N`, `--memory-budget 15GB`,
  `--device auto|cpu|cuda`.
- **Optional GPU acceleration** (`accel.py`): lazy torch probe (never
  downloads), GPU-batched MinHash signature generation and exact-Jaccard
  verification with an identical-semantics CPU fallback; opt-in via
  `quality.gpu_minhash`; honest NOT_RUN reporting without a device.
- **LLM hardening**: timeout + bounded retries with exponential backoff and
  jitter (permanent 4xx fail fast), response-size caps, tool-argument size
  limits, plan-refinement cache keyed by normalized request + taxonomy
  version, planner mode recording (`deterministic|llm_assisted|hybrid`).
- **Atomic writes**: `util.atomic_write_json/text` for manifest, metrics,
  effective config, plan cache, splits.json.
- New docs: `docs/data_schema.md`, `docs/evaluation.md`,
  `docs/providers.md`, `docs/troubleshooting.md`, `CONTRIBUTING.md`;
  `benchmarks/bench_planner.py`.

### Changed

- **BREAKING (export schema)**: exported dataset rows no longer contain
  `source_url`, `source_provider`, `source{}`, `quality{}`, `verdict`,
  `license` etc. — everything moved to `source-*.jsonl` (join by `id`).
  CSV/Parquet/HF dataset rows are clean too and keep stable ids. Schema
  version 2.1 → 3.0; `schemas.export_view()` still provides the legacy
  combined view. Adapter `meta` keeps identity/task labels only.
- `Metrics.reconcile_export` counts `data-*.jsonl` only (the sidecar is
  reconciled separately). `benchmarks/bench_e2e.py` counts dataset shards
  only, so before/after byte comparisons stay honest.
- A difficulty RANGE (e.g. "beginner-to-expert") no longer force-labels
  every record; single-level focus behavior is unchanged.
- `--max-ram-mb` now also accepts size strings ("15GB"); `--hardware` gains
  `hybrid` and the `--mode` alias.

### Measured (identical 4000-doc corpus, 3-repeat median, same machine)

- main 16ee1e8: 38.578 s wall, 7268 records, peak RSS 189.9 MB
- v0.6: 39.318 s wall, 7268 records (identical — no quality change), peak
  RSS 184.2 MB; dataset bytes 33.4 MB → 18.9 MB because provenance moved to
  the sidecar (43% of row bytes were provenance). Wall-time delta is within
  run-to-run variance on this 2-CPU sandbox; the separation is the intended
  change. Planner latency 0.43 ms median. No GPU hardware available — no
  GPU speedup is claimed.

## v0.5.0 (2026-12-22)

Integration of PR #6 (speed/stale-content pass) and PR #7 (reference
collection/RST fidelity) plus the follow-up engineering pass, measured on
one machine (2 vCPU, 3.9 GB RAM, Python 3.11.2):

- **End-to-end**: main 42.19 s -> **37.28 s** median (4000-doc corpus,
  3 repeats) while exporting **+54% records** (4,707 -> 7,268) — effective
  records/s **+75%** (111.6 -> 194.9).
- **Gold evaluation set** (`quality/golden.py`, 36 labelled cases across 14
  gates): per-gate precision/recall/false-accept/false-reject measurement;
  measured accuracy 1.000 with 0 false accepts / 0 false rejects.
  `datafactory benchmark --gold` writes the JSON report;
  `tests/test_gold_eval.py` asserts CI floors (no false accepts anywhere,
  P/R >= 0.9 per gate, verdict honesty).
- **Stale-content gate** (from PR #6): Python-2-only constructs (print
  statement, `xrange`, `except E, v`, py2 modules) flag records; flagged
  records cap at LIKELY and are excluded from current-Python exports unless
  `include_legacy_python2` is set.
- **Layered language gate**: dependency-free word-profile detector first,
  seeded langdetect only for language-code requests, script gate as honest
  fallback (fixed a perf pitfall: langdetect ran per record for script-level
  requests and cost +18 s per e2e run).

### From PR #7 (`arena/1185c0c8-data-factory`, merged): reference collection, honest topics, RST fidelity

**Curated reference collection, honest topics, RST fidelity, faster export.**

### Added
- `reference` / `reference_library` providers: license-checked curated
  tutorials and manuals (CPython docs, pytest, mypy, …) fetched from
  GitHub at a pinned ref, round-robin across sources so early budget stops
  still cover every source. Source dicts accept `extended` (routes to
  `reference_library`) and `batch` (files per round-robin batch).
- Sphinx `.. include::` / `.. literalinclude::` targets are fetched and
  inlined (literal includes become code blocks), so example lead-ins no
  longer promise code that was silently dropped.
- RST `.. _name: URL` hyperlink targets resolve bare (`documentation_`)
  and backticked references to markdown links; the full accumulated
  cross-file label map is passed to the converter.
- Headerless RST tables keep their first data row as data (empty header
  row); `list-table` honors `:header-rows:`; directive markers inside
  table cells (`.. data::` in curses.ascii) are stripped.
- Prompt-injection patterns cover citation/fine-tune instruction blocks.

### Changed — behavior (migration notes)
- **Language scope:** an ASCII English request that names no language now
  restricts collection to English. Previously every language matched.
  Explicit multi-language lists still work, and `languages: any` (or the
  word "multilingual") restores collect-everything behavior.
- **Licensing:** records under NoDerivatives licenses (e.g. CC-BY-ND) are
  no longer treated as redistributable; when a known license is required
  they are rejected (`license_no_derivatives`) instead of exported.
- **Topics:** project-housekeeping headings ("Citing and credits",
  "Developed By", …) and repository names (including a repo name with a
  short tail, "particle swarm optimization - simple") no longer become
  record topics; the label falls back to the document's first meaningful
  sentence, markdown-link syntax stripped.
- **Chunking:** a section (or a level-3 rule with subsections) up to
  1.5×CHUNK_MAX stays one chunk, and chunks no longer end on orphan
  headings/labels/lead-in colons — expect fewer, more complete records
  and slightly larger median record size.
- **Export:** dataset selection/byte budgeting moved to
  `export/dataset.py` (hard byte-exact budget, curated share), reconciled
  against the ledger on every run.

### Fixed
- Multi-line `replace::` substitution definitions resolve at every use.
- `.. option::` / `.. envvar::` / `.. decorator::` / `.. coroutine::`
  entries and repeated signature directives no longer leak or vanish.
- Split-table rendering, nested-list chunk splits, generic-heading topics
  ("Usage", "Functions" page-title topics) improved.

### Known remaining defects
See `docs/QUALITY_AUDIT.md` ("Minor defects") and
`docs/FINAL_ENGINEERING_REPORT.md` (known remaining defects).

## 0.4.0 (2026-12-21)

**Speed + data-quality upgrade: honest verification semantics, record-level
relevance/language/safety analysis, hard export byte budgets, ledger fixes,
faster pipeline.**

### Changed — verification semantics (breaking, per spec §E)
- `VERIFIED` now requires **independent, reproducible evidence**:
  corroboration across *genuinely independent registrable domains* (mirrors
  of the same site do not count) or code that passed sandboxed execution.
  Complete provenance/HTTPS/license now yields **LIKELY**
  (`primary_source_complete_provenance`), never VERIFIED.
- Safety-flagged records (dangerous commands) are capped at LIKELY and
  quarantined in strict mode — never presented as "verified safe".
- Strict profile (`--quality strict`) therefore exports less than before;
  balanced remains the default. Documented in README + BENCHMARKS.

### Added — record-level quality (spec §D, §I)
- `datafactory/quality/content_analysis.py`: content-based code-language
  detection with confidence; prose-language heuristic (script + calibrated
  stopword coverage, honest `unknown`); navigation/marketing detection
  (badges, link lists, sponsor blocks); chunk-completeness detection +
  sentence-edge trimming; transparent difficulty classification with
  confidence + reasons (honest unknown); dangerous-command scan (chmod 777,
  rm -rf /, shell=True, curl|sh, fork bombs, ...); registrable-domain helper.
- Language routing: other-language code children are routed out of
  language-specific datasets (`language_mismatch:<lang>`, parent-level
  rejection with reasons) — no more shell/Git-only/Clojure records in a
  Python dataset. Mixed records keep the target-language code with notes.
- Generic headings ("Contents", "Usage", "Installation") no longer become
  semantic titles; the deepest non-generic ancestor heading (or a
  content-derived fallback) is used; original headings kept as metadata.
- `section_path` (heading hierarchy) stored per child record.
- Export schema: `quality.difficulty` (level/confidence/reasons),
  `quality.safety_flags`, `quality.language_evidence` nested fields.
- 25 new regression tests covering the 18 spec requirements (§I.1–I.18).

### Changed — accounting & budgets (spec §G, §K)
- **Hard export byte budget**: `target_size` now caps FINAL exported bytes;
  a record that would exceed it is skipped (counted, quarantined with
  `export_budget_exceeded`) and the run stops. `export.allow_overshoot`
  restores the old unbounded behavior. `budget_exhausted`,
  `budget_skipped_records` reported in manifest + result.
- Per-provider budget ALLOCATION replaces per-provider full targets: one
  global raw budget (target × 3, capped) split with explicit weights; the
  allocation is recorded in the plan + manifest.
- Ledger fixes: collect stage accepts consumed *items* (1→N record expansion
  documented in stage notes); resumed/duplicate deliveries enter the ledger
  then skip (invariant `in == out` now holds on every path); routed children
  no longer counted as ledger rejections.
- Shortfall report treats an exhausted export budget as target met (the
  requested size was delivered).

### Added — network efficiency (spec §C.5)
- Conditional requests: `If-None-Match`/`If-Modified-Since` via a bounded,
  atomic `ValidatorStore`; 304 answers serve the cached small-response body
  (zero content transfer); oversize responses revalidate validators but
  refetch without headers on 304. Live-tested against PyPI (etag + 304 +
  cached-body round trip).

### Changed — speed (spec §C, phase 5)
- Weighted quality-pattern lists (dataset-card, promo, injection) compiled
  once at import; MinHash signature single-pass fusion (identical output,
  measured on the 400-doc corpus).
- Measured (3 repeatable runs each, same machine): v0.4 mean wall 0.903 s
  vs v0.3 1.006 s (−10.3%), accepted/s 115.3 vs 103.8 (+11.1%), peak RSS
  ~45.9 MB — **faster while adding every new quality check**.
- Live 10 MB run: 1141 records / 10.00 MB, invariants OK, reconciled,
  quality metrics improved (see docs/BASELINE_AUDIT_v04.md).

### Docs
- `docs/BASELINE_AUDIT_v04.md` (measured defect table), `docs/
  OPEN_SOURCE_RESEARCH.md` (studied projects, licenses, decisions),
  README/BENCHMARKS/configuration refreshed.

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

## [0.8.0] - 2026-12-25

### Added
- `datafactory/agent/nlu/local/`: layered offline NLU — language identification
  (Unicode script, romanized-Hindi lexicon, optional fastText lid.176.ftz),
  normalization with disclosed spelling correction, versioned topic/subtopic
  ontology with synonym + fuzzy resolution, intent/slot extraction with
  per-field confidence and evidence, strict JSON contract before providers.
- `data/nlu_requests.jsonl`: 236 labelled request fixtures (train/dev/test/
  stress), authored by hand and by disclosed template expansion; never mined
  from user traffic, never labelled by a model.
- `benchmarks/nlu_eval.py`: exact-match accuracy, macro P/R/F1 for categorical
  fields, micro P/R/F1 + exact-set accuracy for set fields; writes
  `benchmarks/results/nlu-eval.json`. Held-out test 1.000 (89), stress 0.950 (20).
- `datafactory/discovery/source_registry.py`: license-checked authoritative
  Python source allowlist with collection scopes; ecosystem docs require the
  request to name them; operator allow/deny domain policy always wins.
- `datafactory/discovery/health.py`: provider outcome classification with
  actionable hints (`disabled|misconfigured|unsupported|network_blocked|
  rate_limited|auth_or_forbidden|api_failure|no_results|ok|stopped`).
- `datafactory/report/ledger.py`: one canonical per-record state joined from
  data + source + quarantine; the single derivation point for inspect,
  metrics and artifacts.
- `datafactory/curriculum.py`: Python curriculum ontology (14/18/15 concepts by
  level) with substantive-evidence coverage measurement and gap reporting.
- `datafactory/report/artifacts.py`: writes `quality_metrics.json`,
  `curriculum_coverage.json`, `provider_health.json`, `hardware_report.json`,
  `plan.json` from the ledger.
- `kaggle/python_acceptance.py` + `config/kaggle_python.yaml`: acceptance run
  script that records plan, source eligibility, provider health, throughput,
  real CPU/RAM sampling and reconciliation. NOT YET EXECUTED: the sandbox used
  to write it could not reach docs.python.org or Kaggle.
- `assets/data-factory-banner.png`: original AI-generated hero illustration.

### Fixed
- `datafactory inspect` reported `PENDING` verdicts and `unknown` provider /
  license for exports that had correct values in `source-*.jsonl`; provenance
  fields were removed from dataset rows in v0.6, so counting them off the clean
  rows returned Record defaults. inspect now joins the ledger and reports
  `ledger_ok` / `ledger_checks` and where state came from.
- The `docs` provider exported zero because `DocsCrawlProvider` only crawls
  `options["seed_urls"]` and the planner never set that key; the planner now
  seeds it from the source registry and records why when it cannot.
- Assumed slot values became a hard `record_types` filter and discarded every
  document record; assumptions now inform reporting only and never narrow
  collection (caught by the e2e suite).
- `apply_nlu_to_plan` labelled evidence `ai:` for non-AI paths; the prefix now
  follows the actual producing layer (`ai:` / `local_nlu:` / `deterministic:`).

### Changed
- Offline default planner mode is `local_nlu` (`--planner auto|local|ai|
  deterministic`); `planner_mode_description` states which path runs.
- PR #9 (`arena/6e2e107e-data-factory`) merged into this branch by owner
  decision; PR #9 itself remains open and unmerged.

### Tests
- 603 -> 668 passing tests (4 skipped): +47 `test_local_nlu.py`
  `test_curriculum_and_ledger.py`, +18 `test_provider_seeding_and_health.py`.

