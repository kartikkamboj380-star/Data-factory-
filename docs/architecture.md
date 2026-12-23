# DATA FACTORY — Architecture

This document describes the internal design and the reasoning behind each
choice. It is written for contributors who want to upgrade one component
without touching the others.

## 1. Data model

Everything flowing through the system is a `Record`
(`datafactory/records.py`) serialized as one JSON object per line:

* **content** — `text`, `title`, `content_type`, `language`, `topic`
* **provenance** — `source_url`, `source_provider`, `source_host`,
  `source_id`, `license`, `collected_at`, `extracted_at`, `http_status`,
  `content_bytes`, `extraction` (extractor name + parameters)
* **quality** — `verdict` (`VERIFIED|INVALID|UNCERTAIN|PENDING`),
  `verdict_reasons[]`, `quality_scores{}`, `duplicate_of`, `origin`,
  `checks{}`

Record ids are content-addressed (`sha256(url+title+text)[:24]`), so the
same content keeps the same id across runs — this makes resume and
cross-run deduplication deterministic.

## 2. Stages and byte accounting

Four append-only stage directories live in the workdir:

```
workdir/stages/{raw,extracted,cleaned,verified,rejected}/part-*.jsonl
```

* **raw** — exactly what was downloaded (text-decoded), with fetch metadata.
* **extracted** — structured records after HTML/JSON/markdown extraction.
* **cleaned** — records that passed the cleaning pipeline.
* **verified** — records with final verdicts attached.
* **rejected** — bounded logs (text truncated to 2 KB) of everything the
  cleaning pipeline removed, with machine-readable reasons.

`StageWriter` rotates part files at `export.shard_size`, reopens the last
part on resume (append mode), and every stage size shown in progress
reports/manifests is measured with `os.stat` on these files — never
estimated.

## 3. Collection layer

### 3.1 The fetcher is the only network gateway

`collect/fetcher.py` centralizes everything polite and resilient:

* per-host **token-bucket** rate limit (`network.per_host_rps`)
* **robots.txt** (async cache, fail-open on network errors, hard-block on
  401/403, `Disallow` honored; can be disabled only explicitly)
* retries with exponential backoff + jitter for 429/5xx/timeouts
* streaming reads with a hard **byte cap** (`max_response_bytes`) so a
  hostile/huge response cannot exhaust RAM
* TLS verification with system CA fallback (sandboxes with custom CAs)

Providers never call `httpx` directly — they receive the shared fetcher,
which keeps rate limits global per host even when providers run
concurrently.

### 3.2 Providers (source discovery)

`discovery/base.py` defines the extension point:

```python
@register_provider("my_source")
class MyProvider(SourceProvider):
    async def discover(self, ctx):      # async generator
        yield RawItem(url=..., body=..., content_type=..., meta={...})
```

Built-ins:

| provider | mechanism |
|---|---|
| `pypi` | streams the official simple index (millions of names, keyword-filtered with reservoir-sampling fallback), then `/pypi/{name}/json` |
| `npm` | registry search API `/-/v1/search`, then per-package packument (README, license, keywords) |
| `github` | `/search/repositories` (stars-ranked) + raw README via `Accept: application/vnd.github.raw` (token-aware, never private data) |
| `huggingface` | dataset search API + dataset cards |
| `commoncrawl` | CDX index queries + ranged WARC downloads (`collect/archive.py`) |
| `docs` | sitemap-first deep crawl of documentation-shaped paths |
| `web` | search-engine seed discovery (DDG/searx/Bing) + scoped recursive crawl |

Search engines are used **only to discover URLs**, never to scrape result
content. If no engine is reachable the provider falls back to configured
`seed_urls` and reports zero results honestly.

### 3.3 Crawler

A durable frontier (`JobState.frontier` table: pending/processing/done/
failed + attempts + last_error) drives concurrent workers:

* scope rules: scheme, domain allowlist / same-site, depth, include/exclude
  patterns, per-host and total page budgets
* link extraction with normalization (fragment stripping, base resolution)
* **deferred completion**: pages are marked `done` only after the
  orchestrator has converted them into records, so a crash in between simply
  re-queues them on resume (`frontier_requeue_processing`)

## 4. Extraction

`extract/html_extract.py` implements a readability-style algorithm:

1. drop `script/style/nav/footer/header/aside/form/...`
2. score candidate containers (text volume, link density, class/id hints)
3. render the winning subtree to markdown, preserving `<pre>` blocks as
   fenced code with language tags
4. return extraction metadata (word count, code blocks, score)

JSON payloads are normalized by shape (full PyPI API, provider-slim shapes,
npm packuments, generic `{text|content|readme}`), HTML long descriptions
embedded in JSON are run through the same readability extractor, and
markdown passes through with front-matter stripped. JSON-LD
`articleBody` is used as a fallback when the visible DOM is thin.

## 5. Cleaning

`clean/pipeline.py` applies ordered checks per record (batched):

1. **exact dedup** — normalized sha256 in sqlite + bounded in-run cache
2. **structure** — min/max length, word count, line repetition,
   word/token diversity (gibberish), printable/alpha ratios
3. **encoding** — U+FFFD replacement ratio, control characters,
   NFKC sanity
4. **boilerplate** — nav/footer/cookie line ratios
5. **spam** — promotional patterns, link stuffing
6. **relevance** — keyword overlap with the requested topic (floor in
   `quality.min_relevance`)
7. **language gate** — script detection when `languages_allowed` set
8. **near-dedup** — MinHash (64 perms, 16 bands) LSH in sqlite; a band hit
   is *verified* against the stored signature (estimated Jaccard ≥ 0.85)
   before rejecting, so band collisions never delete distinct content
9. **contradiction flag** — conservative numeric-claim comparison (same
   noun-phrase key, ≥35% sentence overlap); sets a flag only — the record
   is kept and the verifier marks it `UNCERTAIN`

Rejections carry reasons (`too_short`, `duplicate_near`, `off_topic`, …)
which are counted in the manifest and available for auditing.

## 6. Verification

`quality/verifier.py` classifies each record:

* **INVALID** — demonstrable breakage only: empty text, dead HTTP status,
  extraction errors, cleaning rejections.
* **VERIFIED** — evidence-backed:
  * a factual sentence (≥60 chars, fact-shaped) appears **verbatim on ≥2
    independent hosts** (corroboration index, host-distinct), or
  * a primary-source structured record (PyPI/npm/GitHub/HF) with complete
    provenance, successful HTTP status **and** a license.
* **UNCERTAIN** — everything else: insufficient evidence, missing license,
  or internal numeric conflict without corroboration. These are exported by
  default but clearly flagged (`export.include_uncertain`).

The corroboration index is built **during collection** (pass 1 streaming
into sqlite) and re-used by the verification pass; on resume it is rebuilt
from the cleaned stage if empty. The engine never modifies text and never
invents facts.

## 7. Orchestration, concurrency, backpressure

```
provider task A ─┐
provider task B ─┼──► asyncio.Queue(maxsize=collect.queue_size) ──► consumer
provider task C ─┘                    ▲ backpressure                  │
                                      │                    asyncio.to_thread
                                 providers block                              │
                                 when consumer lags                     extract → clean
```

* providers run **concurrently** (different hosts → parallel throughput)
* the consumer writes raw, extracts in a worker thread, batches cleaning
  (default 200 records) in a worker thread, appends stage files
* memory stays bounded: queue capacity + one batch + fixed-size MinHash
  sketches; indexes live on disk (sqlite WAL)
* budgets checked between items: cleaned ≥ target / raw ≥
  `max_raw_bytes` / records ≥ `max_records` → `provider_stop` → graceful
  drain → verify → export (a *budget stop* continues the pipeline; only a
  *signal stop* pauses it)

## 8. Checkpointing & resume

`storage/checkpoint.py` (sqlite WAL, single writer lock):

* `job` — phase, instruction, serialized plan, error
* `counters` — all progress numbers (flushed every ~2 s)
* `frontier` — durable URL queue with attempts/errors
* `providers` — per-provider cursor/state + done flag
* `processed` — URLs already converted to records (idempotency)
* `events` — audit log

Resume rules:

1. `processing` frontier rows → `pending` (crash recovery)
2. provider generators restart; already-processed URLs are skipped after
   fetch (no duplicate records; stage files stay append-consistent)
3. verified stage is rebuilt idempotently from the cleaned stage
4. export directory is recreated from scratch (checksums stay valid)

## 9. Export

`export/writers.py` streams records into sharded files per format
(jsonl / json / csv / txt / parquet). The **primary format** (first in the
list) is what "target reached" is measured against, so multi-format output
never double-counts. `export/manifest.py` computes SHA-256 checksums by
streaming files; `export/hf.py` writes the Hugging Face layout
(`README.md` card with YAML front-matter, `dataset_info.json`,
`splits.json`).

## 10. Agent layer

* `agent/planner.py` — deterministic instruction parsing: target size
  (`10 GB`, `1.5 GiB`…), dataset type, language, topic keywords, provider
  strategy with rationale, export formats (parquet added automatically for
  ≥1 GB targets). Works with zero configuration.
* `agent/llm.py` — optional OpenAI-compatible / Ollama clients.
* `agent/tools.py` — real tool schemas + executor bound to live engine
  state (`get_progress` reads actual counters/frontier). An LLM loop can
  adjust providers/options/formats and must call `finish`. Failures fall
  back to the deterministic plan; the engines never depend on the model.

## 11. Monitoring

`storage/monitor.py` samples `/proc/stat`, `/proc/meminfo` and
`/proc/self/statm` (no psutil dependency). `report/progress.py` prints a
measured line every N seconds and appends `progress.jsonl`; ETA is
`remaining_target_bytes / measured_cleaned_bytes_per_s`. The final
`report.md` is regenerated from the manifest (measured disk sizes,
verification summary, provider results, errors, checksums).

---

## 9. Quality upgrade (v0.2)

### 9.1 Structured records

`extract/structuring.py` converts a cleaned document into typed children:

```
document ──► coding_qa (instruction + code + explanation)
         ├─► qa        (question heading + answer prose)
         ├─► code      (code block without a usable instruction)
         └─► docs_chunk (labeled instructional prose)
```

The parent record is consumed when children are produced — no content is
duplicated. `topic` labels are derived from the record's own headings/titles
(never the user prompt, which stays in job metadata). The pipeline then dedups
children on *task content* (`clean/dedup.py: task_key`) so two pages wrapping
the same code example collide, while genuinely different algorithms survive.

### 9.2 Quality states and the acceptance gate

```
VERIFIED   all required checks passed with adequate evidence
LIKELY     strong but incomplete evidence (excluded from strict exports)
UNCERTAIN  insufficient/conflicting evidence        -> quarantine
INVALID    demonstrably broken (== REJECTED)        -> excluded
NOT_RUN    a mandatory validator could not run      -> capped at LIKELY
```

`quality/policy.py` is the single acceptance authority for the export stage:
verdict set + schema validation + license policy. `strict` exports VERIFIED
only; `balanced` adds LIKELY; `fast` shares balanced's gate (cheaper early
filters only). Every exclusion is counted as `quarantined` with reason codes.

### 9.3 Code verification

`quality/code_verify.py`:

* Python — `ast.parse` in-process (safe: parsing never executes) +
  conservative undefined-name scan (WARN, never FAIL). Failures of syntax are
  verdict-INVALID with `code_syntax_error`.
* Other languages — `NOT_RUN` honestly (no parser shipped); optional
  `tree-sitter-languages` extra enables real parsing.
* Execution — opt-in (`quality.execute_code_tests`), always in a subprocess
  with `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_NPROC`, `RLIMIT_FSIZE`, isolated
  interpreter (`python -I -S`), wall-clock kill. Untrusted code never runs in
  the host process; sandbox unavailability is reported as NOT_RUN, never PASS.

Evidence entries (`verification_evidence`) carry validator/status/details and
are exported with the record.

### 9.4 Metrics & reconciliation

`report/metrics.py` keeps per-stage ledgers:

```
in == accepted + rejected + quarantined + skipped      (per stage)
```

with one documented exception (clean stage: 1 parent → N children, recorded in
`notes`). At export time the JSONL files are **recounted** and compared to the
ledger; `metrics.json` (atomic tmp+rename, checksummed) and the manifest
record the reconciliation result. Tests assert ledger == writer count == file
recount.

### 9.5 Safe archives & caching

`collect/archive_safe.py` streams downloads to disk (never a full archive in
RAM), validates gzip end-of-stream markers (truncated archives →
`truncated_archive` error + retry + README-API fallback for GitHub, instead of
the historical EOFError crash), and extracts tar members with path-traversal,
symlink, file-count and byte caps. `storage/cache.py` stores extracted trees
content-addressed (`sha256(kind|version|url)`) under a hard budget with LRU
eviction, so resumed jobs skip unchanged archives.

### 9.6 Storage & retention

After a successful export the orchestrator deletes `stages/raw` (unless
`retention.keep_raw`) and `stages/extracted`/`cleaned`/`rejected` (unless
`retention.keep_intermediate`). Verified stage + export are always kept. A
disk-headroom check (`need ≈ 3 × target`) runs before collection starts.

## 12. Structured plan layer (v0.6)

`agent/planner.py` + `agent/plan_schema.py` form the understanding layer:

1. **Normalize** — whitespace collapse, polite/first-person phrase stripping,
   Devanagari word-by-word transliteration (`_HI_TRANSLIT`), script-based
   instruction-language detection. The original request is preserved
   verbatim in `original_request`.
2. **Extract** — deterministic regexes/aliases produce every field with
   evidence (`field_evidence[field] = {value, confidence, source, matched}`);
   defaults are recorded as `assumptions`; genuinely ambiguous high-impact
   gaps become `ambiguities` entries with a suggestion. Nothing is invented:
   no region, license, or size the user never named.
3. **Plan structure** — curated taxonomies (versioned `TAXONOMY_VERSION`)
   give hierarchical subtopics (parent/children, difficulty, byte budget,
   weight); `generate_subtopic_queries` produces deterministic, deduplicated,
   quality-ranked query sets per subtopic (never the literal user sentence).
4. **Providers & budgets** — one global raw-collection budget (target x
   raw_factor, capped) split by explicit weights; registry providers filter
   by language ecosystem; tiers order curated references first and package
   registries last; search-driven providers receive the query plan.
5. **Validate** — `validate_structured_plan` checks the versioned contract
   (types, enums, subtopic/queries/budget shapes, planner meta). Violations
   are logged, never fatal: dataset creation always works.
6. **Optional refinement** — `chat_with_retry` (timeout, bounded retries,
   size caps) lets a configured LLM adjust the plan through real tool calls;
   the plan records `planner.mode`. Results are cached keyed by normalized
   request + taxonomy version.

## 13. Dataset/source separation (v0.6)

`schemas.dataset_view()` / `schemas.source_view()` split the legacy combined
export row. The dataset shards carry `DATASET_FIELDS` only;
`has_provenance_leak` mechanically rejects provenance keys in dataset rows
and is enforced by tests and by `datafactory validate`. `export_dataset`
writes one provenance row per accepted record through `SourceJsonlWriter`
in the same pass (never against the byte budget). After the writers close,
`report.metrics.reconcile_provenance` recounts both files from disk: id-set
equality, duplicate ids, orphans, missing provenance, malformed lines, and
leaks — the result lands in `manifest["provenance"]` with checksums for both
file sets. The export itself stays staging-dir + atomic-swap, so a crash
never publishes a partial or destroys the previous export.

## 14. Hardware & acceleration (v0.6)

`hardware.py` detects CPU cores (respecting cgroup v2 `cpu.max`, cgroup v1
cfs quota, and `sched_getaffinity`), RAM (with a 15 GiB budget target that
scales down on smaller machines), disk, and NVIDIA GPUs (nvidia-smi). Modes:
`auto` (hybrid when a GPU is detected, CPU otherwise — honestly), `cpu`,
`gpu`, `hybrid`. `accel.py` is optional and lazily imported: `probe()` never
downloads anything; `GpuMinHash` batch-generates signatures on GPU with an
identical-contract CPU path; exact Jaccard verification always stays on the
CPU so acceptance semantics cannot change. Without a device every GPU stage
reports NOT_RUN — acceleration is never claimed without measurement.
