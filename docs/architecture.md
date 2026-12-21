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
