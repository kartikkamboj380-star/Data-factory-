# DATA FACTORY

**Autonomous AI Dataset Creation Agent**

DATA FACTORY turns a plain-English instruction into a real, verified dataset:

```
"Create a 100 MB Python programming dataset containing beginner-to-advanced
 programming knowledge, source code, tutorials, questions, answers and examples"
```

…and independently plans the collection strategy, discovers permitted public
sources, crawls/downloads them, extracts structure, cleans errors, verifies
quality, and exports a sharded dataset with a full manifest — reporting only
measured numbers (never padded, never faked).

---

## Features

| Area | What is implemented |
|---|---|
| **Autonomous collection** | Pluggable provider registry (PyPI, npm, GitHub, Hugging Face, Common Crawl, generic web crawl, docs crawl), search-engine seed discovery, sitemap expansion, recursive scope-limited crawling, async parallel downloads |
| **Polite crawling** | robots.txt enforcement (per-host parser + cache), per-host token-bucket rate limits, honest User-Agent, retries with exponential backoff + jitter, response size caps — never bypasses auth/paywalls/anti-bot protection |
| **Cleaning** | exact + MinHash near-duplicate detection (sqlite-backed, incremental), encoding corruption detection, malformed/gibberish detection, boilerplate & navigation removal, spam/link-stuffing detection, off-topic filtering, language/script gating, internal contradiction flagging (conservative — flags, never silently decides) |
| **Verification** | `VERIFIED` / `INVALID` / `UNCERTAIN` per record with reasons; cross-source corroboration of fact sentences across independent hosts; primary-source provenance checks; no fact is ever rewritten or invented |
| **Scale** | configurable targets (100 MB → 1 TB+), streaming stages, bounded queues (backpressure), disk-backed indexes, shard rotation, raw/extracted/cleaned/verified byte accounting |
| **Reliability** | sqlite checkpoints, durable URL frontier, pause/resume (SIGINT/SIGTERM), crash recovery (requeue in-flight URLs), idempotent re-runs (processed-URL set), per-provider fault isolation |
| **Monitoring** | live progress line (discovered/pages/stage sizes/record counts/dup+reject counts/speed/ETA/CPU/RAM/errors), `progress.jsonl`, final markdown report |
| **Agent** | deterministic requirement parser + optional LLM refinement through **real function calling** (`list_providers`, `set_providers`, `set_provider_option`, `set_export_formats`, `get_progress`, `finish`) — the model never fakes web access; engines do the work |
| **Export** | JSONL, JSON, CSV, TXT, Parquet + Hugging Face layout (`README.md` card, `dataset_info.json`, `splits.json`), manifest with SHA-256 checksums, license inventory, quality stats |

---

## Installation

Requires **Python ≥ 3.10** (tested on 3.11). CPU-only; no GPU needed.

```bash
git clone <repo-url> Data-factory-
cd Data-factory-
pip install -r requirements.txt      # httpx, beautifulsoup4, lxml, PyYAML
pip install pyarrow                  # optional: parquet export
pip install -e .                     # installs the `datafactory` command
```

For development:

```bash
pip install pytest pytest-asyncio
pytest tests/ -q                     # 83 tests, no external network needed
```

---

## Quick start

```bash
# 1. write a default config (optional)
datafactory init --path config/default.yaml

# 2. list the built-in data sources
datafactory providers

# 3. run a job
datafactory run "Create a 500 MB Python programming dataset" --target-size "500 MB"

# watch progress, then inspect results
datafactory status --workdir workdir
datafactory report --workdir workdir
```

Pause any running job with **Ctrl+C** (SIGINT) — it checkpoints and exits.
Resume later:

```bash
datafactory resume --workdir workdir
```

### Demonstration

A complete, real-source demonstration is included:

```bash
datafactory run \
  "Create a 100 MB Python programming dataset containing beginner-to-advanced \
programming knowledge, source code, tutorials, questions, answers and examples" \
  --config config/demo.yaml
```

It collects from the **PyPI JSON API**, the **GitHub REST API** (search +
READMEs) and the **npm registry** — all public, documented, permitted APIs —
cleans/verifies the data and writes `workdir-demo/export/…` with a manifest.

**Recorded result** (2 CPU / 3.8 GB RAM sandbox, ~10 min wall time):

```
raw 198.03 MB → extracted 165.78 MB → cleaned 105.17 MB → verified 105.45 MB
exported: 102.30 MB JSONL (target 100 MB — reached) + 34.21 MB Parquet
records: 7,706  |  rejected: 1,749  |  VERIFIED 6,811 (337 corroborated)
sources: pypi 4,221 · npm 2,399 · github 1,086  |  SHA-256 manifest verified
```

See [`demos/`](demos/) for the full reports of all three recorded runs
(smoke, pause/resume, 100 MB main demo).

> **Environment note:** the build sandbox only allows egress to PyPI, GitHub
> and npm, so the demo uses those sources. Every provider (web crawl, search
> engines, Common Crawl, Hugging Face) is fully implemented and activates
> automatically when its hosts are reachable; unreachable sources degrade
> gracefully and are reported instead of failing the job.

---

## Architecture

```
instruction ──► planner (deterministic parse; optional LLM tool-call refinement)
                    │  Plan: topic · type · target size · providers · formats
                    ▼
┌────────────────── ORCHESTRATOR (async, checkpointed) ──────────────────┐
│                                                                        │
│  provider tasks (pypi│npm│github│hf│cc│docs│web) ──► bounded queue      │
│        │                                              │ backpressure   │
│        ▼                                              ▼                │
│   raw stage ◄── download (AsyncFetcher: robots, rate-limit, retries)   │
│        │                                                               │
│        ▼  extract (readability-lite HTML / JSON API / markdown)        │
│   extracted stage                                                      │
│        │                                                               │
│        ▼  clean batches (dedup LSH · encoding · spam · boilerplate …)  │
│   cleaned stage  +  rejected store  +  corroboration index (sqlite)    │
│        │                                                               │
│        ▼  verify (VERIFIED/INVALID/UNCERTAIN, cross-source evidence)   │
│   verified stage                                                       │
│        │                                                               │
│        ▼  export writers (jsonl/json/csv/txt/parquet, sharded)         │
│   export/<name>/{data-*, manifest.json, hf/}                           │
└────────────────────────────────────────────────────────────────────────┘
         ▲
         └── JobState (sqlite): phase · counters · frontier · provider
             cursors · processed URLs · events  → pause/resume/recovery
```

Module layout (no giant single file — each concern is isolated and
independently upgradeable):

```
datafactory/
├── cli.py                 # run · resume · status · report · providers · init
├── config.py              # layered config: defaults → YAML → env → CLI
├── records.py             # canonical Record schema (provenance + quality)
├── util.py                # size parsing, hashing, rates, chunking
├── agent/
│   ├── planner.py         # instruction → Plan (types, sizes, providers)
│   ├── llm.py             # OpenAI-compatible + Ollama backends (optional)
│   ├── tools.py           # real function-calling tool schemas + executor
│   └── orchestrator.py    # the pipeline engine (checkpointed, async)
├── discovery/
│   ├── base.py            # SourceProvider ABC + registry + topic utils
│   ├── search.py          # pluggable search engines (DDG/searx/Bing)
│   └── providers/         # pypi · npm · github · huggingface · commoncrawl
│                          # docs · web
├── collect/
│   ├── fetcher.py         # the single HTTP gateway (polite + resilient)
│   ├── ratelimit.py       # per-host token buckets
│   ├── robots.py          # async robots.txt cache
│   ├── crawler.py         # frontier-driven scope-limited crawler
│   ├── sitemap.py         # sitemap/robots-sitemap discovery
│   └── archive.py         # Common Crawl CDX + ranged WARC downloads
├── extract/               # HTML readability · JSON-LD · API normalization
├── clean/                 # pipeline · dedup (MinHash LSH) · quality checks
├── quality/               # verification engine + summaries
├── storage/               # stage writers · JobState/checkpoints · monitor
├── export/                # writers · manifest (checksums) · HF layout
└── report/                # live progress + markdown report builder
```

Design details: [`docs/architecture.md`](docs/architecture.md)
Configuration reference: [`docs/configuration.md`](docs/configuration.md)

---

## Dataset types

`programming` · `qa` · `instruction` · `conversational` · `reasoning` ·
`educational` · `math_science` · `technical_docs` · `general`

Detected automatically from the instruction (see `datafactory/agent/planner.py`).
Language keywords (`python`, `c#`, `javascript`, `c++`, …) steer both source
selection and relevance filtering.

Original collected records carry `origin: collected`. Synthetic training
examples (when generated by an external LLM step) must be labeled
`origin: synthetic` — the export schema has a dedicated field and the two
are never mixed unlabeled.

## Export & manifest

```jsonc
// export/<dataset>/manifest.json
{
  "dataset_name": "...", "topic": "...", "target_size": "100 MB",
  "actual_sizes": { "raw_bytes": …, "extracted_bytes": …,
                    "cleaned_bytes": …, "verified_bytes": …,
                    "exported_bytes": …, "primary_format": "jsonl" },
  "records": { "raw": …, "extracted": …, "cleaned": …, "exported": …,
               "target_reached": true },
  "quality": { "verification": { "verified": …, "uncertain": …,
                                 "invalid": …, "corroborated": … },
               "rejected_records": …, "uncertain_records": … },
  "sources": { "by_provider": { "pypi": …, "github": … } },
  "licenses": { "MIT": …, "unknown": … },
  "file_checksums_sha256": { "data-00000.jsonl": "…" },
  "extra": { "provider_results": {…}, "counters": {…}, "errors": […] }
}
```

Every exported record keeps `source_url`, `source_provider`, `license`,
`collected_at`, `verdict` + reasons, and `quality_scores`.

If the target size cannot be reached, the run still finishes successfully
and the report states the **actual** size plus the measured reason
(sources exhausted, rate limits, network unreachable, budgets hit) — the
system never pads with duplicates or filler text.

---

## Configuration

Layered: built-in defaults → `config/*.yaml` → environment
(`DATAFACTORY_SECTION__KEY=value`) → CLI flags. The most important knobs:

| Key | Default | Meaning |
|---|---|---|
| `target_size` | `100 MB` | collection stops when **cleaned** bytes reach it |
| `collect.max_raw_bytes` | `20 GB` | hard disk-safety ceiling |
| `collect.batch_size` | `200` | records per cleaning batch |
| `collect.queue_size` | `500` | inter-stage backpressure bound |
| `network.per_host_rps` | `2.0` | polite per-host rate limit |
| `network.respect_robots` | `true` | robots.txt enforcement |
| `crawl.max_depth` / `concurrency` | `2` / `8` | crawl scope & parallelism |
| `quality.near_dup_threshold` | `0.85` | MinHash Jaccard duplicate bar |
| `quality.min_relevance` | `0.03` | topic-overlap floor |
| `export.formats` | `[jsonl]` | any of jsonl/json/csv/txt/parquet |
| `llm.enabled` | `false` | enable LLM plan refinement (optional) |

See [`docs/configuration.md`](docs/configuration.md) for the full list.

## LLM integration (optional)

DATA FACTORY runs fully without a model. To let a model refine the plan via
real tool calls:

```yaml
llm:
  enabled: true
  provider: openai_compat     # or: ollama
  base_url: http://localhost:11434/v1   # any OpenAI-compatible endpoint
  model: qwen2.5:14b
  api_key_env: DATAFACTORY_API_KEY
```

The model only touches the *plan* through implemented tools — crawling,
cleaning, storage and verification are ordinary code.

## Compliance & ethics

- Honors `robots.txt` (on by default), per-host rate limits and crawl delays
- Uses documented public APIs only; never authenticates as a user, never
  bypasses paywalls, CAPTCHAs or anti-bot controls
- Records licensing metadata per source when available; unknown licenses are
  labeled `unknown`, not guessed
- Content is used as *dataset records with attribution* — keep `source_url`
  and `license` fields with any published derivative
- You are responsible for complying with the terms of the sources you enable

## Tests

```bash
pytest tests/ -q            # unit + integration (local HTTP fixture site)
pytest tests/ -q -m network # (optional) live-network checks
```

Covered: size parsing, config layering, stage writer rotation/resume,
frontier/checkpoint recovery, dedup (exact + near), every cleaning check,
verification verdicts + corroboration, HTML/JSON extraction, all export
formats + manifest + HF layout, planner/tool-calling, crawler/robots/sitemap
against a local server, and full end-to-end pipeline runs including
budget-stop and idempotent resume.

## License

MIT
