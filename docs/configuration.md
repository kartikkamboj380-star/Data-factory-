# Configuration reference

Configuration is layered (later wins):

1. built-in defaults (`datafactory/config.py`)
2. YAML file (`--config path` or the first of `config/default.yaml`,
   `config.yaml` found in the working directory)
3. environment variables `DATAFACTORY_<SECTION>__<KEY>=value`
   (e.g. `DATAFACTORY_NETWORK__PER_HOST_RPS=4`)
4. CLI flags (`--target-size`, `--provider`, `--format`, `--concurrency`,
   `--workdir`, `--log-level`, `--no-robots`, `--quality`, `--language`,
   `--region`, `--keep-raw`, `--keep-intermediate`, `--cache-dir`,
   `--max-cache-size`, `--adapter`)

Write a starter file with:

```bash
datafactory init --path config/default.yaml
```

## Top level

| key | type | default | notes |
|---|---|---|---|
| `workdir` | str | `workdir` | stages, sqlite state, exports |
| `dataset_name` | str | `dataset` | export folder name (plan may override) |
| `topic` | str | `""` | force topic (overrides parsed instruction) |
| `dataset_type` | str | `general` | see planner for the type list |
| `target_size` | str | `100 MB` | `100 MB`, `10 GB`, `1.5 GiB`, … |
| `target_size_explicit` | bool | `false` | set automatically for `--target-size` / env; only then does config beat an instruction-mentioned size |
| `seed` | int | `42` | deterministic sampling seeds |
| `log_level` | str | `INFO` | DEBUG/INFO/WARNING/ERROR |
| `providers` | list | `[]` | force providers (bypasses planner choice) |
| `provider_options` | dict | `{}` | per-provider options (see below) |
| `quality_profile` | str | `balanced` | `strict` / `balanced` / `fast` export gate |
| `languages` | str | `""` | natural-language scope, e.g. `hi,en` (script gate); empty = named in the request, else English for an English request; `any` = every language |
| `region` | str | `""` | regional context, e.g. `IN` for India-focused datasets |
| `hardware_mode` | str | `auto` | v0.6: `auto` \| `cpu` \| `gpu` \| `hybrid` — auto uses GPU-capable stages only when a GPU is actually detected; requested-but-missing GPU falls back to CPU honestly |
| `max_ram_mb` | int | `0` | RAM working budget; 0 = auto: **15 GiB target** on machines that have it, scaled to 70% of measured available RAM on smaller ones (CLI `--memory-budget 15GB` accepts size strings) |
| `workers` | int | `0` | v0.6: worker override (0 = auto per stage from the hardware profile; CLI `--workers auto\|N`) |
| `device` | str | `auto` | v0.6: compute device for optional GPU stages (`auto` \| `cpu` \| `cuda`) |
| `planner_mode` | str | `auto` | v0.7: `auto` (AI when `ai.enabled`, else deterministic) \| `ai` (AI primary, deterministic fallback **recorded**) \| `deterministic` (rules only; AI never called). CLI `--planner`. |

## `network`

| key | default | notes |
|---|---|---|
| `user_agent` | `DataFactoryBot/0.1 (…)` | honest identification |
| `timeout_seconds` | `30` | total request timeout |
| `connect_timeout_seconds` | `10` | TCP/TLS connect |
| `max_retries` | `3` | retries for 429/5xx/timeouts |
| `backoff_base` / `backoff_max` | `0.5` / `30` | exponential backoff + jitter |
| `per_host_rps` / `per_host_burst` | `2.0` / `4` | token bucket per host |
| `max_response_bytes` | `20 MB` | streaming cap per response |
| `respect_robots` | `true` | robots.txt enforcement |
| `verify_ssl` | `true` | system CA bundle is auto-detected |
| `http2` | `false` | |
| `proxy_url` | `""` | optional HTTP(S) proxy |

## `crawl`

| key | default |
|---|---|
| `max_depth` | `2` |
| `max_pages_per_host` | `50` |
| `max_pages_total` | `5000` |
| `allowed_domains` / `blocked_domains` | `[]` |
| `url_include_patterns` / `url_exclude_patterns` | `[]` (regex) |
| `concurrency` | `8` |
| `same_domain_only` | `true` (providers may relax for topic crawls) |
| `fetch_sitemaps` | `true` |
| `sitemap_max_urls` | `2000` |

## `collect`

| key | default | notes |
|---|---|---|
| `max_raw_bytes` | `20 GB` | hard disk-safety ceiling |
| `max_records` | `2000000` | record ceiling |
| `batch_size` | `200` | records per clean/verify batch |
| `queue_size` | `500` | inter-stage queue bound (backpressure) |
| `provider_timeout_seconds` | `900` | reserved for provider-level budgets |

## `quality`

| key | default | notes |
|---|---|---|
| `min_text_chars` / `max_text_chars` | `200` / `200000` | |
| `min_word_count` | `40` | |
| `max_boilerplate_ratio` | `0.55` | |
| `near_dup_threshold` | `0.85` | MinHash Jaccard bar |
| `minhash_num_perm` / `minhash_bands` | `128` / `16` | must divide evenly |
| `corroboration_min_sources` | `2` | independent hosts for VERIFIED |
| `enable_contradiction_check` | `true` | flags, never drops |
| `languages_allowed` | `[]` | empty = all (script gate off) |
| `min_relevance` | `0.03` | topic-overlap floor |
| `gpu_minhash` | `false` | v0.6: opt-in GPU MinHash candidate generation; requires torch+CUDA **and** `hardware_mode: gpu\|hybrid`. Exact Jaccard verification always stays on the CPU, so acceptance semantics never change. Nothing is downloaded automatically (`pip install -e ".[gpu]"` installs torch deliberately). |

## `export`

| key | default |
|---|---|
| `formats` | `[jsonl]` (+ `parquet` auto for ≥1 GB targets) |
| `shard_size` | `256 MB` |
| `include_unverified` | `false` (exports the verified stage) |
| `include_uncertain` | `true` |
| `hf_compatible` | `true` |
| `checksums` | `true` |

## `ai` (optional — AI-powered NLU planner, v0.7)

Makes an AI model the **primary** understanding system; the deterministic
rule planner is the **recorded fallback** (see docs/nlu.md for the honesty
contract). Nothing here is required for basic dataset creation.

| key | type | default | notes |
|---|---|---|---|
| `enabled` | bool | `false` | false → deterministic planner with the reason recorded in planner_meta |
| `provider` | str | `openai_compat` | `openai_compat` (OpenAI, vLLM, LM Studio, llama.cpp server, Together, Groq, OpenRouter…) \| `ollama` \| `anthropic` |
| `model` | str | `""` | required when enabled, e.g. `gpt-4o-mini` or `qwen2.5:14b` (ollama) |
| `base_url` | str | `""` | empty = provider default; point at your own vLLM/LM Studio endpoint |
| `api_key_env` | str | `DATAFACTORY_API_KEY` | env var holding the key (openai_compat/anthropic) |
| `timeout_seconds` | float | `45` | per-request timeout |
| `max_retries` | int | `2` | bounded retries with exponential backoff + jitter (transient errors only) |
| `max_tokens` | int | `1200` | completion budget |
| `temperature` | float | `0.1` | low = deterministic-ish extraction |
| `min_confidence` | float | `0.5` | below this the AI understanding is rejected → recorded deterministic fallback |
| `cache` | bool | `true` | responses cached in `<workdir>/nlu_cache.json` (atomic writes, bounded, keyed by request+provider+model+prompt+schema version) |
| `prompt_version` | str | `"2026.12"` | changing it invalidates cached responses |

```yaml
# local model, zero data egress (Ollama):
ai:
  enabled: true
  provider: ollama
  model: qwen2.5:14b
# any OpenAI-compatible local server (vLLM / LM Studio / llama.cpp):
ai:
  enabled: true
  provider: openai_compat
  model: meta-llama/Llama-3.1-8B-Instruct
  base_url: http://127.0.0.1:8000/v1
```

Honesty: `planner_meta.mode` is `"ai"` only after a real completion +
strict JSON validation; every fallback carries `fallback_reason`; a model
answer failing the schema never reaches the engine; clarification
questions (`needs_clarification`) abort planning with the question instead
of a guessed subject.

## `llm` (optional)

| key | default |
|---|---|
| `enabled` | `false` |
| `provider` | `openai_compat` \| `ollama` \| `none` |
| `base_url` | `""` (provider default) |
| `api_key_env` | `DATAFACTORY_API_KEY` |
| `model` | `""` |
| `temperature` / `max_tokens` | `0.2` / `2048` |
| `use_tool_calling` | `true` |
| `timeout_seconds` | `60` | v0.6: per-call timeout; hanging models cancel |
| `max_retries` | `2` | transient errors only (429/5xx/network), exponential backoff + jitter; 4xx fail fast |
| `max_response_bytes` | `1000000` | oversized/malformed responses are rejected and the deterministic plan is used |
| `cache_plans` | `true` | reuse refined plans, keyed by normalized request + taxonomy version |

## `monitor`

| key | default |
|---|---|
| `progress_interval_seconds` | `5` |
| `sample_interval_seconds` | `2` |
| `write_jsonl_log` | `true` → `workdir/progress.jsonl` |

## `provider_options` examples

```yaml
provider_options:
  pypi:
    max_results: 9000          # package budget
    concurrency: 8             # parallel JSON fetches
    prefix: "py"               # optional simple-index prefix filter
    packages: [requests, flask]  # explicit package list (skips discovery)
  npm:
    max_results: 2500
    query: "react hooks"       # override the derived search query
    include_readme: true
  github:
    max_results: 800
    sort: stars                # stars | forks | updated
    query: "topic:python"      # raw search query override
  web:
    seed_urls: ["https://docs.python.org/3/"]
    use_search: false          # skip search engines
    max_pages: 300
    max_depth: 3
  docs:
    seed_urls: ["https://example.org/docs/"]
    sitemap_max_urls: 500
  commoncrawl:
    match_patterns: ["docs.python.org/*"]
    max_results: 200
  huggingface:
    query: "python tutorials"
    max_results: 100
  reference:                  # curated, license-checked tutorials (built-in list)
    sources: [...]            # optional extra source dicts (see below)
  reference_library:          # extended curated manuals, collected in batches
    sources: [...]
```

## Environment examples

```bash
export DATAFACTORY_WORKDIR=data
export DATAFACTORY_TARGET_SIZE="10 GB"
export DATAFACTORY_NETWORK__PER_HOST_RPS=4
export DATAFACTORY_NETWORK__RESPECT_ROBOTS=true
export DATAFACTORY_PLANNER_MODE=ai
export DATAFACTORY_AI__ENABLED=true
export DATAFACTORY_AI__PROVIDER=ollama
export DATAFACTORY_AI__MODEL=qwen2.5:14b
export DATAFACTORY_EXPORT__FORMATS="jsonl,parquet"
```


## `retention`

| key | default | notes |
|---|---|---|
| `keep_raw` | `false` | keep `stages/raw` after a successful export |
| `keep_intermediate` | `false` | keep `stages/extracted`, `stages/cleaned`, `stages/rejected` |
| `delete_workdir_on_success` | `false` | reserved (not yet implemented) |

The verified stage and the export directory are always kept. Cleanup also
works ad hoc: `datafactory cleanup --workdir workdir [--all]`.

## `collect` additions

| key | default | notes |
|---|---|---|
| `cache_dir` | `""` | content-addressed cache root; empty = `<workdir>/cache` |
| `max_cache_bytes` | `2 GB` | hard budget; oldest entries evicted first |

## `quality` additions

| key | default | notes |
|---|---|---|
| `code_verification` | `true` | static syntax checks for code records (Python AST; optional tree-sitter) |
| `execute_code_tests` | `false` | opt-in sandboxed subprocess execution of Python code |

## `export` additions

| key | default | notes |
|---|---|---|
| `adapter_format` | `""` | `""` canonical v2 schema, `chat`, or `instruction_io` |

## Provider options of note

| provider | option | default | meaning |
|---|---|---|---|
| `github` | `fetch_archives` | `false` | also collect repo tarballs (streamed, verified, cached) |
| `github` | `archive_max_repos` | `0` | how many repos to fetch as archives |
| `github` | `archive_max_bytes` | `64 MB` | per-archive download cap |
| `github` | `archive_max_files` / `archive_max_total` | `2000` / `32 MB` | extraction caps |
| `local` | `paths` | `[]` | files/directories to read (offline) |
| `local` | `include` / `exclude` | `[]` | glob filters on file names |
| `local` | `license` | `""` | license to attribute to local files |
| `reference` / `reference_library` | `sources` | built-in curated list | extra source dicts: `repo`, `ref`, `paths` (files or directories), `license`, optional `exclude`, `substitutions`, `batch` (files per round-robin batch; `0` = all) and `extended: true` (collect via `reference_library` instead of `reference`) |
| `reference` / `reference_library` | `concurrency` | `4` | parallel file fetches per source |
