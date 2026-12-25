# Providers: capabilities, limits, licensing

Selection is planned per dataset: the planner picks providers by topic,
language ecosystem and task type, and the plan shows each provider, its
byte budget, its collection tier and the rationale. `datafactory providers`
lists what is registered in the current install.

| provider | what it collects | auth | rate limiting | license handling |
|---|---|---|---|---|
| `reference` / `reference_library` | curated, license-checked official docs/tutorials (CPython, pytest, mypy, …) at pinned refs | none | polite round-robin across sources | license verified from the repo; curated tier runs first |
| `github` | repo search + READMEs/docs via REST API | optional `GITHUB_TOKEN` | per-host limiter, backoff | repo license API normalized to SPDX |
| `gitlab` | project search + READMEs (REST v4, self-hosted via `base_url`) | optional `GITLAB_TOKEN` | same | same |
| `pypi` | package long-descriptions (Python docs/tutorials) | none | per-host limiter | declared classifiers |
| `npm` | package READMEs (JS/TS ecosystem) | none | same | declared license field |
| `crates` / `nuget` / `maven` | ecosystem-specific metadata | none | same | declared license fields |
| `huggingface` | dataset cards + **streamed rows** (incremental offset cursors, never full upfront download) | optional `HF_TOKEN` for gated datasets | per-host limiter | card license metadata |
| `docs` | deep crawl of documentation-shaped pages (sitemap-first) | none | robots + per-host limiter + crawl delays | site-declared / config license |
| `web` | search-driven seed discovery + scoped crawl | none | search-engine friendly delays | config policy; unknown licenses quarantined by default |
| `commoncrawl` | CDX index + WARC records | none | modest fetch rates | no per-record license — policy applies |
| `local` | user-provided files: text/markdown/HTML/JSONL/JSON/CSV/TSV/Parquet | n/a | n/a | `provider_options.local.license` |

Rules the engine enforces for every provider:

* documented public endpoints only; no paywall/auth/anti-bot bypass;
* `robots.txt` honored (on by default), per-host rate limits + circuit
  breakers after consecutive failures (failing providers are temporarily
  benched instead of hammered);
* retry with exponential backoff + jitter; permanent errors (401/403/404)
  fail fast and are reported per provider in the manifest
  (`extra.provider_report` — "contributed" vs "no_data" vs the error);
* budgets are allocated across providers with explicit weights, and the
  export round-robins across sources so no single source dominates;
* licensing: normalized to SPDX where possible; **unknown licenses are
  quarantined by default** (strict mode always), and users are responsible
  for confirming their rights to use collected material.

Search-driven providers (`web`, `docs`) receive the planner's per-subtopic
query plan, so subtopic coverage actually executes instead of being
documentation-only. Each candidate record keeps the provider in its
provenance (`source.jsonl`), and `extra.distributions.subtopic` in the
manifest shows realized coverage vs the plan.
