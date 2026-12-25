# Dataset & provenance schema (v0.6 — export schema 3.0)

This is the contract between the two files every export produces. The
separation is **non-negotiable**: the training file never carries provenance,
the provenance file never carries training content, and the manifest proves
the two reconcile.

```
export/<dataset-name>/
    data-00000.jsonl      # clean training rows (sharded at export.shard_size)
    source-00000.jsonl    # provenance map, one row per dataset record
    manifest.json         # counts, checksums, provenance reconciliation
    splits.json           # per-record train/validation/test assignment
    quarantine.jsonl      # rejected/uncertain records with reason codes
    README.md             # dataset card
    report.md             # run report
    metrics.json          # per-stage ledgers (atomic + checksummed)
    ATTRIBUTIONS.tsv      # source URL, license, record count per source
    hf/                   # optional HF-compatible layout (clean rows)
```

## data-*.jsonl — the clean dataset (schema 3.0)

Stable field order (also the CSV/Parquet column set):

| field | type | meaning |
|---|---|---|
| `id` | string | stable content-addressed id (24 hex chars) — the join key |
| `record_type` | string | `coding_qa`, `qa`, `code`, `docs_chunk`, `document`, `gk`, `math`, `mcq`, … |
| `schema_version` | string | `"3.0"` |
| `text` | string | canonical combined content |
| `title` | string | content-derived title |
| `prompt` | string | model-facing question/instruction (`""` when N/A) |
| `content` | string | model-facing answer/content (`""` when text IS the content) |
| `fields` | object | typed payload (instruction/input/output/question/answer/code/…) validated by `schemas.py` |
| `topic` | string | short content-derived label (never the user prompt) |
| `subtopic` | string | subtopic label |
| `language` | string | detected BCP-47-ish tag (empty = unknown) |
| `difficulty` | string | `beginner`/`intermediate`/`advanced`/`expert` (empty = not classified) |
| `region` | string | regional context (e.g. `"IN"`) |
| `content_type` | string | `text` \| `markdown` \| `code` \| … |
| `origin` | string | `collected` \| `synthetic` — synthetic records are marked **in the dataset file** |
| `created_at` | string | record creation timestamp |

**Forbidden in this file** (mechanically checked by
`schemas.has_provenance_leak`, asserted in tests and by
`datafactory validate`): anything starting with `source`, `quality`,
`verdict`, `trust`, `license`, `collected_at`, `extraction`, `http_`,
`duplicate_of`, `checks`, `verification`.

Adapter exports (`chat`, `instruction_io`) carry model-facing content plus a
`meta` object with **identity/task labels only** (id, record_type, topic,
difficulty, language) — license/source_url/redistributable moved to
`source.jsonl` in v0.6.

## source-*.jsonl — the provenance map

One row per exported dataset record, keyed by the same `id`.

| field | meaning |
|---|---|
| `id` | the dataset record id |
| `dataset_schema_version` | `"3.0"` |
| `origin` | `collected` \| `synthetic` |
| `synthetic` | bool — synthetic records never claim external sources (`sources: []`) |
| `sources` | list of source entries (see below); one per genuine input |
| `license` | declared SPDX id (normalized) or `""` |
| `license_status` | `declared` \| `unknown` — **never** `verified` unless a license check actually ran |
| `verdict` | final quality verdict (VERIFIED/LIKELY/UNCERTAIN/INVALID/NOT_RUN) |
| `trust` | per-dimension statuses (source, license, topic_relevance, completeness, language, factual, duplicate, code) |
| `quality` | status, checks passed/failed, full verification evidence, reason codes, quality scores |
| `duplicate_of` | id of the kept record when this one is a near-duplicate |
| `extraction` | extractor details incl. license evidence |
| `pipeline` | engine name + record schema version (transformation info) |

Source entry:

| field | meaning |
|---|---|
| `provider` | `github`, `pypi`, `web`, `reference`, `local`, … |
| `url` | canonical source URL (or `file://` for local inputs) |
| `repository_or_dataset` | provider-specific id (repo slug, package name, path) |
| `license` | the source's declared license |
| `license_family` | permissive / copyleft / non-commercial / unknown |
| `retrieved_at` | when this source was fetched |
| `http_status` | response status (0 = not applicable) |
| `content_bytes` | original payload size |
| `role` | `primary` \| `corroboration` — corroboration URLs come from the verifier's evidence, so multi-source records are represented faithfully |

Unknown/missing values are recorded as empty strings or `"unknown"` — never
fabricated. A `VERIFIED` verdict always carries the evidence that supports it.

## Reconciliation (manifest.json["provenance"])

Recounted from the actual files after every export:

```jsonc
{ "dataset_records": 7268, "source_records": 7268,
  "dataset_unique_ids": 7268, "duplicate_dataset_ids": [],
  "missing_provenance": [], "missing_provenance_count": 0,
  "orphan_sources": [], "orphan_source_count": 0,
  "counts_match": true, "id_sets_match": true,
  "malformed_dataset_lines": 0, "malformed_source_lines": 0,
  "provenance_leaks": [], "provenance_leak_count": 0,
  "separation_ok": true }
```

`separation_ok` is true only when: id sets match exactly, no duplicate ids,
no malformed lines, and zero leaked provenance fields. Checksums for both
file sets live in `file_checksums_sha256` and `source_checksums_sha256`.

## splits.json

`ratios`, `seed`, the grouping rule (by source project, so related records
never straddle splits), `counts`, and `record_ids` (split → list of dataset
ids). Deterministic for the same seed: a resumed run assigns identically.

## quarantine.jsonl

One compact row per considered-but-not-exported record: `id`, `record_type`,
`topic`, `verdict`, `reason_codes`, `origin`. Nothing is silently discarded;
full records stay in the workdir rejected store for audit/revalidation.

## Backward compatibility

v2.x exports (combined records with provenance in every row) remain readable
by any JSONL consumer; `schemas.export_view()` still produces the legacy
combined view for code that needs it. New exports use schema 3.0; run old
configs unchanged — the layout change is documented in `CHANGELOG.md` and
`manifest["dataset_schema"]`/`schema_version` fields state what a file is.
