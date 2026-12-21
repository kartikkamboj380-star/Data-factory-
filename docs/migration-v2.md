# Migrating DATA FACTORY v1 workdirs & configs → v2.0

v2 is backward-compatible by design: **every new config key has a default**,
old YAML files load unchanged, and **no work directory is ever deleted
automatically**.  This note lists what changed behaviourally.

## Old configs (`config/*.yaml` from v1)

| v1 key | v2 behaviour |
|---|---|
| *(any valid v1 YAML)* | loads as-is; new sections (`accel`, `resources`) default automatically |
| `export.include_unverified` / `include_uncertain` | still honoured as the **legacy acceptance policy** when `quality.accepted_labels` is empty (default) |
| `crawl.concurrency` | now the **starting** limit of the adaptive tuner (`crawl.adaptive_concurrency: true` by default). Set `adaptive_concurrency: false` for strictly fixed workers |
| `export.formats`, `shard_size`, `hf_compatible`, `checksums` | unchanged |

New keys (all optional): `accel.mode/gpu_batch_size/vram_margin_gb`,
`resources.workers/memory_budget_gb/memory_pressure_margin`,
`crawl.adaptive_concurrency/max_concurrency/tuner_window_*`,
`quality.min_quality_score/accepted_labels/validate_code_syntax/
redact_emails/safety_filter`,
`export.overwrite/task_format/provenance`.

## Old work directories (`workdir-*`)

* **Never deleted.** v2 refuses to overwrite a *completed* export
  (`export/…/manifest.json` exists) unless you pass `--force` or set
  `export.overwrite: true`.  Partial exports (no manifest) are rebuilt.
* **Resume works across versions** for paused/failed jobs:
  `datafactory resume --workdir <dir>` — stage files, sqlite checkpoints
  and the `processed` table are format-compatible.
* **Stage files keep their old labels.** v1 wrote `INVALID`; v2 writes
  `REJECTED` for the same records. Both are treated as the rejected class
  everywhere (export policy, reports, `invalid` manifest key kept as an
  alias of `rejected`).

## Export layout changed (spec §4)

| | v1 | v2 (default) |
|---|---|---|
| training rows | content + provenance mixed in every row | **clean task-schema rows only** (`instruction`/`qa`/`code`/`docs`) |
| provenance | same rows | **`provenance-*.jsonl` sidecar** joined on `id` (+ `manifest.json`) |
| rejected records | stage dir only | stage dir **+ `rejected-00000.jsonl` with reasons** |

Legacy consumers can restore the old merged rows with
`export.provenance: inline` (or `export.provenance: none` to drop the
sidecar).

## Label vocabulary (spec §5)

```
v1:  VERIFIED | INVALID | UNCERTAIN | (PENDING)
v2:  VERIFIED | LIKELY   | UNCERTAIN | REJECTED | (PENDING — never exported)
```

* `INVALID` → `REJECTED` (same meaning, spec wording).
* `LIKELY` is new: plausible + fully provenance'd but not independently
  corroborated (previously counted as `UNCERTAIN`).
* `PENDING` can never reach an export: with a verifier attached it gets a
  real verdict on the fly; otherwise it is skipped and counted.

## What stayed the same

Commands (`run/resume/status/report/init/providers`), CLI flags,
environment overrides (`DATAFACTORY_<SECTION>__<KEY>`), robots/rate-limit
behaviour, checkpoint/pause/resume flow, manifest schema (only *added*
keys), Hugging Face layout files.
