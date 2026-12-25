# Troubleshooting

## Provider failures

* Check `datafactory status --workdir <dir>` → `recent events` and the
  manifest's `extra.provider_report`: each provider reports
  `contributed` / `no_data` / the error string. One broken provider never
  blocks the others (circuit breaker after `network.circuit_breaker_failures`
  consecutive errors, cooldown `network.circuit_breaker_cooldown`).
* 401/403 → set `GITHUB_TOKEN` / `GITLAB_TOKEN` / `HF_TOKEN` (env var; never
  a flag). Gated HF datasets need `HF_TOKEN`.
* The sandbox you run in may restrict egress: recorded runs in a
  PyPI/GitHub-only environment use those sources; `local` always works
  offline (`provider_options.local.paths`).
* Search-driven discovery (`web`) can legitimately find nothing reachable —
  the run still finishes and reports the shortfall honestly
  (`extra.shortfall` states why the target was missed and what to try).

## No GPU / GPU questions

* `datafactory doctor` prints the honest answer. Without NVIDIA hardware
  (or without the optional `torch` extra) the effective mode is `cpu` and
  every GPU-capable stage reports `NOT_RUN` — nothing is downloaded and
  nothing pretends to be accelerated.
* GPU near-dup candidate generation is opt-in: `quality.gpu_minhash: true`
  **and** `--hardware gpu|hybrid` **and** torch+CUDA present. Exact
  Jaccard verification always stays on the CPU, so results are identical
  either way.
* A GPU machine will not speed up the current pipeline by default — the
  CPU path is the measured default (see BENCHMARKS.md).

## Low RAM

* The RAM budget defaults to a 15 GiB target and **scales down
  automatically** to 70% of measured available memory; override with
  `--memory-budget 2GB`.
* Streaming: every stage is record-at-a-time with bounded queues; peak RSS
  for a 4000-document run is ~190 MB. If you still hit memory limits,
  lower `--batch-size` and `collect.max_raw_bytes`.
* Inspect the honest numbers: `manifest["extra"]["resources"]` records the
  measured peak RSS and budget.

## Stalled discovery / collection

* `datafactory status` shows the frontier (pending/processing/done) and
  stage sizes; "waiting for provider" vs "processing" are separate states
  in progress logs.
* Common causes: robots.txt disallow (set `respect_robots: false` only if
  you have the right to), per-host rate limit waits
  (`network.rate_limit_max_wait`), tiny `--target-size` reached early.
* Interrupted runs are safe: pause with Ctrl+C (checkpointed) and
  `datafactory resume --workdir <dir>` — no duplicate records (content-
  addressed ids + the exact/near-dup indexes), and the previous export is
  never destroyed by a failed run (staging + atomic swap).

## Resume / output questions

* "Where are my files?" → `export/<dataset>/data-*.jsonl` (clean training
  rows) and `source-*.jsonl` (provenance). The manifest's
  `provenance.separation_ok` proves they reconcile.
* `datafactory inspect --workdir <dir>` recounts the export files and
  schema-validates them; `datafactory validate --input <data.jsonl> --strict`
  additionally checks provenance leakage per row.
* If the target size was not reached, the report says why (budget exhausted,
  provider shortfall, strict quarantine) — the system never pads with
  duplicates or filler.
