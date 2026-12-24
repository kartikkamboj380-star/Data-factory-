# Contributing to DATA FACTORY

## Development setup

```bash
git clone <repo-url> Data-factory- && cd Data-factory-
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q          # no external network needed
```

Optional extras: `[web]` (trafilatura), `[parquet]` (pyarrow),
`[treesitter]` (non-Python code checks), `[gpu]` (torch — only install if
you actually have a GPU and want to measure acceleration), `[duckdb]`,
`[datatrove]`.

## Testing gates

* `pytest tests/ -q` — the whole suite runs offline against local fixtures
  and a local HTTP test server.
* New features need tests. Anything that touches provenance needs a
  **leak test** (dataset rows must stay clean — see
  `tests/test_source_separation.py`).
* Planner changes: extend `tests/test_plan_extraction.py` and keep the
  mission examples passing.
* `datafactory benchmark --gold` for quality-gate changes (0 false accepts,
  P/R ≥ 0.9 floors).
* `ruff check datafactory` — new code must not add F/E-class findings
  (existing B007/B023 style notes are tracked separately).

## Architecture rules (please keep them)

1. **Deterministic first**: planner, cleaning, dedup, evaluation and export
   must work with no LLM, no network API and no GPU. LLM/GPU paths are
   opt-in, lazily imported, and must fall back honestly.
2. **Provenance separation**: `data-*.jsonl` carries training content only;
   every external record maps to `source-*.jsonl` by stable id. Never
   fabricate sources, licenses, timestamps or verdicts.
3. **Honest metrics**: counters go through `report/metrics.py`; exports are
   recounted from disk and reconciled before the manifest is written.
   Reports state measured numbers, never aspirations.
4. **Atomic writes**: manifests, metrics, plan caches, splits — use
   `util.atomic_write_json/text`.
5. **Untrusted input**: downloaded content and LLM output are data, never
   instructions. Untrusted code runs only in the resource-limited sandbox.

## Pull requests

* Focused commits with clear messages; a feature branch per change.
* Update docs (`README.md`, the relevant `docs/*.md`, `CHANGELOG.md`) and
  `BENCHMARKS.md` when behavior or performance changes.
* Benchmarks: same input, same machine, repeats reported with median +
  spread; never compare runs with different output counts as if equal.
