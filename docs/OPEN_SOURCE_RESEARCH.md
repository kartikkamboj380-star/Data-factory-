# Open-source research — what we studied, adopted, adapted, or rejected

Studied for the v0.4 speed + quality upgrade (section B of the master
instructions). Versions/licenses verified against PyPI at decision time
(2026-12-21). **Nothing was copied verbatim from any project**; adopted
components are used through their public APIs as optional dependencies, and
idea-level adaptations are noted. All are Apache-2.0/MIT — mutually
compatible with this repo's MIT license.

## Evaluated frameworks

| Project | Version studied | License | What it solves | Decision | Why |
|---|---|---|---|---|---|
| [HF DataTrove](https://github.com/huggingface/datatrove) | 0.11.0 | Apache-2.0 | distributed processing pipelines (readers/filters/executors) | **optional adapter** (`datafactory.integrations`, `datatrove` extra) | measured: JsonlReader 0.122 s/10k docs vs 0.031 s plain loop on our 2-CPU sandbox — its process-pool design pays off only at cluster scale. Idea reused: per-stage stat plumbing. |
| [AllenAI Dolma](https://github.com/allenai/dolma) | 1.2.1 | Apache-2.0 | pretraining corpus curation (taggers, dedup, PII redaction toolkit) | **ideas only, no dependency** | AWS-oriented toolchain; heavyweight for a CPU-light base. Idea reused conceptually: per-record quality *taggers* (our `content_analysis` checks are structured like Dolma taggers: cheap, independent, evidence-recording) and separate exact/near-dup reporting. |
| [NVIDIA NeMo Curator](https://github.com/NVIDIA/NeMo-Curator) | 1.4.0 | Apache-2.0 | GPU-accelerated curation (fuzzy dedup, quality classifiers) | **deferred** | no GPU hardware in this environment → cannot benchmark honestly (spec: never claim unmeasured GPU benefit). The `gpu` extra stays reserved; fallback semantics tested (`test_i16`). |
| [Argilla Distilabel](https://github.com/argilla-io/distilabel) | 1.5.3 | Apache-2.0 | LLM-based instruction-dataset generation & judging | **rejected for now** | requires an LLM server; our quality gates are rule/evidence-based and deterministic. Revisit only for optional LLM-assisted subtopic routing with explicit provenance of generated content. |

## Component-level candidates

| Area | Candidate | License | Decision |
|---|---|---|---|
| HTML extraction | [trafilatura](https://github.com/adbar/trafilatura) 2.4.0 | Apache-2.0 | **adopted as optional preferred extractor** (`web` extra): measured 1.3 ms/doc vs 2.7 ms built-in, equal fixture quality; graceful fallback keeps CPU-only installs dependency-free. |
| HTML extraction | [selectolax](https://github.com/ruslanLetkeman/selectolax) | MIT | **considered, not adopted**: it is a fast *parser* (lexbor), but the bottleneck this codebase measures is readability extraction, which trafilatura already covers and the built-in bs4 path covers dependency-free. A third HTML stack would add maintenance surface without a measured quality gap. |
| Near-duplicate detection | [datasketch](https://github.com/ekzhu/datasketch) 2.1.0 | MIT | **optional**; the built-in deterministic MinHash+LSH (fused-permutation optimization, identical signatures) is faster at our scale and dependency-free. datasketch remains available for users who want its MinHash LSH at larger scale. |
| SQL analytics | [duckdb](https://duckdb.org/) 2.0.1 | MIT | **optional** (`duckdb` extra) for post-hoc quality reports over exports. |
| Columnar formats | [pyarrow](https://arrow.apache.org/) 27.0.0 | Apache-2.0 | **optional** (`parquet` extra): sharded Parquet export + row-group streaming local input. Benchmarked against JSONL in BENCHMARKS.md. |
| Language identification | [lingua-language-detector](https://github.com/pemistahl/lingua-py) 2.2.0, [langdetect](https://github.com/Mimino667/langdetect) 1.0.9 | Apache-2.0 / MIT | **rejected as dependencies** (lingua requires Python ≥3.12 + large model data; langdetect is non-deterministic with seed hacks). Instead: a **transparent heuristic** (script detection + calibrated English-stopword coverage) that honestly returns `unknown` below threshold — no model downloads, deterministic, ~µs per record. Recorded as language *evidence* with confidence. |
| JSONL/Arrow processing | plain `json` + orjson-optional | — | plain stdlib json with compact separators; orjson rejected as default (C-extension availability varies; stdlib fast enough at measured rates). |
| Safe code parsing | tree-sitter-languages (existing optional) | MIT | unchanged: syntax checks for non-Python code when installed; honest `NOT_RUN` otherwise. |

## Rejected / avoided

* **Non-deterministic language detectors** (langdetect) — reproducibility requirement.
* **Any dependency that downloads models at import time** — the spec forbids
  model downloads for basic cleaning; our checks are pure compiled regexes.
* **License-incompatible combinations** — all adopted licenses (Apache-2.0,
  MIT) are compatible with MIT attribution; THIRD_PARTY_NOTICES.md updated.

## Tested versions (this environment)

Python 3.11.2 · trafilatura 2.4.0 · datatrove 0.11.0 · datasketch 2.1.0 ·
duckdb 2.0.1 · pyarrow 27.0.0 · httpx (base) · pytest 8.x.  CPU-only
operation (no torch / no nemo-curator installed) is asserted by
`tests/test_speed_quality_v04.py::test_i15_cpu_only_imports_clean`.
