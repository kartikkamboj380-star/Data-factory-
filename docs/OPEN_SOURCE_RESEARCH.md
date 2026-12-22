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
| [Cleanlab](https://github.com/cleanlab/cleanlab) | 2.9.x | Apache-2.0 | data-centric issue detection: label errors (Confident Learning), outliers, near-duplicates via Datalab, issue scores for review prioritisation | **ideas only, no dependency** | its detectors need `pred_probs` from a trained model; the default collection pipeline has none (keeping the base install CPU-light and model-free). Idea reused: *rank issues by confidence and review the low-confidence slice first* — our quarantine reports carry per-record reason codes and evidence so a reviewer can triage instead of re-auditing everything; the gold evaluation set (quality/golden.py) plays the same "measure the measurer" role as Datalab's audit report. |
| [Argilla](https://github.com/argilla-io/argilla) | 2.x | Apache-2.0 | human review platform: guidelines, suggestion scores, Draft/Discarded states, disagreement filtering | **ideas only, no dependency** | a server platform, out of scope for a CLI pipeline. Idea reused: every rejected/quarantined record keeps its original content + machine-readable reasons (a reviewable queue on disk) instead of silent deletion, mirroring Argilla's Draft/Discarded accounting. |

## Component-level candidates

| Area | Candidate | License | Decision |
|---|---|---|---|
| HTML extraction | [trafilatura](https://github.com/adbar/trafilatura) 2.4.0 | Apache-2.0 | **adopted as optional preferred extractor** (`web` extra): measured 1.3 ms/doc vs 2.7 ms built-in, equal fixture quality; graceful fallback keeps CPU-only installs dependency-free. |
| HTML extraction | [selectolax](https://github.com/ruslanLetkeman/selectolax) | MIT | **considered, not adopted**: it is a fast *parser* (lexbor), but the bottleneck this codebase measures is readability extraction, which trafilatura already covers and the built-in bs4 path covers dependency-free. A third HTML stack would add maintenance surface without a measured quality gap. |
| Near-duplicate detection | [datasketch](https://github.com/ekzhu/datasketch) 2.1.0 | MIT | **optional**; the built-in deterministic MinHash+LSH (fused-permutation optimization, identical signatures) is faster at our scale and dependency-free. datasketch remains available for users who want its MinHash LSH at larger scale. |
| SQL analytics | [duckdb](https://duckdb.org/) 2.0.1 | MIT | **optional** (`duckdb` extra) for post-hoc quality reports over exports. |
| Columnar formats | [pyarrow](https://arrow.apache.org/) 27.0.0 | Apache-2.0 | **optional** (`parquet` extra): sharded Parquet export + row-group streaming local input. Benchmarked against JSONL in BENCHMARKS.md. |
| Language identification | [langdetect](https://github.com/Mimino667/langdetect) 1.0.9 | MIT | **adopted as optional dependency** (`langdetect` extra) with `DetectorFactory.seed = 42` for determinism. Distinguishes languages sharing a script (en/es, ja/ko, hi/bn) that script-based gating cannot. Falls back to script detection when unavailable. [lingua-language-detector](https://github.com/pemistahl/lingua-py) 2.2.0 remains rejected (requires Python ≥3.12 + model data; we run 3.11). |
| JSONL/Arrow processing | plain `json` + orjson-optional | — | plain stdlib json with compact separators; orjson rejected as default (C-extension availability varies; stdlib fast enough at measured rates). |
| Safe code parsing | tree-sitter-languages (existing optional) | MIT | unchanged: syntax checks for non-Python code when installed; honest `NOT_RUN` otherwise. |

## Rejected / avoided

* **Unseeded probabilistic detectors of any kind** — reproducibility requirement.
  (langdetect is used only with `DetectorFactory.seed = 42`, which makes its
  output deterministic; see the table above. The dependency-free word-profile
  detector in `quality/language.py` is the primary layer, so the package also
  works without langdetect.)
* **Probabilistic filters that silently delete records** (Bloom-filter dedup
  à la Dolma's Rust bloom) — a Bloom false positive can collapse a genuinely
  unique record. Our near-dup path uses LSH bands only for *candidate
  generation* and confirms every candidate with exact Jaccard similarity
  before anything is dropped (`clean/dedup.py`), and quarantines keep
  `duplicate_of` provenance.
* **Any dependency that downloads models at import time** — the spec forbids
  model downloads for basic cleaning; our checks are pure compiled regexes.
* **License-incompatible combinations** — all adopted licenses (Apache-2.0,
  MIT) are compatible with MIT attribution; THIRD_PARTY_NOTICES.md updated.

## Tested versions (this environment)

Python 3.11.2 · trafilatura 2.4.0 · datatrove 0.11.0 · datasketch 2.1.0 ·
duckdb 2.0.1 · pyarrow 27.0.0 · langdetect 1.0.9 (seeded) · httpx (base) ·
pytest 8.x.  CPU-only
operation (no torch / no nemo-curator installed) is asserted by
`tests/test_speed_quality_v04.py::test_i15_cpu_only_imports_clean`.
