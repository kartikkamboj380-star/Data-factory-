# Third-party notices

DATA FACTORY is MIT-licensed. It depends on and is inspired by these excellent
open-source projects:

## Runtime dependencies

| Project | License | Why |
|---|---|---|
| [httpx](https://github.com/encode/httpx) | BSD-3-Clause | async HTTP client (connection pooling, HTTP/2 optional, streaming) |
| [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/) | MIT | HTML parsing |
| [lxml](https://lxml.de/) | BSD-3-Clause | fast HTML parser backend |
| [PyYAML](https://pyyaml.org/) | MIT (Python) | configuration files |
| [pyarrow](https://arrow.apache.org/docs/python/) *(optional)* | Apache-2.0 | Parquet export with zstd compression |
| [tree-sitter-languages](https://github.com/gristlabs/tree-sitter-languages) *(optional)* | MIT | syntax checks for non-Python code |
| [trafilatura](https://github.com/adbar/trafilatura) *(optional, `web` extra)* | Apache-2.0 | preferred web main-content extractor (measured faster than the built-in fallback) |
| [datatrove](https://github.com/huggingface/datatrove) *(optional, `datatrove` extra)* | Apache-2.0 | optional adapter for reading/writing through HF DataTrove pipelines (not a default path) |
| [duckdb](https://duckdb.org/) *(optional, `duckdb` extra)* | MIT | in-process SQL analytics over exported datasets |
| [datasketch](https://github.com/ekzhu/datasketch) *(optional)* | MIT | MinHash/LSH near-duplicate detection |

## Dev / CI tools

| Project | License | Why |
|---|---|---|
| [pytest](https://pytest.org) / [pytest-asyncio](https://github.com/pytest-dev/pytest-asyncio) | MIT | test framework |
| [pip-audit](https://github.com/pypa/pip-audit) | Apache-2.0 | dependency vulnerability scanning |
| [detect-secrets](https://github.com/Yelp/detect-secrets) | LGPL-2.1 | secret scanning in CI |

## Projects studied for design reference (no code copied)

* [Hugging Face DataTrove](https://github.com/huggingface/datatrove) — pipeline
  stage/telemetry design; we implemented our own streaming stages.
* [NVIDIA NeMo Curator](https://github.com/NVIDIA/NeMo-Curator) — quality-filter
  taxonomies; our checks are original implementations.
* [AllenAI Dolma](https://github.com/allenai/dolma) — deduplication stage
  ordering (exact → near → final export pass).
* [datasketch](https://github.com/ekzhu/datasketch) — MinHash/LSH concepts; our
  banded LSH is a compact sqlite-backed implementation.

All third-party code used at runtime is consumed via standard package
dependencies with their own licenses intact. DATA FACTORY copies no source
from these projects; ideas are attributed here.
