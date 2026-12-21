"""Hugging Face-compatible dataset layout.

Produces:
  <out>/hf/
    README.md         - dataset card with YAML front-matter (HF standard)
    dataset_info.json - HF ``DatasetInfo`` JSON
    data/             - the exported shards (linked/copied paths referenced)
    splits.json       - split definitions (train/validation/test)

The structure is what ``datasets.load_dataset("json", data_files=...)`` and
the Hub's dataset card conventions expect.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..formats import TASK_COLUMNS

log = logging.getLogger("datafactory.hf")

_CARD_FEATURES = """\
  - name: id
    dtype: string
  - name: text
    dtype: string
  - name: title
    dtype: string
  - name: content_type
    dtype: string
  - name: language
    dtype: string
  - name: topic
    dtype: string
  - name: source_url
    dtype: string
  - name: source_provider
    dtype: string
  - name: source_id
    dtype: string
  - name: license
    dtype: string
  - name: collected_at
    dtype: string
  - name: verdict
    dtype: string
  - name: origin
    dtype: string
"""


def write_hf_layout(out_dir: Path, manifest: dict[str, Any],
                    data_files: dict[str, list[str]]) -> Path:
    """Write the HF dataset structure into ``out_dir`` (usually <export>/hf)."""
    out_dir = Path(out_dir)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # reference files (relative paths inside the package)
    rel_files = []
    for fmt, paths in data_files.items():
        for p in paths:
            rel = Path(p).name
            rel_files.append({"format": fmt, "file": f"data/{rel}"})

    name = manifest.get("dataset_name", "dataset")
    topic = manifest.get("topic", "")
    licenses = manifest.get("licenses", {})
    primary_license = max(licenses, key=licenses.get) if licenses else "unknown"
    n_records = manifest.get("records", {}).get("exported", 0)
    sizes = manifest.get("actual_sizes", {})

    # ------------------------------------------------------------ README
    yaml_lines = [
        "---",
        f"dataset_name: {name}",
        f"topic: {json.dumps(topic, ensure_ascii=False)}",
        f"dataset_type: {manifest.get('dataset_type', 'general')}",
        f"license: {primary_license}",
        f"data_created: {manifest.get('created_at', '')}",
        "task_categories:",
        "  - other",
        "language:",
        "  - en",
        "size_categories:",
        f"  - n{len(str(max(n_records, 1)))}",
        "source_datasets:",
        "  - web",
        "configs:",
        "  - config_name: default",
        "    data_files:",
        "      - split: train",
        "        data_files:",
    ]
    for rf in rel_files:
        if rf["format"] in ("jsonl", "parquet", "json"):
            yaml_lines.append(f"          - data/{Path(rf['file']).name}")
    yaml_lines.append("---")

    readme = "\n".join(yaml_lines) + f"""

# {name}

{topic or 'Dataset'} collected, cleaned and verified by **DATA FACTORY**
(autonomous AI dataset creation agent).

## Statistics

| metric | value |
|---|---|
| records | {n_records} |
| target size | {manifest.get('target_size', 'n/a')} |
| exported size | {sizes.get('exported_human', 'n/a')} |
| raw collected | {sizes.get('raw_human', 'n/a')} |
| verified | {manifest.get('quality', {}).get('verified_records', 0)} |
| uncertain | {manifest.get('quality', {}).get('uncertain_records', 0)} |
| rejected | {manifest.get('quality', {}).get('rejected_records', 0)} |
| sources (providers) | {manifest.get('sources', {}).get('by_provider', {})} |

## Collection

Training rows are **clean task-schema records** (`instruction`/`qa`/
`code`/`docs` fields) with no crawler annotations mixed in. Full
provenance — `source_url`, `source_provider`, `license`, `collected_at`,
content hash, `verdict` (`VERIFIED` / `LIKELY` / `UNCERTAIN`) — lives in
the separate `provenance-*.jsonl` sidecar joined on `id`, plus
`manifest.json` for audits and license compliance. Original collected
data is labeled `origin: collected`; synthetic augmentations (if any are
enabled) are labeled `origin: synthetic`.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("json", data_files="data/*.jsonl", split="train")
```

Full machine-readable metadata: `manifest.json` in the export root.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    # ------------------------------------------------------- dataset_info
    info = {
        "description": f"{topic or name} - created by DATA FACTORY",
        "citation": "",
        "homepage": "",
        "license": primary_license,
        "features": [
            {"name": name_, "dtype": "string"}
            for name_ in TASK_COLUMNS
        ],
        "splits": {
            "train": {
                "name": "train",
                "num_bytes": sizes.get("exported_bytes", 0),
                "num_examples": n_records,
            }
        },
        "download_size": sizes.get("exported_bytes", 0),
        "dataset_size": sizes.get("exported_bytes", 0),
        "size_in_bytes": sizes.get("exported_bytes", 0),
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # --------------------------------------------------------- splits.json
    splits = {
        "train": {
            "files": [rf["file"] for rf in rel_files
                      if rf["format"] in ("jsonl", "parquet", "json")],
            "num_examples": n_records,
        }
    }
    (out_dir / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("HF-compatible layout written to %s", out_dir)
    return out_dir
