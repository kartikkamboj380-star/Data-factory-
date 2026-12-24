"""Hugging Face-compatible dataset layout.

Produces a self-contained folder that ``load_dataset("<out>/hf")`` reads::

    <out>/hf/
      README.md          dataset card (YAML front matter, splits, licenses)
      data/{train,validation,test}-00000.jsonl
      dataset_info.json
      splits.json
      ATTRIBUTIONS.tsv   source URL, license and record count per source

Nested objects (``fields``, ``trust``, ``meta``) are stored as JSON strings:
their keys differ between record types, which breaks Arrow schema inference.
Splits are grouped by source project (see :mod:`.splits`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .splits import SPLITS
from .writers import json_line

log = logging.getLogger("datafactory.hf")

_ROW_COLUMNS = ("id", "record_type", "schema_version", "text", "prompt",
                "content", "title", "topic", "subtopic", "language",
                "difficulty", "region", "origin", "created_at")
# Hub license identifiers for SPDX ids (others are declared as "other")
_HUB_LICENSES = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "bsd-3-clause-clear", "isc", "mpl-2.0", "gpl-2.0", "gpl-3.0",
    "lgpl-2.1", "lgpl-3.0", "agpl-3.0", "cc0-1.0", "cc-by-2.0",
    "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
    "cc-by-nc-4.0", "unlicense", "wtfpl", "zlib", "artistic-2.0",
    "bsl-1.0", "epl-1.0", "epl-2.0", "eupl-1.1", "eupl-1.2", "postgresql",
}


def hf_row(view: dict[str, Any]) -> dict[str, Any]:
    """Flatten a CLEAN export view (dataset or adapter) to a stable schema.

    v0.6: data rows carry training content and task labels only.  License
    and attribution live in the dataset card (YAML front matter) and
    ATTRIBUTIONS.tsv — the HF-conventional places — and every row keeps its
    stable ``id`` to join back to ``source.jsonl`` in the parent export dir.
    """
    if "messages" in view or "output" in view and "record_type" not in view:
        row = {k: view[k] for k in ("messages", "instruction", "input",
                                    "output") if k in view}
        row["meta"] = json.dumps(view.get("meta", {}), ensure_ascii=False,
                                 sort_keys=True)
        return row
    row = {k: str(view.get(k) or "") for k in _ROW_COLUMNS}
    for key in ("fields",):
        row[key] = json.dumps(view.get(key) or {}, ensure_ascii=False,
                              sort_keys=True)
    return row


class SplitWriter:
    """Streams records into ``<hf>/data/<split>-00000.jsonl``."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.counts: dict[str, int] = {}
        self.bytes: dict[str, int] = {}
        self._files: dict[str, Any] = {}

    def write(self, split: str, view: dict[str, Any]) -> None:
        fh = self._files.get(split)
        if fh is None:
            path = self.data_dir / f"{split}-00000.jsonl"
            fh = self._files[split] = open(  # noqa: SIM115 - see close()
                path, "w", encoding="utf-8")
        line = json_line(hf_row(view))
        fh.write(line)
        self.counts[split] = self.counts.get(split, 0) + 1
        self.bytes[split] = self.bytes.get(split, 0) + len(line.encode())

    def close(self) -> None:
        for fh in self._files.values():
            fh.close()
        self._files = {}


def _hub_license(licenses: dict[str, int]) -> list[str]:
    ids = set()
    for spdx in licenses:
        hub = spdx.lower().removesuffix("-only").removesuffix("-or-later")
        ids.add(hub if hub in _HUB_LICENSES else "other")
    if len(ids) == 1 and "other" not in ids:
        return [f"license: {ids.pop()}"]
    if not licenses:
        return ["license: unknown"]
    return ["license: other", "license_name: mixed-per-record",
            "license_link: ATTRIBUTIONS.tsv"]


def _size_category(n: int) -> str:
    bounds = (("n<1K", 1_000), ("1K<n<10K", 10_000),
              ("10K<n<100K", 100_000), ("100K<n<1M", 1_000_000),
              ("1M<n<10M", 10_000_000))
    return next((name for name, top in bounds if n < top), "10M<n<100M")


def write_hf_layout(out_dir: Path, manifest: dict[str, Any],
                    splits: SplitWriter,
                    attributions: dict[str, tuple[str, int]],
                    adapter: str = "") -> Path:
    """Write the card and metadata around the split files in ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = manifest.get("dataset_name", "dataset")
    topic = manifest.get("topic", "")
    licenses = manifest.get("licenses", {})
    counts = {s: splits.counts[s] for s in SPLITS if s in splits.counts}
    n_records = sum(counts.values())
    languages = sorted(manifest.get("languages", {}))

    front = ["---", f"pretty_name: {json.dumps(name, ensure_ascii=False)}",
             *_hub_license(licenses)]
    if languages:
        front += ["language:", *[f"- {code}" for code in languages]]
    front += ["size_categories:", f"- {_size_category(n_records)}",
              "task_categories:", "- text-generation"]
    if counts:
        front += ["configs:", "- config_name: default", "  data_files:"]
        for split in counts:
            front += [f"  - split: {split}",
                      f"    path: data/{split}-*.jsonl"]
    front.append("---")

    quality = manifest.get("quality", {})
    fields_note = (
        "Fine-tuning adapter rows: model-facing content plus `meta` (JSON)."
        if adapter else
        "`fields` and `trust` are JSON strings. `trust` gives a separate "
        "status per dimension (source, license, topic relevance, "
        "completeness, language, factual, code); `LIKELY` is not "
        "verification.")
    splits_note = (
        "Assigned per source project (deterministic), so related records "
        "never straddle train and evaluation.")
    licenses_note = (
        "Each record keeps its source's license; see ATTRIBUTIONS.tsv. "
        "Records with unknown licenses are not included in a redistributable "
        "export unless the run explicitly allowed them.")
    lines = [
        f"# {name}", "",
        f"{topic or 'Dataset'} collected and cleaned by DATA FACTORY.", "",
        "## Statistics", "", "| metric | value |", "|---|---|",
        f"| records | {n_records} |",
        f"| splits | {', '.join(f'{k}: {v}' for k, v in counts.items())} |",
        f"| verified | {quality.get('verified_records', 0)} |",
        f"| likely | {quality.get('likely_records', 0)} |",
        f"| sources | {manifest.get('sources', {}).get('by_provider', {})} |",
        f"| licenses | {licenses} |", "",
        "## Fields", "",
        fields_note, "",
        "## Splits", "",
        splits_note, "",
        "## Licenses and attribution", "",
        licenses_note, "",
        "## Loading", "", "```python", "from datasets import load_dataset",
        'ds = load_dataset("path/to/this/folder")', "```", "",
    ]
    (out_dir / "README.md").write_text("\n".join(front + [""] + lines),
                                       encoding="utf-8")
    info = {
        "description": f"{topic or name} - created by DATA FACTORY",
        "license": "; ".join(sorted(licenses)) or "unknown",
        "splits": {s: {"name": s, "num_examples": n,
                       "num_bytes": splits.bytes[s]}
                   for s, n in counts.items()},
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "splits.json").write_text(
        json.dumps({s: {"files": [f"data/{s}-00000.jsonl"],
                        "num_examples": n} for s, n in counts.items()},
                   indent=2), encoding="utf-8")
    write_attributions(out_dir / "ATTRIBUTIONS.tsv", attributions)
    log.info("HF-compatible layout written to %s", out_dir)
    return out_dir


def write_attributions(path: Path,
                       attributions: dict[str, tuple[str, int]]) -> None:
    """source URL, license and record count of every exported source."""
    rows = ["source_url\tlicense\trecords"]
    rows += [f"{url}\t{lic or 'unknown'}\t{n}"
             for url, (lic, n) in sorted(attributions.items())]
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")
