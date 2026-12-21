"""Canonical record schema shared by all pipeline stages.

Every unit of data flowing through DATA FACTORY is a ``Record``.  Records are
serialized as JSON objects (one per line) in stage files so the pipeline can
stream arbitrarily large datasets without holding them in RAM.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .util import now_iso, sha256_text


class Stage(str, Enum):
    RAW = "raw"              # bytes as downloaded + basic metadata
    EXTRACTED = "extracted"  # structured text pulled out of the source
    CLEANED = "cleaned"      # after dedup / spam / encoding / boilerplate passes
    VERIFIED = "verified"    # final quality verdicts attached


class Verdict(str, Enum):
    VERIFIED = "VERIFIED"        # corroborated / demonstrably sound
    LIKELY = "LIKELY"            # plausible & useful, not fully verified
    UNCERTAIN = "UNCERTAIN"      # insufficient evidence or conflicting sources
    REJECTED = "REJECTED"        # malformed, irrelevant, broken (spec §5)
    INVALID = "INVALID"          # legacy alias of REJECTED (old workdirs)
    PENDING = "PENDING"          # not yet evaluated — never exported


class Origin(str, Enum):
    """Whether a record is original collected data or synthetic content."""

    COLLECTED = "collected"
    SYNTHETIC = "synthetic"


@dataclass
class Record:
    """A single dataset record.

    Field groups:
      identity/content - the payload itself
      provenance       - where it came from and when
      quality          - cleaning/verification results
    """

    # --- identity / content -------------------------------------------------
    id: str = ""
    text: str = ""
    title: str = ""
    content_type: str = "text"          # text | markdown | code | qa | ...
    language: str = ""                  # detected/declared BCP-47-ish tag
    topic: str = ""

    # --- provenance ---------------------------------------------------------
    source_url: str = ""
    source_provider: str = ""           # pypi | npm | github | web | cc | ...
    source_host: str = ""
    source_id: str = ""                 # provider-specific id (package name...)
    license: str = ""
    collected_at: str = field(default_factory=now_iso)
    extracted_at: str = ""
    http_status: int = 0
    content_bytes: int = 0              # size of the original payload
    extraction: dict[str, Any] = field(default_factory=dict)  # extractor details

    # --- quality ------------------------------------------------------------
    verdict: str = Verdict.PENDING.value
    verdict_reasons: list[str] = field(default_factory=list)
    quality_scores: dict[str, float] = field(default_factory=dict)
    duplicate_of: str = ""
    origin: str = Origin.COLLECTED.value
    checks: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ util
    def compute_id(self) -> str:
        """Deterministic content-addressed id (stable across runs)."""
        basis = f"{self.source_url}\n{self.title}\n{self.text}"
        return sha256_text(basis)[:24]

    def finalize(self) -> "Record":
        if not self.id:
            self.id = self.compute_id()
        if not self.collected_at:
            self.collected_at = now_iso()
        return self

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if not include_text:
            d.pop("text", None)
        return d

    def to_json(self, include_text: bool = True) -> str:
        return json.dumps(self.to_dict(include_text=include_text),
                          ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def record_from_json(line: str) -> Record:
    return Record.from_dict(json.loads(line))
