"""Canonical record schema shared by all pipeline stages.

Every unit of data flowing through DATA FACTORY is a ``Record``.  Records are
serialized as JSON objects (one per line) in stage files so the pipeline can
stream arbitrarily large datasets without holding them in RAM.

Record structure (v2 schema)
----------------------------
A record is no longer one giant ``text`` blob.  Records carry:

* ``record_type``  - the task shape (document, qa, coding_qa, code, gk, ...)
* ``fields``       - the structured payload (instruction/input/output/question/
                     answer/code/explanation/tests/...), validated by
                     :mod:`datafactory.schemas` before export
* ``topic``/``subtopic`` - short, useful labels derived from content
                     (never the whole user prompt)
* provenance, license, quality verdict + evidence

Quality states
--------------
``VERIFIED``   all required checks passed with adequate evidence
``LIKELY``     strong but incomplete evidence (excluded from strict exports)
``UNCERTAIN``  insufficient evidence / conflicting sources -> quarantine
``INVALID``    failed checks (the REJECTED state) -> excluded from training
``NOT_RUN``    a mandatory validator could not run -> treated like UNCERTAIN
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .util import now_iso, sha256_text

# 2.1 adds the per-dimension ``trust`` object to the export view (additive)
SCHEMA_VERSION = "2.1"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"2.0", "2.1"})


class Stage(str, Enum):
    RAW = "raw"              # bytes as downloaded + basic metadata
    EXTRACTED = "extracted"  # structured text pulled out of the source
    CLEANED = "cleaned"      # after dedup / spam / encoding / boilerplate passes
    VERIFIED = "verified"    # final quality verdicts attached


class Verdict(str, Enum):
    VERIFIED = "VERIFIED"        # all required checks passed with evidence
    LIKELY = "LIKELY"            # strong but incomplete evidence
    UNCERTAIN = "UNCERTAIN"      # insufficient evidence / conflicts -> quarantine
    INVALID = "INVALID"          # REJECTED: demonstrably broken or wrong
    NOT_RUN = "NOT_RUN"          # mandatory validator could not run
    NOT_CHECKED = "NOT_CHECKED"  # alias: not evaluated by a particular check
    PENDING = "PENDING"          # not yet evaluated


class Origin(str, Enum):
    """Whether a record is original collected data or synthetic content."""

    COLLECTED = "collected"
    SYNTHETIC = "synthetic"


@dataclass
class Record:
    """A single dataset record.

    Field groups:
      identity/content - the payload itself (text + structured fields)
      provenance       - where it came from and when
      quality          - cleaning/verification results and evidence
    """

    # --- identity / content -------------------------------------------------
    id: str = ""
    text: str = ""
    title: str = ""
    content_type: str = "text"          # text | markdown | code | qa | ...
    language: str = ""                  # detected/declared BCP-47-ish tag
    topic: str = ""                     # short topic label (never the prompt)
    subtopic: str = ""
    record_type: str = "document"       # document | docs_chunk | qa | coding_qa | ...
    difficulty: str = ""                # beginner | intermediate | advanced | ""
    region: str = ""                    # e.g. "IN" for India-context datasets
    fields: dict[str, Any] = field(default_factory=dict)   # structured payload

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
    verification_evidence: list[dict[str, Any]] = field(default_factory=list)
    duplicate_of: str = ""
    origin: str = Origin.COLLECTED.value
    checks: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    # ------------------------------------------------------------------ util
    def compute_id(self) -> str:
        """Deterministic content-addressed id (stable across runs)."""
        if self.fields:
            basis = (f"{self.source_url}\n{self.title}\n{self.text}\n"
                     f"{json.dumps(self.fields, sort_keys=True, ensure_ascii=False)}")
        else:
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
        # json.dumps only reads the containers, so a shallow view suffices
        # (asdict's deep copy was one of the hottest paths of a run)
        d = {name: getattr(self, name) for name in _FIELD_NAMES}
        if not include_text:
            del d["text"]
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def add_evidence(self, validator: str, status: str, details: str = "") -> None:
        """Attach a machine-readable verification evidence entry.

        ``status`` is one of PASS | FAIL | NOT_RUN | INFO.
        """
        self.verification_evidence.append({
            "validator": validator,
            "status": status,
            "details": details[:500],
        })


_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(Record))


def record_from_json(line: str) -> Record:
    return Record.from_dict(json.loads(line))
