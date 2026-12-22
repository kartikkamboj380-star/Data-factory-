"""Quality profiles and the final export acceptance gate.

Profiles define which quality states may enter the final export:

* ``strict``   — VERIFIED only.  Records that failed validation, carry an
  unknown license (when the license policy requires one) or whose mandatory
  validator could not run are quarantined instead.
* ``balanced`` — VERIFIED + LIKELY (strong but incomplete evidence).
* ``fast``     — same final acceptance gate as balanced.  Fast only makes the
  *early* filters cheaper (cheaper contradiction scans, less aggressive
  relevance checks); it NEVER silently weakens final acceptance.

The gate is the single place that decides export admission; the orchestrator
counts every exclusion as ``quarantined`` with reason codes so totals always
reconcile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..licensing import allows_derivatives
from ..records import Record
from ..schemas import validate_record

PROFILES = ("strict", "balanced", "fast")

_VERDICTS_STRICT = {"VERIFIED"}
_VERDICTS_OPEN = {"VERIFIED", "LIKELY"}


@dataclass
class QualityPolicy:
    """Concrete export acceptance policy (derived from a profile name)."""

    name: str = "balanced"
    allowed_verdicts: set[str] = field(default_factory=lambda: set(_VERDICTS_OPEN))
    require_schema_valid: bool = True
    require_known_license: bool = False     # strict default: True
    run_code_verification: bool = True      # fast: static checks only
    # When True, stale Python-2-only content is excluded from current-Python
    # training exports in ALL profiles (balanced included), unless the record
    # is explicitly part of a legacy-data stream.
    exclude_stale_content: bool = False
    # Opt-in: allow stale Python-2 records into the current-Python export
    # as a separate legacy-data stream.  Only meaningful when
    # exclude_stale_content is True.
    include_legacy_python2: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allowed_verdicts": sorted(self.allowed_verdicts),
            "require_schema_valid": self.require_schema_valid,
            "require_known_license": self.require_known_license,
            "run_code_verification": self.run_code_verification,
            "exclude_stale_content": self.exclude_stale_content,
            "include_legacy_python2": self.include_legacy_python2,
        }


def policy_from_config(name: str, require_known_license: bool | None = None,
                       run_code_verification: bool | None = None,
                       exclude_stale_content: bool | None = None,
                       include_legacy_python2: bool | None = None
                       ) -> QualityPolicy:
    """Build a policy from a profile name + explicit overrides."""
    name = (name or "balanced").lower()
    if name not in PROFILES:
        raise ValueError(
            f"unknown quality profile {name!r}; choose from {list(PROFILES)}")
    lic = (name == "strict") if require_known_license is None else require_known_license
    code = (name != "fast") if run_code_verification is None else run_code_verification
    stale = (exclude_stale_content if exclude_stale_content is not None
             else True)  # default: exclude stale content
    legacy = (include_legacy_python2 if include_legacy_python2 is not None
              else False)
    return QualityPolicy(
        name=name,
        allowed_verdicts=set(_VERDICTS_STRICT if name == "strict"
                             else _VERDICTS_OPEN),
        require_schema_valid=True,
        require_known_license=lic,
        run_code_verification=code,
        exclude_stale_content=stale,
        include_legacy_python2=legacy,
    )


def admission_check(rec: Record, policy: QualityPolicy) -> tuple[bool, list[str]]:
    """Decide whether one record may enter the final export.

    Returns ``(admitted, quarantine_reasons)``.  Pure function.
    """
    reasons: list[str] = []
    if rec.verdict not in policy.allowed_verdicts:
        reasons.append(f"verdict_not_allowed:{rec.verdict}")
        # NOT_RUN needs a clearer reason code
        if rec.verdict == "NOT_RUN":
            reasons.append("validator_not_run")
    if policy.require_schema_valid:
        issues = validate_record(rec)
        bad = [i for i in issues if not i.startswith("schema:bad_verdict")]
        if bad:
            reasons.extend(bad)
    if policy.require_known_license:
        if not (rec.license or "").strip():
            reasons.append("license_unknown")
        elif not allows_derivatives(rec.license):
            reasons.append("license_no_derivatives")
    # Stale Python-2-only content is excluded from current-Python training
    # exports unless the operator opted into a legacy-data stream.
    if (policy.exclude_stale_content and not policy.include_legacy_python2
            and rec.checks.get("stale_python2")):
        reasons.append("stale_python2_excluded")
    return (not reasons, reasons)
