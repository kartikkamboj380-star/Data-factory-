"""Export acceptance policy (spec §5).

Every exported record must pass the configured acceptance policy:

* ``PENDING`` records are **never** silently accepted — with a verifier
  attached they get a real verdict on the fly; without one they are
  skipped and counted.
* Accepted labels come from ``quality.accepted_labels`` when set,
  otherwise from the legacy ``export.include_unverified`` /
  ``export.include_uncertain`` flags (compatibility with old configs).
* ``quality.min_quality_score`` floors the composite ``overall`` score.

The policy only *classifies*; it never edits record text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

REJECTED_CLASS = {"REJECTED", "INVALID"}     # INVALID = legacy spelling
UNCERTAIN_CLASS = {"UNCERTAIN", "LIKELY"}    # both follow include_uncertain


@dataclass
class PolicyStats:
    accepted: int = 0
    skipped_label: int = 0
    skipped_pending: int = 0
    skipped_low_quality: int = 0
    by_label: dict[str, int] = field(default_factory=dict)

    def note_skip(self, reason: str) -> None:
        if reason == "pending_never_exported":
            self.skipped_pending += 1
        elif reason == "low_quality":
            self.skipped_low_quality += 1
        else:
            self.skipped_label += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "skipped_label": self.skipped_label,
            "skipped_pending": self.skipped_pending,
            "skipped_low_quality": self.skipped_low_quality,
            "by_label": dict(self.by_label),
        }


class AcceptancePolicy:
    """Decide whether a record may enter the training export."""

    def __init__(self, accepted_labels: list[str] | None = None,
                 min_quality_score: float = 0.0,
                 include_unverified: bool = False,
                 include_uncertain: bool = True,
                 verifier: Any = None):
        explicit = {str(l).upper() for l in (accepted_labels or []) if l}
        explicit.discard("PENDING")          # hard rule (spec §5)
        self.explicit = explicit
        self.min_quality_score = float(min_quality_score or 0.0)
        self.include_unverified = bool(include_unverified)
        self.include_uncertain = bool(include_uncertain)
        self.verifier = verifier
        self.stats = PolicyStats()

    # ------------------------------------------------------------------
    def _label_ok(self, label: str) -> bool:
        if self.explicit:
            if label in self.explicit:
                return True
            # accepting REJECTED also covers the legacy INVALID spelling
            if label in REJECTED_CLASS and "REJECTED" in self.explicit:
                return True
            return False
        # legacy policy derived from export.include_* flags
        if label in REJECTED_CLASS:
            return self.include_unverified
        if label in UNCERTAIN_CLASS:
            return self.include_uncertain
        if label == "VERIFIED":
            return True
        return False                              # unknown label: fail closed

    def check(self, rec: Any) -> tuple[bool, str]:
        """Return (accepted, reason). May attach a real verdict to PENDING."""
        label = str(rec.verdict or "PENDING")
        if label == "PENDING":
            if self.verifier is not None:
                rec = self.verifier.verify_one(rec)
                label = str(rec.verdict)
            if label == "PENDING":
                self.stats.note_skip("pending_never_exported")
                return False, "pending_never_exported"
        if not self._label_ok(label):
            self.stats.note_skip(f"label_{label}")
            return False, f"label_{label}"
        if self.min_quality_score > 0:
            q = float(rec.quality_scores.get("overall") or 0.0)
            if q < self.min_quality_score:
                self.stats.note_skip("low_quality")
                return False, "low_quality"
        self.stats.accepted += 1
        self.stats.by_label[label] = self.stats.by_label.get(label, 0) + 1
        return True, "accepted"
