"""Gold evaluation set: calibration gates for the evaluation stage.

The gold set (``datafactory.quality.golden``) is the versioned, hand-labelled
measurement of the accept/reject decisions.  These tests assert minimum
calibration so an evaluation regression cannot merge silently:

* no false accepts on any gate (a bad record judged good is the dangerous
  error -- it would ship wrong training data);
* per-gate precision and recall floors;
* the verdict gate never returns VERIFIED without corroboration or executed
  evidence, and flags the planted contradiction.
"""

from __future__ import annotations

import pytest

from datafactory.quality.golden import GOLD_CASES, GOLD_VERSION, run_gold_report


@pytest.fixture(scope="module")
def report() -> dict:
    return run_gold_report()


def test_gold_set_is_versioned_and_diverse(report):
    assert report["gold_version"] == GOLD_VERSION
    assert report["total_cases"] == len(GOLD_CASES) >= 30
    gates = {c.gate for c in GOLD_CASES}
    # the gates a dataset export actually depends on
    assert {"structure", "language", "contamination", "prompt_injection",
            "dedup_exact", "dedup_near", "verdict", "policy"} <= gates


def test_no_false_accepts_anywhere(report):
    """A bad record judged good is the one error that ships wrong data."""
    assert report["false_accepts"] == 0, report["gates"]


def test_no_false_rejects_on_dedup_and_safety_gates(report):
    """These gates must not destroy valid unique content."""
    for gate in ("dedup_exact", "dedup_near", "safety", "stale",
                 "prompt_injection", "contamination"):
        assert report["gates"][gate]["false_rejects"] == 0, gate


def test_per_gate_calibration_floors(report):
    for name, g in report["gates"].items():
        assert g["precision"] >= 0.9, (name, g)
        assert g["recall"] >= 0.9, (name, g)


def test_overall_accuracy_floor(report):
    assert report["accuracy"] >= 0.95, report["accuracy"]


def test_verdict_gate_honesty(report):
    """VERIFIED only with evidence; contradiction must be UNCERTAIN."""
    verdicts = {c["id"]: c for c in report["cases"] if c["gate"] == "verdict"}
    assert verdicts["code_syntax_error"]["reasons"] == ["INVALID"]
    assert verdicts["contradiction"]["reasons"] == ["UNCERTAIN"]
    assert verdicts["corroborated_fact"]["reasons"] == ["VERIFIED"]
    # a plain web record without corroboration is never VERIFIED
    assert verdicts["code_valid"]["reasons"] == ["LIKELY"]


def test_report_is_repeatable():
    """Same input, same report: evaluation decisions are deterministic."""
    assert run_gold_report() == run_gold_report()
