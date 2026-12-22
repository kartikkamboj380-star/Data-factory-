"""Reported counts must match what happened, not just the unflushed tail."""

from __future__ import annotations

from datafactory import cli
from datafactory.agent.orchestrator import Orchestrator
from datafactory.config import Config


def test_counters_add_persisted_totals_and_unflushed_increments(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path / "w")
    orch = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        orch.state.add_counters({"clean_rejected": 100, "cleaned_records": 5})
        orch.counters_local.update({"clean_rejected": 3, "discovered": 2})
        # v0.4.0 reported 3 here: the in-memory delta replaced the total
        assert orch._counters() == {"clean_rejected": 103,
                                    "cleaned_records": 5, "discovered": 2}
    finally:
        orch.state.close()


def test_stage_notes_are_recorded_once(tmp_path):
    cfg = Config()
    cfg.workdir = str(tmp_path / "w")
    orch = Orchestrator(cfg, "Create a Python programming dataset")
    try:
        for _ in range(3):
            orch.metrics.note_once("clean", "children_expansion: 1 -> N")
        assert orch.metrics.stage("clean").notes == [
            "children_expansion: 1 -> N"]
    finally:
        orch.state.close()


def test_run_header_shows_the_size_from_the_instruction(
        tmp_path, monkeypatch, capsys):
    async def job(cfg, instruction, resume):
        return 0

    monkeypatch.setattr(cli, "_run_job", job)
    assert cli.main(["run", "Create a 10 MB Python dataset",
                     "--workdir", str(tmp_path)]) == 0
    assert "target size : 10 MB" in capsys.readouterr().out
