"""Kaggle acceptance run for the Python beginner-to-advanced request.

Ready to paste into a Kaggle Notebook with **Internet ON**.  This script is not
run in the coding sandbox used to write it: that environment could only reach
github.com / api.github.com / pypi.org / registry.npmjs.org (docs.python.org and
kaggle.com returned no route), so no collection or throughput number here is
claimed as measured until this notebook actually runs.

It records everything the mission asks for, in order:
  1. the parsed NLU plan before collection
  2. sources + license eligibility
  3. coverage after the run
  4. provider health incl. zero-result causes
  5. stage throughput + real CPU/RAM
  6. quality distribution + quarantine reasons
  7. exact record counts and byte sizes with checksums
  8. report/inspect/manifest/provenance reconciliation
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
TMP = Path(os.environ.get("DATAFACTORY_TMP", "/tmp/datafactory"))
INSTRUCTION = "I want Python data beginner to advanced."


def _capture_hardware() -> dict:
    """Actual runtime limits, read live (never os.cpu_count() alone)."""
    from datafactory.hardware import HardwareProfile
    profile = HardwareProfile.detect()
    data = profile.to_dict()
    try:
        import resource
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        data["peak_rss_mb_self"] = round(peak_kb / 1024, 1)
    except Exception:  # noqa: BLE001
        data["peak_rss_mb_self"] = None
    return data


def _sample_usage(stop: list, out: list, interval: float = 1.0) -> None:
    """Poll RSS + aggregate CPU while the run is live (no synthetic load)."""
    import resource
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.process_time()
    wall0 = time.time()
    peak = 0
    while not stop[0]:
        r = resource.getrusage(resource.RUSAGE_SELF)
        rss = r.ru_maxrss / 1024.0
        peak = max(peak, rss)
        try:
            with open("/proc/loadavg") as fh:
                load1 = float(fh.read().split()[0])
        except OSError:
            load1 = None
        out.append({"t": round(time.time() - wall0, 1),
                    "rss_mb": round(rss, 1), "load1": load1})
        time.sleep(interval)
    cpu_s = (r0.ru_utime + r0.ru_stime,
             *[(x - y) for x, y in zip(
                 (lambda r: (r.ru_utime + r.ru_stime))(
                     resource.getrusage(resource.RUSAGE_SELF)),
                 (r0.ru_utime + r0.ru_stime,))][:1])
    wall = time.time() - wall0
    out.append({"peak_rss_mb": round(peak, 1),
                "cpu_seconds": round(cpu_s[0], 2),
                "wall_seconds": round(wall, 1),
                "cpu_note": "cpu_seconds/wall = mean cores busy; "
                            "denominator is detected quota cores"})


def main() -> int:
    sys.path.insert(0, os.environ.get("DATAFACTORY_SRC", "."))
    from datafactory.agent.orchestrator import Orchestrator
    from datafactory.config import Config, parse_size
    from datafactory.discovery.health import provider_health
    from datafactory.report.artifacts import write_artifacts
    from datafactory.report.inspect import inspect_export

    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.workdir = str(WORK / "run")
    cfg.cache_dir = str(TMP / "cache")
    cfg.target_size = "20 MB"
    cfg.quality_profile = "strict"
    cfg.planner_mode = "auto"          # local NLU unless ai.enabled is set
    cfg.export.formats = ["jsonl"]

    # ---- 1. the parsed plan, BEFORE any collection -------------------------
    from datafactory.agent.nlu.planner import build_plan_auto
    plan, outcome = asyncio.run(build_plan_auto(INSTRUCTION, cfg))
    print("== 1. parsed NLU plan ==")
    print(json.dumps({"mode": outcome.mode, "provider": outcome.provider,
                      "topic": plan.topic, "language": plan.language,
                      "difficulty": plan.difficulty_levels,
                      "subtopics": plan.subtopics[:14],
                      "llm_used": plan.planner_meta.get("llm_used"),
                      "layers": plan.planner_meta.get("layers_used"),
                      "models": plan.planner_meta.get("models_used"),
                      "assumptions": plan.planner_meta.get("assumptions"),
                      "ambiguities": plan.planner_meta.get("ambiguities")},
                     indent=1))
    (WORK / "nlu_plan.json").write_text(
        json.dumps(plan.to_dict(), indent=1, default=str), encoding="utf-8")

    # ---- 2. sources + license eligibility ---------------------------------
    from datafactory.discovery.source_registry import (license_eligibility,
                                                      sources_for)
    print("== 2. allowlisted sources ==")
    elig = [license_eligibility(s) for s in sources_for(
        scopes=["python_language", "python_stdlib"], language="python",
        explicit_projects=[])]
    print(json.dumps(elig, indent=1))
    (WORK / "source_eligibility.json").write_text(
        json.dumps(elig, indent=1), encoding="utf-8")

    # ---- run, while sampling real usage ----------------------------------
    print("== 3-7. collecting ==")
    stop, samples = [False], []
    import threading
    sampler = threading.Thread(target=_sample_usage, args=(stop, samples),
                               daemon=True)
    sampler.start()
    started = time.time()
    orch = Orchestrator(cfg, INSTRUCTION)
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())
        stop[0] = True
        sampler.join(timeout=3)
    wall = time.time() - started

    export_dir = Path(result.get("export_dir") or (cfg.workdir + "/export"))
    dataset_dirs = sorted(p for p in export_dir.iterdir()
                          if p.is_dir() and (p / "manifest.json").is_file()) \
        if export_dir.is_dir() else []
    target = dataset_dirs[-1] if dataset_dirs else export_dir

    # ---- 4. provider health, incl. why anything returned zero -------------
    health = provider_health(plan.providers,
                             getattr(orch, "_provider_results", {}),
                             enabled_providers=[p.name for p in plan.providers])
    (target / "provider_health.json").write_text(
        json.dumps(health, indent=1), encoding="utf-8")

    # ---- hardware + throughput + audit artifacts --------------------------
    hw = _capture_hardware()
    hw["wall_seconds"] = round(wall, 2)
    hw["samples"] = samples[-200:]
    counts = result.get("counters") or {}
    hw["throughput"] = {
        "records_exported": result.get("records_exported", 0),
        "records_per_second": round(result.get("records_exported", 0)
                                    / max(0.001, wall), 3),
        "discovered": counts.get("discovered"),
        "denominator_note": "per-core CPU is reported against detected quota "
                            "cores; RAM is a limit, not a target",
    }
    written = write_artifacts(target, provider_health=health, plan=plan)
    (target / "hardware_report.json").write_text(
        json.dumps(hw, indent=1, default=str), encoding="utf-8")
    written["hardware_report.json"] = str(target / "hardware_report.json")

    # ---- 8. reconciliation ------------------------------------------------
    insp = inspect_export(target)
    (target / "inspect.json").write_text(json.dumps(insp, indent=1,
                                                   default=str),
                                        encoding="utf-8")
    summary = {
        "instruction": INSTRUCTION,
        "planner_mode": outcome.mode,
        "llm_used": plan.planner_meta.get("llm_used"),
        "records_exported": result.get("records_exported"),
        "export_dir": str(target),
        "artifacts": written,
        "inspect_verdicts": insp.get("verdicts"),
        "inspect_providers": insp.get("providers"),
        "inspect_licenses": insp.get("licenses"),
        "ledger_ok": insp.get("ledger_ok"),
        "provenance_ok": insp.get("provenance_ok"),
        "export_bytes": insp.get("export_bytes"),
        "wall_seconds": round(wall, 2),
        "provider_status": health["by_status"],
        "hardware": {k: hw.get(k) for k in ("cpu_quota_cores", "affinity_cores",
                                           "ram_limit_mb", "ram_budget_mb",
                                           "peak_rss_mb_self", "gpu")},
    }
    (WORK / "acceptance_summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("== 8. summary ==")
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
