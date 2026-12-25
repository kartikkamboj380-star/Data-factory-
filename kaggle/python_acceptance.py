"""Kaggle acceptance runner for the Python beginner->advanced request.

PASTE INTO A KAGGLE NOTEBOOK with Internet ON.  Status of this script in the
authoring sandbox: **NOT RUN against a live collection** — that environment
could only reach github.com / api.github.com / pypi.org / registry.npmjs.org
(docs.python.org and kaggle.com had no route).  Nothing here reports a number
that was not actually measured during a run.

It writes, under /kaggle/working:
  nlu_plan.json           the parsed plan, BEFORE collection
  source_eligibility.json allowlist + license decisions
  preflight.json          real runtime limits (cgroup/affinity, RAM, disk, GPU)
  export/<dataset>/...    data-*.jsonl, source-*.jsonl, quarantine.jsonl,
                          manifest.json, splits.json, report.md plus the audit
                          artifacts (quality_metrics, curriculum_coverage,
                          provider_health, hardware_report, splits_audit)
  acceptance_summary.json everything reconciled, incl. split leakage status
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
CONFIG = Path(os.environ.get("DATAFACTORY_CONFIG",
                             "config/kaggle_python.yaml"))


def _read_proc_stat() -> tuple[float, float]:
    """(utime_s, stime_s) for this process from /proc — no extra deps."""
    try:
        with open("/proc/self/stat") as fh:
            parts = fh.read().rsplit(") ", 1)[1].split()
        ticks = float(os.sysconf("SC_CLK_TCK"))
        return (int(parts[11]) / ticks, int(parts[12]) / ticks)
    except (OSError, IndexError, ValueError):
        return 0.0, 0.0


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") \
                / 1024 ** 2
    except (OSError, IndexError, ValueError):
        return -1.0


def monitor(stop: list, samples: list, interval: float = 1.0) -> None:
    """Sample real RSS / CPU while the run is live. No synthetic load."""
    u0, s0 = _read_proc_stat()
    wall0 = time.time()
    peak = 0.0
    while not stop[0]:
        time.sleep(interval)
        rss = _rss_mb()
        peak = max(peak, rss)
        u, s = _read_proc_stat()
        wall = max(0.001, time.time() - wall0)
        cpu_s = (u - u0) + (s - s0)
        try:
            with open("/proc/loadavg") as fh:
                load1 = float(fh.read().split()[0])
        except (OSError, IndexError, ValueError):
            load1 = None
        samples.append({"t": round(wall, 1), "rss_mb": round(rss, 1),
                        "load1": load1,
                        "cores_busy_avg": round(cpu_s / wall, 3)})
    samples.append({"final": True, "peak_rss_mb": round(peak, 1)})


def preflight() -> dict:
    """Actual environment limits and reachability, measured now."""
    import platform
    from datafactory.hardware import HardwareProfile
    import datafactory
    prof = HardwareProfile.detect()
    out = {
        "python": platform.python_version(),
        "datafactory_version": datafactory.__version__,
        "hardware": prof.to_dict(),
        "internet": {}, "gpu": prof.to_dict().get("gpu"),
    }
    for host in ("docs.python.org", "pypi.org", "api.github.com",
                 "peps.python.org"):
        try:
            import httpx
            r = httpx.get(f"https://{host}/", timeout=8.0, follow_redirects=True)
            out["internet"][host] = r.status_code
        except Exception as exc:  # noqa: BLE001
            out["internet"][host] = f"unreachable: {type(exc).__name__}"
    return out


def main() -> int:
    sys.path.insert(0, os.environ.get("DATAFACTORY_SRC", "."))
    from datafactory.agent.orchestrator import Orchestrator
    from datafactory.config import load_config
    from datafactory.discovery.health import provider_health
    from datafactory.report.artifacts import release_gate, write_artifacts
    from datafactory.report.inspect import inspect_export
    from datafactory.report.splits_audit import splits_audit

    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(CONFIG) if CONFIG.is_file() else None,
                      {"workdir": str(WORK / "run")})
    # the YAML may name a scratch cache dir; keep the real config object as the
    # source of truth and only override what genuinely exists
    cache_dir = getattr(cfg, "cache_dir", None) or \
        str(getattr(getattr(cfg, "collect", None), "cache_dir", "") or "")
    if not cache_dir:
        cfg.collect.cache_dir = str(TMP / "cache")
    print("== effective configuration ==")
    print(json.dumps({k: v for k, v in sorted(vars(cfg).items())
                      if not k.startswith("_") and k != "crawl"},
                     indent=1, default=str)[:1800])
    print("config file loaded:", CONFIG.is_file(), CONFIG)
    print("quality_profile:", cfg.quality_profile,
          "| target_size:", cfg.target_size,
          "| planner_mode:", cfg.planner_mode,
          "| cache_dir:", cfg.collect.cache_dir)

    pf = preflight()
    (WORK / "preflight.json").write_text(json.dumps(pf, indent=1,
                                                    default=str))
    print("== preflight ==")
    print(json.dumps({k: pf[k] for k in ("python", "datafactory_version",
                                         "internet", "gpu")}, indent=1,
                     default=str))

    instruction = getattr(cfg, "instruction", "") \
        or "I want Python data beginner to advanced."
    from datafactory.agent.nlu.planner import build_plan_auto
    plan, outcome = asyncio.run(build_plan_auto(instruction, cfg))
    print("== parsed NLU plan (before collection) ==")
    print(json.dumps({
        "mode": outcome.mode, "llm_used": plan.planner_meta.get("llm_used"),
        "layers": plan.planner_meta.get("layers_used"),
        "models": plan.planner_meta.get("models_used"),
        "topic": plan.topic, "language": plan.language,
        "difficulty": plan.difficulty_levels,
        "subtopics": plan.subtopics[:14],
        "assumptions": plan.planner_meta.get("assumptions"),
        "ambiguities": plan.planner_meta.get("ambiguities")}, indent=1))
    (WORK / "nlu_plan.json").write_text(json.dumps(plan.to_dict(), indent=1,
                                                   default=str))

    from datafactory.discovery.source_registry import (license_eligibility,
                                                      sources_for)
    elig = [license_eligibility(s) for s in
            sources_for(scopes=["python_language", "python_stdlib"],
                        language="python")]
    (WORK / "source_eligibility.json").write_text(json.dumps(elig, indent=1))
    print("== sources + license eligibility ==")
    for row in elig:
        print(f"  {row['source_id']:32s} eligible={row['eligible']} "
              f"{row.get('license', '')}")

    stop, samples = [False], []
    import threading
    th = threading.Thread(target=monitor, args=(stop, samples), daemon=True)
    th.start()
    started = time.time()
    orch = Orchestrator(cfg, instruction)
    try:
        result = asyncio.run(orch.run())
    finally:
        asyncio.run(orch.close())
        stop[0] = True
        th.join(timeout=3)
    wall = time.time() - started

    export_dir = Path(result.get("export_dir") or (cfg.workdir + "/export"))
    dirs = sorted(p for p in export_dir.iterdir()
                  if p.is_dir() and (p / "manifest.json").is_file()) \
        if export_dir.is_dir() else []
    target = dirs[-1] if dirs else export_dir

    health = provider_health(plan.providers,
                             getattr(orch, "_provider_results", {}),
                             enabled_providers=[p.name for p in plan.providers])
    written = write_artifacts(target, provider_health=health, plan=plan)
    hw = json.loads((target / "hardware_report.json")
                    .read_text(encoding="utf-8")) \
        if (target / "hardware_report.json").is_file() else {}
    hw.update({"wall_seconds": round(wall, 2),
               "records_exported": result.get("records_exported", 0),
               "records_per_second": round(result.get("records_exported", 0)
                                           / max(0.001, wall), 3),
               "samples": samples[-300:],
               "denominator": "cores_busy_avg is CPU-seconds / wall-seconds; "
                              "the core denominator is the detected quota"})
    (target / "hardware_report.json").write_text(json.dumps(hw, indent=1,
                                                            default=str))

    insp = inspect_export(target)
    (target / "inspect.json").write_text(json.dumps(insp, indent=1,
                                                    default=str))
    audit = splits_audit(target) or {}
    gate = release_gate(target)
    summary = {
        "instruction": instruction, "planner_mode": outcome.mode,
        "llm_used": plan.planner_meta.get("llm_used"),
        "records_exported": result.get("records_exported"),
        "export_dir": str(target), "artifacts": written,
        "target_size": cfg.target_size,
        "export_bytes": insp.get("export_bytes"),
        "inspect_verdicts": insp.get("verdicts"),
        "inspect_providers": insp.get("providers"),
        "inspect_licenses": insp.get("licenses"),
        "ledger_ok": insp.get("ledger_ok"),
        "provenance_ok": insp.get("provenance_ok"),
        "split_leakage": {k: audit.get(k) for k in
                          ("leak_free", "groups", "leaked_group_count")},
        "release_gate": gate,
        "wall_seconds": round(wall, 2),
        "peak_rss_mb": hw.get("peak_rss_mb"),
        "provider_status": health["by_status"],
        "non_contributing": health["non_contributing"],
        "kaggle_live_run": "this run",
    }
    (WORK / "acceptance_summary.json").write_text(json.dumps(summary, indent=1,
                                                             default=str))
    print("== acceptance summary ==")
    print(json.dumps(summary, indent=1, default=str))
    return 0 if all(gate.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
