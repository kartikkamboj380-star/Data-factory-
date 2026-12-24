"""DATA FACTORY command line interface.

Examples
--------
    datafactory init
    datafactory run "Create a 500 MB Python programming dataset"
    datafactory resume --workdir workdir
    datafactory status --workdir workdir
    datafactory report --workdir workdir
    datafactory providers
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import Config, load_config, save_config
from .util import human_size


def _add_planner_arg(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--planner", default=None,
                    choices=["auto", "ai", "deterministic"],
                    help="understanding backend: 'ai' = AI NLU primary "
                         "(deterministic fallback recorded), 'deterministic' "
                         "= rules only, 'auto' = AI when ai.enabled in "
                         "config (default)")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _build_config(args: argparse.Namespace) -> Config:
    overrides: dict = {}
    if getattr(args, "workdir", None):
        overrides["workdir"] = args.workdir
    if getattr(args, "target_size", None):
        overrides["target_size"] = args.target_size
        overrides["target_size_explicit"] = True
    if getattr(args, "dataset_name", None):
        overrides["dataset_name"] = args.dataset_name
    if getattr(args, "provider", None):
        overrides["providers"] = list(args.provider)
    if getattr(args, "format", None):
        overrides.setdefault("export", {})
        overrides["export"]["formats"] = list(args.format)
    if getattr(args, "concurrency", None):
        overrides.setdefault("crawl", {})
        overrides["crawl"]["concurrency"] = args.concurrency
    if getattr(args, "no_robots", False):
        overrides.setdefault("network", {})
        overrides["network"]["respect_robots"] = False
    if getattr(args, "quality", None):
        overrides["quality_profile"] = args.quality
    if getattr(args, "language", None):
        overrides["languages"] = args.language
    if getattr(args, "region", None):
        overrides["region"] = args.region
    if getattr(args, "keep_raw", False):
        overrides.setdefault("retention", {})
        overrides["retention"]["keep_raw"] = True
    if getattr(args, "keep_intermediate", False):
        overrides.setdefault("retention", {})
        overrides["retention"]["keep_intermediate"] = True
    if getattr(args, "cache_dir", None):
        overrides.setdefault("collect", {})
        overrides["collect"]["cache_dir"] = args.cache_dir
    if getattr(args, "max_cache_size", None):
        overrides.setdefault("collect", {})
        overrides["collect"]["max_cache_bytes"] = args.max_cache_size
    if getattr(args, "adapter", None):
        overrides.setdefault("export", {})
        overrides["export"]["adapter_format"] = args.adapter
    if getattr(args, "include_unknown_license", False):
        overrides.setdefault("export", {})
        overrides["export"]["include_unknown_license"] = True
    if getattr(args, "record_types", None):
        overrides["record_types"] = [t.strip() for t in
                                     args.record_types.split(",") if t.strip()]
    if getattr(args, "difficulty", None):
        overrides["difficulty"] = args.difficulty
    if getattr(args, "language", None) and not overrides.get("languages"):
        overrides["languages"] = args.language
    if getattr(args, "planner", None):
        overrides["planner_mode"] = args.planner
    if getattr(args, "log_level", None):
        overrides["log_level"] = args.log_level
    cfg = load_config(getattr(args, "config", None), overrides)
    cfg.hardware_mode = getattr(args, "hardware", None) or "auto"
    cfg.max_ram_mb = _parse_ram_budget(getattr(args, "max_ram_mb", None))
    workers = getattr(args, "workers", None)
    if workers and str(workers).lower() != "auto":
        try:
            cfg.workers = max(1, int(workers))
        except ValueError as exc:
            raise SystemExit(f"error: --workers expects auto|N: {exc}") from exc
    batch = getattr(args, "batch_size", None)
    if batch and str(batch).lower() != "auto":
        try:
            overrides.setdefault("collect", {})
            cfg.collect.batch_size = max(1, int(batch))
        except ValueError as exc:
            raise SystemExit(f"error: --batch-size expects auto|N: {exc}") \
                from exc
    if getattr(args, "device", None):
        cfg.device = args.device
    return cfg



def _add_hardware_args(sp: argparse.ArgumentParser) -> None:
    """Hardware/resource flags shared by create / plan / run (mission §5).

    ``--hardware`` is the mode flag (auto|cpu|gpu|hybrid); ``--workers``,
    ``--batch-size``, ``--memory-budget`` and ``--device`` are overrides.
    The older ``--max-ram-mb`` spelling keeps working.
    """
    sp.add_argument("--hardware", "--mode", dest="hardware", default=None,
                    choices=["auto", "cpu", "gpu", "hybrid"],
                    help="hardware mode: auto (default) | cpu | gpu | "
                         "hybrid (auto falls back to CPU honestly)")
    sp.add_argument("--workers", default=None,
                    help="'auto' or N: worker override (default: auto per "
                         "stage from the hardware profile)")
    sp.add_argument("--batch-size", default=None, dest="batch_size",
                    help="'auto' or N: records per processing batch")
    sp.add_argument("--memory-budget", "--max-ram-mb", dest="max_ram_mb",
                    default=None,
                    help="RAM working budget, e.g. '15GB' or MB number; "
                         "default: 15 GiB target scaled to the machine")
    sp.add_argument("--device", default=None,
                    choices=["auto", "cpu", "cuda"],
                    help="compute device for optional GPU stages")

# ---------------------------------------------------------------- commands
def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        print(f"{path} already exists (use --force to overwrite)")
        return 1
    save_config(Config(), path)
    print(f"wrote default configuration to {path}")
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    from .discovery import available_providers, load_all_providers
    load_all_providers()
    print(f"{'PROVIDER':<16} {'TAGS':<28} DESCRIPTION")
    for p in available_providers():
        print(f"{p['name']:<16} {p['tags']:<28} {p['description']}")
    return 0


async def _run_job(cfg: Config, instruction: str, resume: bool) -> int:
    from .agent.nlu.planner import PlanningClarificationNeeded
    from .agent.orchestrator import Orchestrator
    from .report.progress import ProgressReporter

    orch = Orchestrator(cfg, instruction)
    reporter = ProgressReporter(orch)
    reporter.start()
    try:
        result = await orch.run()
    except PlanningClarificationNeeded as exc:
        await reporter.stop()
        await orch.close()
        print("\nclarification needed before planning can proceed:")
        print(f"  {exc.question}")
        print("re-run with a more explicit instruction that names the "
              "subject (the system does not guess it).")
        return 2
    finally:
        await reporter.stop()
        await orch.close()

    print()
    print(json.dumps({k: v for k, v in result.items()},
                     indent=2, ensure_ascii=False, default=str))
    if result.get("status") == "paused":
        print(f"\nJob paused. Resume with:\n  datafactory resume "
              f"--workdir {cfg.workdir}")
        return 0
    # write markdown report
    from .report import build_report_markdown
    md = build_report_markdown(cfg.workdir_path)
    report_path = cfg.workdir_path / "report.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"\nReport: {report_path}")
    if result.get("export_dir"):
        print(f"Dataset: {result['export_dir']}")
        print(f"Records: {result.get('records_exported', 0)}  "
              f"Size: {result.get('exported_human', '?')} "
              f"(target {result.get('target_size', '?')}, "
              f"reached: {result.get('target_reached', False)})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    _setup_logging(args.log_level or cfg.log_level)
    instruction = " ".join(args.instruction).strip()
    if not instruction:
        print("error: empty instruction", file=sys.stderr)
        return 2
    from .agent.planner import build_plan
    from .agent.nlu.planner import planner_mode_description
    print(f"DATA FACTORY v{__version__}")
    print(f"  instruction : {instruction}")
    print(f"  workdir     : {cfg.workdir}")
    print(f"  planner     : {planner_mode_description(cfg)}")
    print(f"  target size : {build_plan(instruction, cfg).target_size}")
    try:
        return asyncio.run(_run_job(cfg, instruction, resume=False))
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130


def cmd_resume(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    _setup_logging(args.log_level or cfg.log_level)
    if not (cfg.workdir_path / "job.sqlite").exists():
        print(f"error: no job found in {cfg.workdir}", file=sys.stderr)
        return 2
    from .storage import JobState
    state = JobState(cfg.workdir_path / "job.sqlite")
    job = state.get_job() or {}
    instruction = job.get("instruction", "")
    state.close()
    print(f"DATA FACTORY v{__version__} - resuming")
    print(f"  instruction : {instruction}")
    print(f"  workdir     : {cfg.workdir}")
    try:
        return asyncio.run(_run_job(cfg, instruction, resume=True))
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    workdir = cfg.workdir_path
    db = workdir / "job.sqlite"
    if not db.exists():
        print(f"no job in {workdir}")
        return 1
    from .storage import JobState, stage_stats
    state = JobState(db)
    job = state.get_job() or {}
    print(f"phase          : {job.get('phase')}")
    print(f"instruction    : {job.get('instruction')}")
    print(f"created        : {job.get('created_at')}")
    print(f"updated        : {job.get('updated_at')}")
    if job.get("error"):
        print(f"error          : {job['error']}")
    print("counters       :")
    for k, v in sorted(state.counters().items()):
        print(f"  {k:<32} {v}")
    print("frontier       :", state.frontier_counts())
    print("stage sizes    :")
    stats = stage_stats(workdir)
    for name, s in stats.items():
        print(f"  {name:<10} {s['bytes']:>12} B ({human_size(s['bytes'])}) "
              f"records={s.get('records', 0)}")
    print("recent events  :")
    for ts, lvl, msg in state.recent_events(10):
        print(f"  {ts} {lvl:<5} {msg}")
    state.close()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    from .report import build_report_markdown
    md = build_report_markdown(cfg.workdir_path)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    """Create a dataset for a topic: the primary automated entry point."""
    cfg = _build_config(args)
    _setup_logging(args.log_level or cfg.log_level)
    topic = args.topic.strip()
    if not topic:
        print("error: empty --topic", file=sys.stderr)
        return 2
    # Compose the same natural-language instruction the planner consumes.
    parts = [f"Create a {topic} dataset"]
    if args.record_types and "mixed" not in args.record_types:
        parts.append(f"as {' and '.join(args.record_types.split(','))} records")
    instruction = " ".join(parts)
    return asyncio.run(_run_job(cfg, instruction, resume=False))


def cmd_plan(args: argparse.Namespace) -> int:
    """Dry-run: show the collection plan + resource estimate, collect nothing."""
    cfg = _build_config(args)
    instruction = " ".join(args.instruction).strip() or cfg.topic or "general"
    if args.topic:
        instruction = f"Create a {args.topic.strip()} dataset"
    from .agent.planner import build_plan
    from .hardware import HardwareProfile
    from .util import human_size
    outcome_dict = None
    plan = None
    use_ai = cfg.planner_mode != "deterministic" and (
        cfg.ai.enabled or cfg.planner_mode == "ai")
    if use_ai:
        from .agent.nlu.planner import build_plan_auto
        plan, outcome = asyncio.run(build_plan_auto(instruction, cfg))
        outcome_dict = outcome.to_dict()
        if plan is None:
            if getattr(args, "json", False):
                print(json.dumps({"needs_clarification": True,
                                  "clarification_question":
                                      outcome.clarification_question,
                                  "nlu": outcome_dict},
                                 indent=2, ensure_ascii=False))
            else:
                print("clarification needed before planning can proceed:")
                print(f"  {outcome.clarification_question}")
            return 3
    else:
        plan = build_plan(instruction, cfg)
    prof = HardwareProfile.detect(mode=cfg.hardware_mode,
                                  max_ram_mb=cfg.max_ram_mb)
    budget = prof.collection_budget(plan.target_bytes, cfg.workdir)
    if getattr(args, "json", False):
        structured = plan.structured()
        if outcome_dict:
            structured["nlu"] = outcome_dict
        if not getattr(args, "show_queries", False):
            for s in structured["subtopics"]:
                s["queries"] = [f"<{len(s['queries'])} queries>"]
        print(json.dumps(structured, indent=2, ensure_ascii=False,
                         default=str))
        return 0
    print(json.dumps({
        "instruction": instruction,
        "planner": outcome_dict or {"mode": "deterministic"},
        "dataset_name": plan.dataset_name,
        "topic_label": plan.topic_label,
        "dataset_type": plan.dataset_type,
        "language": plan.language,
        "languages_scope": plan.languages,
        "region": plan.region,
        "target_size": plan.target_size,
        "target_bytes": plan.target_bytes,
        "quality_profile": plan.quality_profile,
        "record_types": plan.record_types or ["mixed (planner default)"],
        "difficulty": plan.difficulty or "mixed (unfiltered)",
        "subtopic_plan": [
            {"subtopic": s, "budget_bytes": plan.subtopic_budgets.get(s, 0)}
            for s in plan.subtopics],
        "providers": [{"name": p.name, "rationale": p.rationale}
                      for p in plan.providers],
        "export_formats": plan.export_formats,
        "notes": plan.notes,
        "resource_estimate": {
            "mode": prof.effective_mode,
            "recommended_workers": budget["workers"],
            "batch_size": budget["batch_size"],
            "disk_budget": human_size(budget["max_disk_bytes"]),
            "disk_free": human_size(budget["disk_free_bytes"]),
            "ram_budget_mb": budget["ram_budget_mb"],
            "workdir": cfg.workdir,
        },
        "note": "dry-run only: no collection performed; time estimates "
                "depend on network conditions and are not promised",
    }, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Print the hardware/resource report (CPU, RAM, disk, GPU, tuning)."""
    from .accel import describe_for_report
    from .hardware import HardwareProfile, format_hardware_report
    prof = HardwareProfile.detect(mode=getattr(args, "hardware", None)
                                  or getattr(args, "mode", None) or "auto",
                                  max_ram_mb=_parse_ram_budget(
                                      getattr(args, "max_ram_mb", None)))
    print(format_hardware_report(prof))
    print("  gpu accel        : "
          f"{describe_for_report()['gpu_acceleration']}")
    if args.json:
        print(json.dumps({**prof.to_dict(),
                          "gpu_acceleration": describe_for_report()},
                         indent=2, ensure_ascii=False))
    return 0


def _parse_ram_budget(value: object) -> int:
    """MB int from '--memory-budget 15GB' / '--max-ram-mb 4096'."""
    if value in (None, "", 0, "0"):
        return 0
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    try:
        from .util import parse_size
        return int(parse_size(text) / 1_000_000)  # bytes -> MB
    except ValueError as exc:
        raise SystemExit(f"error: cannot parse --memory-budget {text!r}: "
                         f"{exc}") from exc


def cmd_inspect(args: argparse.Namespace) -> int:
    """Summarize an export directory: counts, verdicts, types, licenses."""
    from .report.inspect import inspect_export
    cfg = _build_config(args)
    path = Path(args.input) if args.input else cfg.workdir_path / "export"
    summary = inspect_export(path)
    if summary.get("error"):
        print(summary["error"])
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = Path(args.out) if args.out else None
    if out:
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\nwrote {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a JSONL file against the v0.6 contracts (independent).

    Detects the file kind from its rows: clean dataset rows (schema 3.0),
    the provenance sidecar (``sources`` rows), fine-tuning adapter rows, or
    legacy combined rows (schema 2.x).  Clean dataset rows additionally get
    the provenance-leak check — the separation contract, verified per row.
    """
    from .records import Record
    from .schemas import (EXPORT_SCHEMA_VERSION, SCHEMA_VERSION,
                          validate_dataset_row, validate_record)
    path = Path(args.input)
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 2
    kinds = {"dataset": 0, "source": 0, "adapter": 0, "legacy": 0}
    malformed = 0
    issue_counts: dict[str, int] = {}
    ids: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                if malformed <= 5:
                    print(f"  malformed JSON on line {i}")
                continue
            issues: list[str] = []
            if isinstance(row, dict) and "sources" in row \
                    and "dataset_schema_version" in row:
                kinds["source"] += 1
                ids.append(row.get("id", ""))
                if not row.get("id"):
                    issues.append("source:missing_id")
                if not isinstance(row.get("sources"), list):
                    issues.append("source:sources_not_a_list")
                if row.get("license_status") not in ("declared", "unknown"):
                    issues.append("source:bad_license_status")
                if not row.get("verdict"):
                    issues.append("source:missing_verdict")
            elif isinstance(row, dict) and "record_type" not in row \
                    and ("messages" in row or "instruction" in row):
                kinds["adapter"] += 1
                if not row.get("messages") and not row.get("instruction"):
                    issues.append("adapter:empty_content")
            elif isinstance(row, dict) and row.get("schema_version") == \
                    EXPORT_SCHEMA_VERSION:
                kinds["dataset"] += 1
                ids.append(row.get("id", ""))
                issues += validate_dataset_row(row)
                rec = Record.from_dict(row)
                rec.schema_version = EXPORT_SCHEMA_VERSION
                issues += [x for x in validate_record(rec)
                           if not x.startswith("dataset:")]
            else:
                kinds["legacy"] += 1
                try:
                    rec = Record.from_dict(row)
                except TypeError:
                    issues.append("legacy:unknown_fields")
                    rec = Record()
                issues += validate_record(rec)
                ids.append(getattr(rec, "id", ""))
            for issue in issues:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
    dupes = [i for i in set(ids) if ids.count(i) > 1 and i]
    total = sum(kinds.values())
    summary = {
        "file": str(path),
        "file_kind": (max(kinds, key=kinds.get) if total else "empty"),
        "rows": kinds,
        "records": total,
        "unique_ids": len(set(i for i in ids if i)),
        "duplicate_ids": dupes[:10],
        "invalid_rows": sum(1 for _ in issue_counts),
        "issues": issue_counts,
        "valid": not issue_counts and not dupes,
        "malformed_lines": malformed,
        "record_schema_version": SCHEMA_VERSION,
        "dataset_schema_version": EXPORT_SCHEMA_VERSION,
        "note": "dataset rows carry training content only; provenance "
                "belongs in source-*.jsonl (leak-checked per row)",
    }
    strict_fail = args.strict and (not summary["valid"] or malformed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if strict_fail:
        print("STRICT VALIDATION: FAILED")
        return 1
    print("validation complete")
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    """Free storage: cache/temp by default; intermediates with --all."""
    from .storage.cache import ContentAddressedCache
    cfg = _build_config(args)
    workdir = cfg.workdir_path
    freed = 0
    cache_dir = Path(args.cache_dir) if args.cache_dir else \
        workdir / "cache"
    if cache_dir.exists():
        cache = ContentAddressedCache(cache_dir, max_bytes=1)
        freed += cache.clear()
        print(f"cache: freed {human_size(freed)} from {cache_dir}")
    for name in (".download.part", "*.tmp"):
        for p in workdir.rglob(name):
            try:
                freed += p.stat().st_size
                p.unlink()
            except OSError:
                pass
    if args.all:
        import shutil
        for stage in ("stages/raw", "stages/extracted", "stages/cleaned",
                      "stages/rejected"):
            d = workdir / stage
            if d.exists():
                size = sum(p.stat().st_size for p in d.rglob("*")
                           if p.is_file())
                shutil.rmtree(d, ignore_errors=True)
                freed += size
                print(f"removed {stage}: {human_size(size)}")
    print(f"total freed: {human_size(freed)}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run the synthetic local benchmark (no network needed)."""
    if getattr(args, "gold", False):
        from .quality.golden import run_gold_report
        result = run_gold_report()
        if args.out:
            Path(args.out).write_text(
                json.dumps(result, indent=2, ensure_ascii=False))
            print(f"gold evaluation report written to {args.out}")
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    from .benchmark import run_benchmark
    result = run_benchmark(profile=args.profile, out=Path(args.out)
                           if args.out else None)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="datafactory",
        description="DATA FACTORY - Autonomous AI Dataset Creation Agent")
    p.add_argument("--version", action="version",
                   version=f"datafactory {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default=None, help="config YAML path")
        sp.add_argument("--workdir", default=None, help="working directory")
        sp.add_argument("--log-level", default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    sp = sub.add_parser("init", help="write a default config file")
    sp.add_argument("--path", default="config/default.yaml")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("providers", help="list available data sources")
    sp.set_defaults(func=cmd_providers)

    sp = sub.add_parser("create", help="create a dataset for a topic "
                        "(primary entry point)")
    sp.add_argument("--topic", required=True,
                    help='topic, e.g. "Python programming beginner to '
                         'advanced"')
    sp.add_argument("--target-size", default=None, dest="target_size",
                    help="e.g. '10 GB', '500 MB'")
    sp.add_argument("--output", "--workdir", dest="workdir", default=None,
                    help="output working directory")
    sp.add_argument("--language", default=None,
                    help="natural language(s), e.g. 'en' or 'hi,en'; 'any' keeps all")
    sp.add_argument("--record-types", default=None, dest="record_types",
                    help="comma list: qa,instruction,code,explanation,"
                         "tutorial,document or 'mixed'")
    sp.add_argument("--difficulty", default=None,
                    choices=["beginner", "intermediate", "advanced",
                             "expert", "mixed"],
                    help="difficulty focus")
    sp.add_argument("--quality", default=None,
                    choices=["fast", "balanced", "strict"])
    _add_hardware_args(sp)
    sp.add_argument("--provider", action="append", dest="provider",
                    help="force provider(s), repeatable")
    sp.add_argument("--format", action="append",
                    choices=["jsonl", "json", "csv", "txt", "parquet"])
    sp.add_argument("--dataset-name", default=None, dest="dataset_name")
    sp.add_argument("--adapter", default=None,
                    choices=["chat", "instruction_io"])
    sp.add_argument("--keep-raw", action="store_true", dest="keep_raw")
    sp.add_argument("--keep-intermediate", action="store_true",
                    dest="keep_intermediate")
    sp.add_argument("--cache-dir", default=None, dest="cache_dir")
    sp.add_argument("--max-cache-size", default=None, dest="max_cache_size")
    sp.add_argument("--no-robots", action="store_true", dest="no_robots")
    sp.add_argument("--include-unknown-license", action="store_true",
                    help="keep records with unknown licenses (internal use)")
    sp.add_argument("--config", default=None, help="config YAML path")
    sp.add_argument("--log-level", default=None,
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sp.set_defaults(func=cmd_create)

    sp = sub.add_parser("plan", help="dry-run: show the structured plan and "
                        "resource estimate without collecting")
    _add_planner_arg(sp)
    sp.add_argument("instruction", nargs="*", help="dataset instruction")
    sp.add_argument("--topic", default=None)
    sp.add_argument("--target-size", default=None, dest="target_size")
    sp.add_argument("--workdir", default=None, dest="workdir")
    sp.add_argument("--config", default=None)
    sp.add_argument("--quality", default=None,
                    choices=["fast", "balanced", "strict"])
    sp.add_argument("--record-types", default=None, dest="record_types")
    sp.add_argument("--difficulty", default=None)
    sp.add_argument("--language", default=None)
    _add_hardware_args(sp)
    sp.add_argument("--json", action="store_true", dest="json",
                    help="print the versioned structured plan (JSON)")
    sp.add_argument("--show-queries", action="store_true",
                    dest="show_queries", help="include per-subtopic queries")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("doctor", help="hardware/resource report")
    sp.add_argument("--mode", "--hardware", dest="hardware", default="auto",
                    choices=["auto", "cpu", "gpu", "hybrid"])
    sp.add_argument("--max-ram-mb", type=int, default=None,
                    dest="max_ram_mb")
    sp.add_argument("--json", action="store_true", dest="json")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("run", help="start a dataset creation job")
    _add_planner_arg(sp)
    sp.add_argument("instruction", nargs="+", help="dataset instruction")
    sp.add_argument("--target-size", default=None,
                    help="e.g. '10 GB', '500 MB' (overrides instruction)")
    sp.add_argument("--dataset-name", default=None)
    sp.add_argument("--provider", action="append",
                    help="force provider(s), repeatable")
    sp.add_argument("--format", action="append",
                    choices=["jsonl", "json", "csv", "txt", "parquet"],
                    help="export format(s), repeatable")
    sp.add_argument("--concurrency", type=int, default=None)
    sp.add_argument("--no-robots", action="store_true",
                    help="disable robots.txt checks (not recommended)")
    sp.add_argument("--quality", default=None,
                    choices=["strict", "balanced", "fast"],
                    help="quality profile (strict exports VERIFIED only)")
    sp.add_argument("--language", default=None,
                    help="natural-language scope, e.g. 'hi,en'; 'any' keeps all")
    sp.add_argument("--region", default=None,
                    help="regional context, e.g. 'IN' for India")
    sp.add_argument("--keep-raw", action="store_true",
                    help="keep the raw stage after export")
    sp.add_argument("--keep-intermediate", action="store_true",
                    help="keep extracted/cleaned stages after export")
    sp.add_argument("--cache-dir", default=None,
                    help="content-addressed cache directory")
    sp.add_argument("--max-cache-size", default=None,
                    help="cache budget, e.g. '2 GB'")
    sp.add_argument("--adapter", default=None,
                    choices=["chat", "instruction_io"],
                    help="fine-tuning export adapter (default: canonical)")
    _add_hardware_args(sp)
    sp.add_argument("--include-unknown-license", action="store_true",
                    help="keep records with unknown licenses (internal use; "
                         "they are marked redistributable=false)")
    add_common(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("resume", help="resume a paused/failed job")
    sp.add_argument("--include-unknown-license", action="store_true",
                    help="keep records with unknown licenses (internal use)")
    add_common(sp)
    sp.set_defaults(func=cmd_resume)

    sp = sub.add_parser("status", help="show job status")
    add_common(sp)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("report", help="print the final markdown report")
    add_common(sp)
    sp.add_argument("--out", default=None, help="write to file")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("inspect", help="summarize an export directory")
    add_common(sp)
    sp.add_argument("--input", default=None,
                    help="export dir (default <workdir>/export)")
    sp.add_argument("--out", default=None, help="write JSON summary to file")
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("validate",
                        help="validate a JSONL export against the schemas")
    sp.add_argument("--input", required=True, help="JSONL file to validate")
    sp.add_argument("--strict", action="store_true",
                    help="exit non-zero on any issue")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("cleanup", help="free cache/temp storage")
    add_common(sp)
    sp.add_argument("--safe", action="store_true", default=True,
                    help="only cache/temp files (default)")
    sp.add_argument("--all", action="store_true",
                    help="also delete intermediate stage files")
    sp.add_argument("--cache-dir", default=None)
    sp.set_defaults(func=cmd_cleanup)

    sp = sub.add_parser("benchmark",
                        help="run the local synthetic benchmark")
    sp.add_argument("--gold", action="store_true",
                    help="run the gold evaluation-set calibration report "
                         "instead of the performance benchmark")
    sp.add_argument("--profile", default="standard",
                    choices=["standard", "fast", "strict"])
    sp.add_argument("--out", default=None, help="write JSON result to file")
    sp.set_defaults(func=cmd_benchmark)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
