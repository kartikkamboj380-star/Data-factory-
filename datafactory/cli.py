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
    if getattr(args, "log_level", None):
        overrides["log_level"] = args.log_level
    cfg = load_config(getattr(args, "config", None), overrides)
    return cfg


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
    from .agent.orchestrator import Orchestrator
    from .report.progress import ProgressReporter

    orch = Orchestrator(cfg, instruction)
    reporter = ProgressReporter(orch)
    reporter.start()
    try:
        result = await orch.run()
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
    print(f"DATA FACTORY v{__version__}")
    print(f"  instruction : {instruction}")
    print(f"  workdir     : {cfg.workdir}")
    print(f"  target size : {cfg.target_size}")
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
    """Validate a JSONL dataset against the record schemas (independent)."""
    from .schemas import SCHEMA_VERSION, validate_export_set
    from .records import record_from_json
    path = Path(args.input)
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 2
    records = []
    malformed = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(record_from_json(line))
            except json.JSONDecodeError:
                malformed += 1
                if malformed <= 5:
                    print(f"  malformed JSON on line {i}")
    summary = validate_export_set(records)
    summary["file"] = str(path)
    summary["malformed_lines"] = malformed
    summary["schema_version"] = SCHEMA_VERSION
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

    sp = sub.add_parser("run", help="start a dataset creation job")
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
                    help="natural-language scope, e.g. 'hi,en'")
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
    add_common(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("resume", help="resume a paused/failed job")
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
