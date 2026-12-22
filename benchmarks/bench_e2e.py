"""End-to-end pipeline benchmark: same input, any engine checkout.

Runs ``python -m datafactory.cli run`` (collect -> extract -> clean -> verify ->
export) on the deterministic corpus from ``corpus.py`` through the offline
``local`` provider, so network speed never enters the numbers.  ``--engine``
selects which source tree is measured, which makes before/after comparisons on
identical input possible:

    python benchmarks/bench_e2e.py --engine /path/to/main --docs 4000 --repeats 3
    python benchmarks/bench_e2e.py --engine . --docs 4000 --repeats 3 \
        --out benchmarks/results/after-4000.json

Every number comes from the finished run: wall clock, child CPU time and peak
RSS from ``os.wait4``, record counts and bytes from the export manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from corpus import SEED, build_corpus

CONFIG = """\
target_size: 2 GB
providers: [local]
provider_options:
  local:
    paths: ["{corpus}"]
    license: MIT
collect:
  max_records: 5000000
export:
  formats: [jsonl]
  hf_compatible: false
monitor:
  progress_interval_seconds: 3600
  write_jsonl_log: false
"""


def environment(engine: Path) -> dict:
    def _git(*args: str) -> str:
        out = subprocess.run(["git", "-C", str(engine), *args],
                             capture_output=True, text=True, check=False)
        return out.stdout.strip() if out.returncode == 0 else ""

    mem_kb = 0
    try:
        with open("/proc/meminfo") as fh:
            mem_kb = int(fh.readline().split()[1])
    except (OSError, ValueError, IndexError):
        pass
    cpu_model = ""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    pkgs = subprocess.run([sys.executable, "-m", "pip", "list",
                           "--format=json"], capture_output=True, text=True,
                          check=False)
    versions = {}
    if pkgs.returncode == 0:
        versions = {p["name"]: p["version"] for p in json.loads(pkgs.stdout)
                    if p["name"].lower() in {
                        "httpx", "lxml", "beautifulsoup4", "pyyaml",
                        "pyarrow", "trafilatura", "numpy", "langdetect"}}
    return {
        "engine_sha": _git("rev-parse", "HEAD"),
        "engine_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_mb": mem_kb // 1024,
        "disk_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1),
        "gpu": "none" if not shutil.which("nvidia-smi") else "nvidia-smi found",
        "packages": versions,
    }


def run_once(engine: Path, corpus: Path, workroot: Path,
             timeout: float) -> dict:
    work = Path(tempfile.mkdtemp(prefix="bench-", dir=workroot))
    cfg = work / "bench.yaml"
    cfg.write_text(CONFIG.format(corpus=corpus))
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("DATAFACTORY_")}
    env["PYTHONPATH"] = str(engine)
    log = open(work / "run.log", "wb")  # noqa: SIM115 - closed below
    cmd = [sys.executable, "-m", "datafactory.cli", "run",
           "Create a Python programming dataset", "--config", str(cfg),
           "--workdir", str(work / "w")]
    started = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=engine, env=env, stdout=log, stderr=log)
    status, rusage = None, None
    while True:
        pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() - started > timeout:
            proc.kill()
            os.wait4(proc.pid, 0)
            log.close()
            shutil.rmtree(work, ignore_errors=True)
            return {"timed_out": True, "timeout_s": timeout}
        time.sleep(0.05)
    wall = time.monotonic() - started
    log.close()
    code = os.waitstatus_to_exitcode(status)
    manifests = list((work / "w" / "export").glob("*/manifest.json"))
    if code != 0 or not manifests:
        tail = (work / "run.log").read_text(errors="replace")[-3000:]
        raise RuntimeError(f"engine run failed (exit {code}):\n{tail}")
    manifest = json.loads(manifests[0].read_text())
    export_dir = manifests[0].parent
    data_bytes = sum(p.stat().st_size for p in export_dir.glob("*.jsonl"))
    records = 0
    for p in export_dir.glob("*.jsonl"):
        with open(p, "rb") as fh:
            records += sum(1 for line in fh if line.strip())
    extra = manifest.get("extra", {})
    stages = extra.get("metrics", {}).get("stages", {})
    result = {
        "wall_s": round(wall, 3),
        "cpu_user_s": round(rusage.ru_utime, 3),
        "cpu_sys_s": round(rusage.ru_stime, 3),
        "peak_rss_mb": round(rusage.ru_maxrss / 1024, 1),
        "exported_records": records,
        "exported_bytes": data_bytes,
        "items_consumed": stages.get("collect", {}).get("in_records", 0),
        "stage_records": {k: {"in": v.get("in_records"),
                              "accepted": v.get("accepted")}
                          for k, v in stages.items()},
        "stage_seconds": extra.get("stage_seconds", {}),
        "reconciled": extra.get("reconciliation", {}).get("matches"),
    }
    shutil.rmtree(work, ignore_errors=True)
    return result


def summarize(runs: list[dict], docs: int, input_bytes: int) -> dict:
    good = [r for r in runs if not r.get("timed_out")]
    if not good:
        return {"timed_out": True}
    walls = [r["wall_s"] for r in good]
    med = statistics.median(walls)
    return {
        "runs": len(good),
        "wall_s_median": round(med, 3),
        "wall_s_min": min(walls),
        "wall_s_max": max(walls),
        "wall_s_stdev": round(statistics.stdev(walls), 3) if len(walls) > 1
        else 0.0,
        "input_docs_per_s": round(docs / med, 1),
        "input_mb_per_s": round(input_bytes / 1e6 / med, 3),
        "exported_records_per_s": round(
            statistics.median(r["exported_records"] for r in good) / med, 1),
        "exported_records": good[-1]["exported_records"],
        "exported_bytes": good[-1]["exported_bytes"],
        "peak_rss_mb_max": max(r["peak_rss_mb"] for r in good),
        "cpu_s_median": round(statistics.median(
            r["cpu_user_s"] + r["cpu_sys_s"] for r in good), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", type=Path, default=HERE.parent)
    ap.add_argument("--docs", type=int, default=4000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--timeout", type=float, default=1500.0)
    ap.add_argument("--workroot", type=Path, default=Path("/tmp"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    engine = args.engine.resolve()
    corpus = args.workroot / f"df-corpus-{args.docs}-{args.seed}"
    meta_path = args.workroot / f"{corpus.name}.manifest.json"
    if meta_path.exists() and corpus.is_dir():
        meta = json.loads(meta_path.read_text())
    else:
        meta = build_corpus(corpus, args.docs, args.seed)
    runs = []
    for i in range(args.repeats):
        r = run_once(engine, corpus, args.workroot, args.timeout)
        runs.append(r)
        print(f"run {i + 1}/{args.repeats}: {json.dumps(r)}", file=sys.stderr)
        if r.get("timed_out"):
            break
    result = {
        "benchmark": "e2e-local",
        "command": "python benchmarks/bench_e2e.py " + " ".join(sys.argv[1:]),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": meta,
        "environment": environment(engine),
        "runs": runs,
        "summary": summarize(runs, args.docs, meta["bytes"]),
    }
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
