"""Hardware detection and resource-aware tuning.

Detects CPU, RAM, disk and GPU (NVIDIA via nvidia-smi when present) at
runtime and derives safe defaults:

* worker counts and batch sizes tuned to measured cores/RAM
* memory/disk budgets the orchestrator enforces at runtime
* honest GPU reporting: if no usable GPU is detected, ``gpu_available`` is
  False and every GPU-capable stage reports ``NOT_CHECKED`` — the engine never
  claims GPU acceleration it does not perform.

v0.6 additions:

* **CPU-quota awareness**: cgroup v2/v3 quota (``cpu.max``, cfs quota) and
  scheduler affinity are honored, so containers, Kaggle/Colab sandboxes and
  CI runners get the cores they can actually use — never ``os.cpu_count()``
  lies.
* **Memory budget**: ``max_ram_mb`` defaults to a 15 GiB working target when
  the machine has that much usable memory, and scales down automatically on
  smaller systems (never exceeding ~70% of what is actually available).
* **Modes**: ``auto | cpu | gpu | hybrid`` — ``hybrid`` explicitly allows a
  stage to share work between CPU and GPU when both are measured useful.

``HardwareProfile.detect`` never loads heavy stacks (no torch import); GPU
capability for optional acceleration stages is probed lazily by
:mod:`datafactory.accel` only when a GPU was detected here.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Default upper working budget for RAM-hungry stages (bounded batches,
# caches, indexes).  This is a target, never an allocation: the engine only
# uses what the workload needs and never exceeds real available memory.
DEFAULT_RAM_BUDGET_MB = 15 * 1024


@dataclass
class GPUInfo:
    available: bool = False
    name: str = ""
    vram_mb: int = 0
    total_vram_all_mb: int = 0
    driver_version: str = ""
    cuda_version: str = ""
    count: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "available": self.available,
            "count": self.count,
        }
        if self.available:
            d.update({
                "name": self.name,
                "vram_mb": self.vram_mb,
                "total_vram_all_mb": self.total_vram_all_mb,
                "driver_version": self.driver_version,
                "cuda_version": self.cuda_version,
            })
        elif self.error:
            d["error"] = self.error
        return d


@dataclass
class HardwareProfile:
    cpu_cores: int = 1
    cpu_quota_cores: float = 0.0   # 0 = no quota detected (unbounded)
    affinity_cores: int = 0        # sched_getaffinity (0 = unrestricted)
    cpu_percent: float = 0.0
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    gpu: GPUInfo = field(default_factory=GPUInfo)
    platform: str = ""
    python_version: str = ""
    # derived safe defaults (respect explicit user caps when set)
    recommended_workers: int = 2
    recommended_batch_size: int = 200
    max_ram_mb: int = 0            # 0 = uncapped (uses available RAM bounds)
    mode: str = "auto"             # auto | cpu | gpu | hybrid

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": self.cpu_cores,
            "cpu_quota_cores": self.cpu_quota_cores or None,
            "affinity_cores": self.affinity_cores or None,
            "cpu_percent": round(self.cpu_percent, 1),
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "disk_total_gb": round(self.disk_total_gb, 1),
            "disk_free_gb": round(self.disk_free_gb, 1),
            "gpu": self.gpu.to_dict(),
            "platform": self.platform,
            "python_version": self.python_version,
            "recommended_workers": self.recommended_workers,
            "recommended_batch_size": self.recommended_batch_size,
            "max_ram_mb": self.max_ram_mb,
            "mode": self.mode,
            "effective_mode": self.effective_mode,
        }

    @property
    def usable_cores(self) -> int:
        """Cores this process may actually use (quota/affinity-aware)."""
        cores = self.cpu_cores
        if self.affinity_cores:
            cores = min(cores, self.affinity_cores)
        if self.cpu_quota_cores:
            cores = min(cores, max(1, int(self.cpu_quota_cores)))
        return max(1, cores)

    @property
    def effective_mode(self) -> str:
        """The mode actually usable: 'gpu' only when a GPU was detected."""
        if self.mode in ("gpu", "hybrid") and not self.gpu.available:
            return "cpu"          # graceful fallback, reported honestly
        if self.mode == "auto" and self.gpu.available:
            return "hybrid"       # auto: use GPU-capable stages where useful
        if self.mode == "hybrid":
            return "hybrid"
        if self.mode == "gpu" and self.gpu.available:
            return "gpu"
        return self.mode if self.mode != "auto" else "cpu"

    # ------------------------------------------------------------ detection
    @classmethod
    def detect(cls, mode: str = "auto", max_ram_mb: int = 0) -> HardwareProfile:
        import platform as _platform
        import sys

        prof = cls(mode=mode, max_ram_mb=max_ram_mb)
        prof.cpu_cores = os.cpu_count() or 1
        prof.platform = _platform.platform()
        prof.python_version = sys.version.split()[0]
        prof._detect_cpu_quota()
        prof._detect_ram()
        prof._detect_disk()
        prof._detect_gpu()
        prof._tune()
        return prof

    def _detect_cpu_quota(self) -> None:
        """Detect the CPU cores this process may actually use.

        Checks scheduler affinity, then cgroup v2 ``cpu.max`` and cgroup v1
        cfs quota/period.  All detections are best-effort with safe
        fallbacks; nothing here can fail a run.
        """
        try:
            self.affinity_cores = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            self.affinity_cores = self.cpu_cores
        quota = 0.0
        # cgroup v2: /sys/fs/cgroup/cpu.max -> "max 100000" or "200000 100000"
        try:
            with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as fh:
                parts = fh.read().split()
            if len(parts) == 2 and parts[0] != "max":
                period = int(parts[1]) or 100000
                quota = int(parts[0]) / period
        except (OSError, ValueError):
            pass
        # cgroup v1: cfs_quota_us / cfs_period_us
        if not quota:
            try:
                with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                          encoding="ascii") as fh:
                    q = int(fh.read().strip())
                with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us",
                          encoding="ascii") as fh:
                    p = int(fh.read().strip())
                if q > 0 and p > 0:
                    quota = q / p
            except (OSError, ValueError):
                pass
        self.cpu_quota_cores = round(quota, 2) if quota else 0.0

    def _detect_ram(self) -> None:
        try:
            # ru_maxrss is per-process; total RAM needs /proc/meminfo or sysconf
            try:
                import psutil  # optional
                vm = psutil.virtual_memory()
                self.ram_total_mb = int(vm.total / (1024 * 1024))
                self.ram_available_mb = int(vm.available / (1024 * 1024))
                self.cpu_percent = psutil.cpu_percent(interval=0.1)
                return
            except ImportError:
                pass
            page = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            self.ram_total_mb = int(page * total_pages / (1024 * 1024))
            avail_kb = 0
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
                        break
            self.ram_available_mb = int(avail_kb * 1024 / (1024 * 1024)) \
                if avail_kb else int(self.ram_total_mb * 0.8)
        except (ImportError, OSError, ValueError):
            self.ram_total_mb = 4096
            self.ram_available_mb = 3072

    def _detect_disk(self) -> None:
        try:
            usage = shutil.disk_usage(os.getcwd())
            self.disk_total_gb = usage.total / 1024 ** 3
            self.disk_free_gb = usage.free / 1024 ** 3
        except OSError:
            pass

    def _detect_gpu(self) -> None:
        smi = shutil.which("nvidia-smi")
        if not smi:
            self.gpu.error = "nvidia-smi not found (no NVIDIA GPU visible)"
            return
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, timeout=10, text=True, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            self.gpu.error = f"nvidia-smi failed: {type(exc).__name__}"
            return
        rows = [r.strip() for r in (out.stdout or "").splitlines() if r.strip()]
        if not rows:
            self.gpu.error = "nvidia-smi returned no GPU rows"
            return
        self.gpu.count = len(rows)
        total_all = 0
        for row in rows:
            parts = [p.strip() for p in row.split(",")]
            m = re.match(r"(\d+)", parts[1]) if len(parts) >= 2 else None
            total_all += int(m.group(1)) if m else 0
        first = rows[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            self.gpu.name = parts[0]
            m = re.match(r"(\d+)", parts[1])
            self.gpu.vram_mb = int(m.group(1)) if m else 0
            self.gpu.driver_version = parts[2]
        self.gpu.total_vram_all_mb = total_all
        # CUDA runtime version (best effort)
        try:
            out2 = subprocess.run([smi], capture_output=True, timeout=10,
                                  text=True, check=True)
            m = re.search(r"CUDA Version:\s*([\d.]+)", out2.stdout or "")
            if m:
                self.gpu.cuda_version = m.group(1)
        except (subprocess.SubprocessError, OSError):
            pass
        self.gpu.available = True

    def _tune(self) -> None:
        """Derive safe defaults from measured hardware."""
        cores = self.usable_cores
        # workers: leave one core for the event loop / IO, scale with the
        # *usable* (quota-aware) core count, and cap to avoid oversubscription
        self.recommended_workers = max(2, min(16, cores - 1))
        # batch size scales gently with RAM (bounded 100..1000)
        ram_mb = self.ram_budget_mb
        if ram_mb >= 8192:
            self.recommended_batch_size = 500
        elif ram_mb >= 4096:
            self.recommended_batch_size = 250
        else:
            self.recommended_batch_size = 100

    @property
    def ram_budget_mb(self) -> int:
        """The effective RAM working budget for this machine.

        ``max_ram_mb`` (explicit override) wins.  Otherwise the budget is the
        15 GiB default target when the machine actually has that much usable
        memory, scaled down to 70% of what is available on smaller systems —
        it is never larger than what exists.
        """
        if self.max_ram_mb:
            return self.max_ram_mb
        avail = self.ram_available_mb or 3072
        return min(DEFAULT_RAM_BUDGET_MB, max(512, int(avail * 0.7)))

    def workers_for(self, stage: str) -> int:
        """Per-stage worker counts (network vs CPU-bound pools differ).

        ``network`` stages are I/O-bound and benefit from more concurrency
        than cores; CPU-bound stages (parse, clean, dedup, verify) use the
        usable core count minus the event loop.
        """
        cores = self.usable_cores
        if stage in ("collect", "network"):
            return max(4, min(32, cores * 2))
        if stage in ("export", "io"):
            return max(2, min(8, cores))
        # parse / clean / dedup / verify / extract
        return max(2, min(16, cores - 1))

    # ------------------------------------------------------------ budgets
    def collection_budget(self, target_bytes: int,
                          disk_path: str | os.PathLike | None = None
                          ) -> dict[str, Any]:
        """Resource budget for a job: max raw bytes and RAM headroom.

        Stops the job safely before disk exhaustion; scale by measured free
        disk, never by assumption.
        """
        path = Path(disk_path or os.getcwd())
        if not path.exists():
            path = Path(os.getcwd())
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            free = 0
        # keep a safety margin: min(3x target, 60% of free disk)
        max_disk_use = int(min(target_bytes * 3, free * 0.6))
        return {
            "max_disk_bytes": max_disk_use,
            "disk_free_bytes": free,
            "ram_budget_mb": self.ram_budget_mb,
            "workers": self.recommended_workers,
            "batch_size": self.recommended_batch_size,
            "cpu_quota_cores": self.cpu_quota_cores or None,
            "usable_cores": self.usable_cores,
            "gpu_used": self.effective_mode in ("gpu", "hybrid"),
        }


def format_hardware_report(prof: HardwareProfile) -> str:
    """Human-readable hardware summary for `datafactory doctor`."""
    g = prof.gpu
    quota = (f"{prof.cpu_quota_cores:g} core quota"
             if prof.cpu_quota_cores else "no quota detected")
    lines = [
        "DATA FACTORY hardware report",
        f"  cpu cores        : {prof.cpu_cores} logical, "
        f"{prof.usable_cores} usable ({quota}; affinity "
        f"{prof.affinity_cores or prof.cpu_cores}) "
        f"(usage {prof.cpu_percent}%)",
        f"  ram total/avail  : {prof.ram_total_mb} MB / "
        f"{prof.ram_available_mb} MB "
        f"(budget {prof.ram_budget_mb} MB)",
        f"  disk free        : {prof.disk_free_gb:.1f} GB / "
        f"{prof.disk_total_gb:.1f} GB",
        "  gpu              : "
        + (f"{g.name} ({g.vram_mb} MB, {g.count} device(s), "
           f"driver {g.driver_version}, CUDA {g.cuda_version or 'unknown'})"
           if g.available else f"not available ({g.error})"),
        f"  effective mode   : {prof.effective_mode}"
        + (" (GPU detected; GPU-capable stages probe torch lazily and "
           "report measured usage — no stage silently claims acceleration)"
           if prof.effective_mode in ("gpu", "hybrid") else
           " (CPU-only; GPU stages will report NOT_RUN honestly)"),
        f"  recommended      : workers={prof.recommended_workers}, "
        f"batch={prof.recommended_batch_size}, "
        f"ram_budget={prof.ram_budget_mb} MB",
        f"  platform         : {prof.platform} (Python "
        f"{prof.python_version})",
    ]
    return "\n".join(lines)
