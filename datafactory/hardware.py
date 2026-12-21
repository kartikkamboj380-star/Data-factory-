"""Hardware detection and resource-aware tuning.

Detects CPU, RAM, disk and GPU (NVIDIA via nvidia-smi when present) at
runtime and derives safe defaults:

* worker counts and batch sizes tuned to measured cores/RAM
* memory/disk budgets the orchestrator enforces at runtime
* honest GPU reporting: if no usable GPU is detected, ``gpu_available`` is
  False and every GPU-capable stage reports ``NOT_CHECKED`` — the engine never
  claims GPU acceleration it does not perform.

``HardwareProfile.auto()`` never loads heavy stacks (no torch import); the
optional ``gpu`` extra can add richer detection later without changing this
contract.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GPUInfo:
    available: bool = False
    name: str = ""
    vram_mb: int = 0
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
                "driver_version": self.driver_version,
                "cuda_version": self.cuda_version,
            })
        elif self.error:
            d["error"] = self.error
        return d


@dataclass
class HardwareProfile:
    cpu_cores: int = 1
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
    mode: str = "auto"             # auto | cpu | gpu

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": self.cpu_cores,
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
    def effective_mode(self) -> str:
        """The mode actually usable: 'gpu' only when a GPU was detected."""
        if self.mode == "gpu" and not self.gpu.available:
            return "cpu"          # graceful fallback, reported honestly
        if self.mode == "auto" and self.gpu.available:
            return "gpu"
        return self.mode if self.mode != "auto" else "cpu"

    # ------------------------------------------------------------ detection
    @classmethod
    def detect(cls, mode: str = "auto", max_ram_mb: int = 0) -> "HardwareProfile":
        import platform as _platform
        import sys

        prof = cls(mode=mode, max_ram_mb=max_ram_mb)
        prof.cpu_cores = os.cpu_count() or 1
        prof.platform = _platform.platform()
        prof.python_version = sys.version.split()[0]
        prof._detect_ram()
        prof._detect_disk()
        prof._detect_gpu()
        prof._tune()
        return prof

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
        first = rows[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            self.gpu.name = parts[0]
            m = re.match(r"(\d+)", parts[1])
            self.gpu.vram_mb = int(m.group(1)) if m else 0
            self.gpu.driver_version = parts[2]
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
        cores = max(1, self.cpu_cores)
        # workers: leave one core for the event loop / IO
        self.recommended_workers = max(2, min(8, cores - 1))
        # batch size scales gently with RAM (bounded 100..500)
        ram_mb = self.max_ram_mb or self.ram_available_mb
        if ram_mb >= 8192:
            self.recommended_batch_size = 500
        elif ram_mb >= 4096:
            self.recommended_batch_size = 250
        else:
            self.recommended_batch_size = 100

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
        ram_budget = self.max_ram_mb or int(self.ram_available_mb * 0.7)
        return {
            "max_disk_bytes": max_disk_use,
            "disk_free_bytes": free,
            "ram_budget_mb": ram_budget,
            "workers": self.recommended_workers,
            "batch_size": self.recommended_batch_size,
            "gpu_used": self.effective_mode == "gpu",
        }


def format_hardware_report(prof: HardwareProfile) -> str:
    """Human-readable hardware summary for `datafactory doctor`."""
    g = prof.gpu
    lines = [
        "DATA FACTORY hardware report",
        f"  cpu cores        : {prof.cpu_cores} (usage {prof.cpu_percent}%)",
        f"  ram total/avail  : {prof.ram_total_mb} MB / "
        f"{prof.ram_available_mb} MB",
        f"  disk free        : {prof.disk_free_gb:.1f} GB / "
        f"{prof.disk_total_gb:.1f} GB",
        "  gpu              : "
        + (f"{g.name} ({g.vram_mb} MB, driver {g.driver_version}, "  # noqa: E501
           f"CUDA {g.cuda_version or 'unknown'})" if g.available
           else f"not available ({g.error})"),
        f"  effective mode   : {prof.effective_mode}"
        + (" (GPU detected; stages that have GPU implementations will "
           "report their usage — no stage silently claims acceleration)"
           if prof.effective_mode == "gpu" else ""),
        f"  recommended      : workers={prof.recommended_workers}, "
        f"batch={prof.recommended_batch_size}",
        f"  platform         : {prof.platform} (Python "
        f"{prof.python_version})",
    ]
    return "\n".join(lines)
