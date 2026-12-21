"""Runtime hardware detection and acceleration modes (CPU/RAM/GPU).

Honest by design: nothing here *claims* GPU acceleration — it detects
what the machine actually has, resolves the configured mode against
reality, and reports back.  When no compatible GPU exists every mode
falls back to CPU without crashing (spec §2, §8).

All probes are dependency-free (stdlib + optional ``nvidia-smi``) and
never raise: detection failure degrades to conservative CPU values.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("datafactory.runtime")

GB = 1024 ** 3

VALID_ACCEL_MODES = ("auto", "cpu", "gpu", "mixed")


# --------------------------------------------------------------------- CPU
@dataclass(frozen=True)
class CoreInfo:
    logical: int
    physical: int          # best effort; falls back to logical


def detect_cores() -> CoreInfo:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        # Best effort: count unique physical id/core id pairs on Linux.
        base = "/sys/devices/system/cpu/cpu0/topology"
        pkg = open(f"{base}/physical_package_id").read().strip()
        core = open(f"{base}/core_id").read().strip()
        seen: set[tuple[str, str]] = set()
        for cpu in os.listdir("/sys/devices/system/cpu"):
            if not cpu.startswith("cpu") or not cpu[3:].isdigit():
                continue
            try:
                p = open(f"/sys/devices/system/cpu/{cpu}/topology/"
                         f"physical_package_id").read().strip()
                c = open(f"/sys/devices/system/cpu/{cpu}/topology/"
                         f"core_id").read().strip()
                seen.add((p, c))
            except OSError:
                continue
        if seen:
            physical = len(seen)
        else:  # pragma: no cover - topology files absent
            physical = logical
        del pkg, core
    except OSError:  # pragma: no cover - non-Linux
        physical = logical
    return CoreInfo(logical=max(1, logical), physical=max(1, physical))


# --------------------------------------------------------------------- RAM
@dataclass(frozen=True)
class MemoryInfo:
    total_gb: float
    available_gb: float


def detect_memory() -> MemoryInfo:
    """Total/available RAM.  Linux /proc/meminfo, POSIX fallback."""
    total = avail = 0
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    info[key] = int(parts[0]) * 1024   # kB -> bytes
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable",
                         info.get("MemFree", 0))
    except OSError:  # pragma: no cover - non-Linux
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            avail = total // 2
        except (ValueError, OSError, AttributeError):
            total, avail = 8 * GB, 4 * GB
    if total <= 0:  # pragma: no cover - degenerate
        total, avail = 8 * GB, 4 * GB
    avail = min(avail, total)
    return MemoryInfo(total_gb=round(total / GB, 2),
                      available_gb=round(avail / GB, 2))


# --------------------------------------------------------------------- GPU
@dataclass(frozen=True)
class GpuInfo:
    available: bool
    model: str = ""
    vram_gb: float = 0.0
    driver: str = ""
    reason: str = ""          # why unavailable (for honest reporting)
    backend: str = ""         # e.g. "nvidia-smi"


def _nvidia_smi() -> GpuInfo:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return GpuInfo(False, reason="nvidia-smi_not_found")
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return GpuInfo(False, reason=f"nvidia-smi_error:{exc.__class__.__name__}")
    if out.returncode != 0 or not out.stdout.strip():
        return GpuInfo(False, reason=f"nvidia-smi_rc={out.returncode}")
    first = out.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return GpuInfo(False, reason="nvidia-smi_unparsable_output")
    try:
        vram_mb = float(parts[1])
    except ValueError:
        vram_mb = 0.0
    return GpuInfo(True, model=parts[0], vram_gb=round(vram_mb / 1024, 2),
                   driver=parts[2], backend="nvidia-smi")


_GPU_CACHE: GpuInfo | None = None


def detect_gpu(refresh: bool = False) -> GpuInfo:
    """Detect an NVIDIA GPU via nvidia-smi.  Never raises, never guesses."""
    global _GPU_CACHE
    if _GPU_CACHE is None or refresh:
        _GPU_CACHE = _nvidia_smi()
        if _GPU_CACHE.available:
            log.info("GPU detected: %s (%.1f GB VRAM, driver %s)",
                     _GPU_CACHE.model, _GPU_CACHE.vram_gb,
                     _GPU_CACHE.driver)
        else:
            log.info("GPU unavailable: %s", _GPU_CACHE.reason)
    return _GPU_CACHE


# ------------------------------------------------------------ accel modes
@dataclass(frozen=True)
class AccelState:
    """Resolved processing mode after checking it against real hardware."""
    requested: str
    mode: str                 # effective: "cpu" | "gpu" | "mixed"
    gpu: GpuInfo
    gpu_used: bool            # True only when mode really uses the GPU
    fallback: bool            # True when gpu/mixed silently fell back to cpu
    reason: str = ""

    def report(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "effective_mode": self.mode,
            "gpu_available": self.gpu.available,
            "gpu_model": self.gpu.model or None,
            "gpu_vram_gb": self.gpu.vram_gb or None,
            "gpu_used": self.gpu_used,
            "cpu_fallback": self.fallback,
            "reason": self.reason,
        }


def resolve_accel(mode: str = "auto") -> AccelState:
    """Resolve configured accel mode against detected hardware.

    * ``cpu``    -> always CPU.
    * ``auto``   -> GPU when present, else CPU (no error).
    * ``gpu``    -> GPU when present, else *fall back to CPU* (never crash).
    * ``mixed``  -> GPU+CPU when present, else CPU fallback.
    """
    mode = (mode or "auto").lower().strip()
    if mode not in VALID_ACCEL_MODES:
        raise ValueError(
            f"invalid accel.mode {mode!r}; expected one of {VALID_ACCEL_MODES}")
    gpu = detect_gpu()
    if mode == "cpu":
        return AccelState(mode, "cpu", gpu, gpu_used=False, fallback=False,
                          reason="configured_cpu_only")
    if gpu.available:
        eff = "gpu" if mode == "gpu" else "mixed" if mode == "mixed" else "gpu"
        # 'auto' behaves as GPU-capable: only stages that genuinely benefit
        # (similarity batch math) are routed to it; downloads/HTML stay CPU.
        return AccelState(mode, eff, gpu, gpu_used=True, fallback=False,
                          reason="gpu_confirmed_by_runtime")
    if mode in ("gpu", "mixed"):
        return AccelState(mode, "cpu", gpu, gpu_used=False, fallback=True,
                          reason=f"cpu_fallback:{gpu.reason}")
    return AccelState(mode, "cpu", gpu, gpu_used=False, fallback=False,
                      reason=gpu.reason or "no_gpu")


# --------------------------------------------------------- memory budget
def as_auto_int(value: Any, default: int) -> int:
    """Config helper: 'auto' -> default, '8'/8 -> 8."""
    if value is None or (isinstance(value, str) and
                         value.lower().strip() in ("auto", "")):
        return default
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def resolve_memory_budget_gb(cfg_value: Any) -> float:
    """Configured GB, or ~75% of *currently available* RAM when 'auto'.

    Never unconditionally reserves a large budget (spec §2): 'auto' tracks
    the machine; an explicit number is honoured but capped at total RAM.
    """
    mem = detect_memory()
    if cfg_value is None or (isinstance(cfg_value, str) and
                             cfg_value.lower().strip() in ("auto", "")):
        return round(mem.available_gb * 0.75, 2)
    try:
        want = float(cfg_value)
    except (TypeError, ValueError):
        return round(mem.available_gb * 0.75, 2)
    return round(max(0.25, min(want, mem.total_gb)), 2)


def peak_rss_bytes() -> int:
    """Peak resident set size of this process (ru_maxrss; Linux kB)."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kB, macOS reports bytes.
        return int(rss) * (1024 if os.uname().sysname != "Darwin" else 1)
    except Exception:  # pragma: no cover - non-POSIX
        return 0


def current_rss_bytes() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def under_memory_pressure(budget_gb: float, margin: float = 0.9) -> bool:
    """True when current RSS has crossed `margin` of the memory budget."""
    if budget_gb <= 0:
        return False
    return current_rss_bytes() >= budget_gb * GB * margin


# --------------------------------------------------------------- workers
def resolve_workers(cfg_value: Any, cores: CoreInfo | None = None) -> int:
    """Worker count: 'auto' -> sensible default from hardware.

    Auto keeps a thread for the event loop and OS: logical - 1 (min 1),
    never above physical * 2.  Explicit values are clamped to [1, logical*2]
    so a typo like 500 cannot destabilise the runtime (spec §8).
    """
    cores = cores or detect_cores()
    cap = max(1, cores.logical * 2)
    auto = max(1, min(cores.logical - 1, cores.physical)) or 1
    return min(cap, max(1, as_auto_int(cfg_value, auto)))


def estimate_batch_size(base: int, vram_gb: float, margin_gb: float,
                        item_mb: float = 0.5) -> int:
    """GPU batch sizing from free VRAM with a safety margin (spec §2)."""
    usable = max(0.0, vram_gb - max(0.0, margin_gb))
    if usable <= 0 or item_mb <= 0:
        return max(1, base // 8)
    by_vram = int((usable * 1024) / item_mb)
    return max(1, min(base, by_vram))


def hw_report(accel: AccelState | None = None,
              workers: int | None = None,
              memory_budget_gb: float | None = None) -> dict[str, Any]:
    """Structured hardware/acceleration report for logs & performance.json."""
    cores = detect_cores()
    mem = detect_memory()
    acc = accel or resolve_accel("auto")
    out: dict[str, Any] = {
        "cpu_logical": cores.logical,
        "cpu_physical": cores.physical,
        "ram_total_gb": mem.total_gb,
        "ram_available_gb": mem.available_gb,
        "peak_rss_gb": round(peak_rss_bytes() / GB, 3),
        **acc.report(),
    }
    if workers is not None:
        out["workers"] = workers
    if memory_budget_gb is not None:
        out["memory_budget_gb"] = memory_budget_gb
    return out


def gpu_similarity_available() -> tuple[bool, str]:
    """Is the optional GPU similarity backend usable (torch + CUDA)?

    Kept separate from detection: a GPU can exist while torch is absent —
    in that case near-dup verification stays on the CPU path.
    """
    state = detect_gpu()
    if not state.available:
        return False, state.reason
    try:
        import torch  # type: ignore
    except Exception:
        return False, "torch_not_installed"
    try:
        if not torch.cuda.is_available():  # pragma: no cover - odd driver
            return False, "torch_cuda_unavailable"
    except Exception:  # pragma: no cover
        return False, "torch_cuda_check_failed"
    return True, "ok"


_GPU_TORCH: Any = None


def gpu_jaccard_batch(sign_a: Any, sign_b: Any) -> Any | None:
    """Vectorised Jaccard similarity for signature matrices on GPU.

    ``sign_a``/``sign_b``: boolean numpy arrays (n, k).  Returns a numpy
    float array of similarities, or ``None`` when the GPU backend is not
    available (caller must use the CPU path — never fake results).
    """
    usable, _ = gpu_similarity_available()
    if not usable:
        return None
    global _GPU_TORCH
    try:
        import numpy as np
        import torch  # type: ignore
        _GPU_TORCH = torch
        a = torch.from_numpy(np.ascontiguousarray(sign_a)).cuda()
        b = torch.from_numpy(np.ascontiguousarray(sign_b)).cuda()
        inter = (a.unsqueeze(1) & b.unsqueeze(0)).sum(dim=-1).float()
        union = (a.unsqueeze(1) | b.unsqueeze(0)).sum(dim=-1).float()
        sim = inter / union.clamp(min=1)
        return sim.cpu().numpy()
    except Exception as exc:  # OOM / driver issues -> CPU fallback
        log.warning("gpu similarity failed (%s); using CPU path",
                    exc.__class__.__name__)
        if _GPU_TORCH is not None:
            try:
                _GPU_TORCH.cuda.empty_cache()
            except Exception:  # pragma: no cover
                pass
        return None
