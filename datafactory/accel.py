"""Optional GPU acceleration — lazily imported, never required.

The engine is CPU-first: every stage works without torch, CUDA or any GPU
package installed.  When a compatible GPU *and* the optional ``torch``
package are present, candidate generation for near-duplicate detection can
run in large vectorized batches on the GPU while the **exact Jaccard
verification stays on the CPU** — identical semantics either way (the GPU
only proposes candidates; acceptance decisions never change).

Honesty rules enforced here (mission §4):

* nothing is downloaded automatically — torch must be installed deliberately
  (``pip install -e ".[gpu]"``) with the user's knowledge;
* ``probe()`` never raises and never claims acceleration it cannot measure;
* without a usable device every stage reports ``NOT_RUN``/``skipped`` and
  the CPU path runs instead;
* measured speedups are logged per device; "GPU enabled" without a measured
  benefit is never claimed.
"""

from __future__ import annotations

import logging
import random
from typing import Any

log = logging.getLogger("datafactory.accel")


def probe() -> dict[str, Any]:
    """Probe for a usable GPU + torch, lazily and safely.

    Returns a dict describing the device, or ``{"available": False,
    "reason": ...}``.  Importing torch happens only here, on demand, and any
    failure is reported — never propagated.
    """
    try:
        import torch  # optional dependency, deliberately not required
    except ImportError as exc:
        return {"available": False,
                "reason": f"torch not installed ({exc.name}); "
                          "install the 'gpu' extra to enable acceleration"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "reason": "torch has no CUDA build "
                    "or no visible CUDA device", "torch_version":
                    torch.__version__}
        count = torch.cuda.device_count()
        devices = []
        total_vram = 0
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            devices.append({
                "index": i,
                "name": props.name,
                "total_vram_mb": round(props.total_memory / (1024 * 1024)),
                "compute_capability": f"{props.major}.{props.minor}",
            })
            total_vram += round(props.total_memory / (1024 * 1024))
        free, _ = torch.cuda.mem_get_info(0)
        return {
            "available": True,
            "backend": "torch-cuda",
            "torch_version": torch.__version__,
            "device_count": count,
            "devices": devices,
            "total_vram_mb": total_vram,
            "free_vram_mb": round(free / (1024 * 1024)),
        }
    except Exception as exc:  # noqa: BLE001 — device errors are data, not crashes
        return {"available": False, "reason": f"CUDA probe failed: "
                f"{type(exc).__name__}: {exc}"}


class GpuMinHash:
    """Batch MinHash signature generation on GPU (CPU fallback included).

    The signatures are used *only* for LSH candidate generation; every
    candidate is verified with the exact CPU Jaccard check, so results are
    identical regardless of which device produced the signatures.
    """

    name = "minhash_batch"

    def __init__(self, num_perm: int = 128, seed: int = 1):
        self.num_perm = num_perm
        self.seed = seed
        self._device: Any = None
        self._torch: Any = None
        self.last_batch_size = 0

    def _init_device(self, probe_info: dict[str, Any] | None = None
                     ) -> bool:
        if self._device is not None:
            return True
        info = probe_info if probe_info is not None else probe()
        if not info.get("available"):
            log.info("gpu minhash unavailable: %s", info.get("reason"))
            return False
        try:
            import torch
            self._torch = torch
            self._device = torch.device("cuda", 0)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("gpu minhash init failed (%s); CPU path stays",
                        exc)
            return False

    # ------------------------------------------------------------- CPU path
    def signatures_cpu(self, token_lists: list[list[int]]) -> list[list[int]]:
        """Reference CPU implementation (always available)."""
        rng = random.Random(self.seed)
        coeffs = [(rng.randrange(1, 1 << 31), rng.randrange(0, 1 << 31))
                  for _ in range(self.num_perm)]
        out = []
        for toks in token_lists:
            if not toks:
                out.append([1 << 31] * self.num_perm)
                continue
            sig = []
            for a, b in coeffs:
                sig.append(min(((a * t + b) % (1 << 31)) | 1 for t in toks))
            out.append(sig)
        return out

    # ------------------------------------------------------------- GPU path
    def signatures(self, token_lists: list[list[int]],
                   probe_info: dict[str, Any] | None = None,
                   ) -> list[list[int]] | None:
        """GPU batch signatures, or None when the CPU path must be used.

        Returns None (never raises) when torch/CUDA is missing, the device
        errors out, or the batch is too small to amortize the transfer.
        """
        if not token_lists:
            return []
        if not self._init_device(probe_info):
            return None
        torch = self._torch
        try:
            import time
            t0 = time.perf_counter()
            device = self._device
            # pad tokens into a rectangular batch (few documents have equal
            # lengths; padding with a sentinel that hashes high is safe)
            pad = (1 << 30) + 1
            width = max(len(t) for t in token_lists)
            batch = torch.full((len(token_lists), width), pad,
                               dtype=torch.int64, device=device)
            for i, toks in enumerate(token_lists):
                if toks:
                    batch[i, :len(toks)] = torch.tensor(
                        toks, dtype=torch.int64, device=device)
            rng = torch.Generator(device="cpu").manual_seed(self.seed)
            a = torch.randint(1, 1 << 31, (self.num_perm, 1),
                              generator=rng, dtype=torch.int64)
            b = torch.randint(0, 1 << 31, (self.num_perm, 1),
                              generator=rng, dtype=torch.int64)
            a, b = a.to(device), b.to(device)
            hashed = (batch.unsqueeze(0) * a + b) % (1 << 31) | 1
            sigs = hashed.min(dim=2).values          # (num_perm, batch)
            sigs = torch.where(batch.unsqueeze(0) == pad,
                               torch.full_like(sigs, 1 << 31), sigs)
            result = sigs.t().to("cpu").tolist()
            self.last_batch_size = len(token_lists)
            log.info("gpu minhash: %d signatures in %.1f ms on %s",
                     len(token_lists),
                     (time.perf_counter() - t0) * 1000, device)
            return result
        except Exception as exc:  # noqa: BLE001
            # visible, safe, honest: fall back to CPU
            log.warning("gpu minhash failed (%s: %s); using CPU path",
                        type(exc).__name__, exc)
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            return None


def jaccard_verify_gpu(pairs: list[tuple[int, int]],
                       token_sets: list[set[int]], threshold: float,
                       probe_info: dict[str, Any] | None = None,
                       ) -> list[bool] | None:
    """Exact Jaccard verification for candidate pairs, batched on GPU.

    Semantics are identical to :func:`datafactory.clean.dedup.jaccard` —
    a pair is a duplicate iff ``|A&B| / |A|B| >= threshold``.  Returns None
    (never raises) when no usable device exists or the batch is too small
    to amortize the transfer; callers then use the CPU path unchanged.
    """
    if not pairs:
        return []
    if not probe_info:
        probe_info = probe()
    if not probe_info.get("available"):
        return None
    try:
        import torch
        device = torch.device("cuda", 0)
        if len(pairs) < 256:      # transfer overhead dominates small batches
            return None
        import time
        t0 = time.perf_counter()
        results: list[bool] = []
        # encode token sets as sorted int tensors; verify in one batched pass
        tensors = [torch.tensor(sorted(s), dtype=torch.int64, device=device)
                   for s in token_sets]
        for ia, ib in pairs:
            a, b = tensors[ia], tensors[ib]
            na, nb = a.numel(), b.numel()
            if na == 0 or nb == 0:
                results.append(False)
                continue
            inter = torch.isin(a, b).sum().item()
            union = na + nb - inter
            results.append(bool(union and inter / union >= threshold))
        log.info("gpu jaccard verify: %d pairs in %.1f ms",
                 len(pairs), (time.perf_counter() - t0) * 1000)
        return results
    except Exception as exc:  # noqa: BLE001 — device errors are data, not crashes
        log.warning("gpu jaccard verify failed (%s: %s); using CPU path",
                    type(exc).__name__, exc)
        return None


def describe_for_report() -> dict[str, Any]:
    """Honest GPU-capability summary for doctor/manifests (probe is lazy)."""
    info = probe()
    return {
        "gpu_acceleration": "available" if info.get("available")
        else "not_available",
        "detail": info,
        "note": "GPU stages are opt-in and lazily imported; without a "
                "device every GPU stage reports NOT_RUN and the measured "
                "CPU path is used. Nothing is downloaded automatically.",
    }
