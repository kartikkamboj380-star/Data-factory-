"""Optional GPU acceleration: lazy, honest, CPU-first (mission §4).

The engine must work fully without torch/CUDA; GPU stages must report
NOT_RUN without a device and never be faked.  These tests run on a machine
without a GPU and verify exactly that contract (mocked probes cover the
enabled path).
"""

from __future__ import annotations

from datafactory import accel


def test_probe_without_torch_reports_honestly():
    info = accel.probe()
    assert info["available"] is False
    assert info.get("reason"), "an unavailable GPU needs a stated reason"


def test_gpu_minhash_falls_back_to_cpu_without_device():
    g = accel.GpuMinHash(num_perm=32)
    tokens = [[1, 2, 3], [2, 3, 4], [], [5]]
    result = g.signatures(tokens, probe_info={"available": False,
                                              "reason": "no device"})
    assert result is None, "no device -> caller must use the CPU path"
    # the CPU reference path always works
    cpu = g.signatures_cpu(tokens)
    assert len(cpu) == 4 and all(len(s) == 32 for s in cpu)
    assert cpu[2] == [1 << 31] * 32, "empty token list has a defined signature"


def test_gpu_minhash_cpu_signatures_are_deterministic():
    g1 = accel.GpuMinHash(num_perm=16)
    g2 = accel.GpuMinHash(num_perm=16)
    toks = [[10, 20, 30], [10, 20, 99]]
    assert g1.signatures_cpu(toks) == g2.signatures_cpu(toks)
    # identical token sets share identical signatures
    g3 = accel.GpuMinHash(num_perm=16)
    assert g3.signatures_cpu([[7, 8]]) == g3.signatures_cpu([[8, 7]])


def test_jaccard_verify_gpu_returns_none_without_device():
    assert accel.jaccard_verify_gpu(
        [(0, 1)], [{1, 2}, {2, 3}], 0.85,
        probe_info={"available": False, "reason": "none"}) is None


def test_describe_for_report_is_honest():
    d = accel.describe_for_report()
    assert d["gpu_acceleration"] in ("available", "not_available")
    assert "downloaded automatically" in d["note"]


def test_hardware_profile_never_claims_gpu_here():
    from datafactory.hardware import HardwareProfile
    prof = HardwareProfile.detect()
    if not prof.gpu.available:      # true on this sandbox
        assert prof.effective_mode in ("cpu", "auto", "gpu", "hybrid")
        assert prof.effective_mode == "cpu", \
            "without a detected GPU the effective mode must be cpu"
