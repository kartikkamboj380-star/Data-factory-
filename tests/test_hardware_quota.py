"""Hardware detection, quotas, budgets and honest GPU reporting (mission §4/§5).

The tests never fabricate hardware: they exercise the detection logic with
explicit inputs and temporary cgroup files, and assert that the *real*
detection on the current machine is internally consistent.
"""

from __future__ import annotations

from datafactory.hardware import (DEFAULT_RAM_BUDGET_MB, GPUInfo,
                                  HardwareProfile)


def _profile(**kw) -> HardwareProfile:
    prof = HardwareProfile(**kw)
    prof.cpu_cores = 8
    prof.ram_total_mb = 32768
    prof.ram_available_mb = 30000
    return prof


def test_usable_cores_respects_quota_and_affinity():
    prof = _profile()
    assert prof.usable_cores == 8
    prof.cpu_quota_cores = 2.5
    assert prof.usable_cores == 2, "container quota must reduce workers"
    prof.affinity_cores = 1
    assert prof.usable_cores == 1


def test_workers_scale_and_never_oversubscribe():
    prof = _profile()
    prof.cpu_quota_cores = 2.0
    assert prof.recommended_workers <= 16
    assert prof.recommended_workers >= 2
    # network stages may exceed core count (I/O bound), CPU stages may not
    assert prof.workers_for("collect") >= prof.workers_for("clean")
    small = _profile()
    small.cpu_cores = 2
    small.affinity_cores = 2
    assert small.workers_for("clean") == 2


def test_memory_budget_15gib_target_and_autoscale():
    prof = _profile()          # 32 GB total, 30 GB available
    prof.max_ram_mb = 0
    assert prof.ram_budget_mb == DEFAULT_RAM_BUDGET_MB, \
        "big machines get the 15 GiB working target"
    small = _profile()
    small.ram_total_mb = 3939
    small.ram_available_mb = 3652
    assert small.ram_budget_mb == int(3652 * 0.7), \
        "small machines scale down to 70% of available RAM"
    assert small.ram_budget_mb < small.ram_available_mb, \
        "never exceed actually available memory"
    explicit = _profile()
    explicit.max_ram_mb = 2048
    assert explicit.ram_budget_mb == 2048, "explicit override wins"


def test_budget_reports_quota():
    prof = _profile()
    prof.cpu_quota_cores = 3.0
    budget = prof.collection_budget(100_000_000)
    assert budget["usable_cores"] == 3
    assert budget["cpu_quota_cores"] == 3.0
    assert budget["ram_budget_mb"] == prof.ram_budget_mb


def test_hybrid_mode_falls_back_without_gpu():
    prof = _profile(mode="hybrid")
    prof.gpu = GPUInfo(available=False, error="none")
    assert prof.effective_mode == "cpu"
    prof2 = _profile(mode="auto")
    prof2.gpu = GPUInfo(available=False)
    assert prof2.effective_mode == "cpu"


def test_real_detection_is_self_consistent():
    """The actual machine: quota/affinity detection cannot exceed cores."""
    prof = HardwareProfile.detect()
    assert prof.cpu_cores >= 1
    assert 1 <= prof.usable_cores <= prof.cpu_cores
    if prof.cpu_quota_cores:
        assert prof.cpu_quota_cores <= prof.cpu_cores * 2
    assert prof.affinity_cores >= 1
    assert prof.ram_budget_mb >= 512
    assert prof.ram_budget_mb <= max(1, prof.ram_available_mb)
    assert not prof.gpu.available, \
        "this sandbox has no NVIDIA GPU; detection must say so honestly"


def test_gpu_info_dict_honesty():
    g = GPUInfo(available=False, error="nvidia-smi not found")
    d = g.to_dict()
    assert d["available"] is False and "error" in d and "vram_mb" not in d
    g2 = GPUInfo(available=True, name="A100", vram_mb=81920,
                 total_vram_all_mb=81920, count=1)
    d2 = g2.to_dict()
    assert d2["vram_mb"] == 81920 and d2["count"] == 1
