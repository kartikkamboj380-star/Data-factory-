"""Runtime hardware detection / accel-mode tests (spec §2, §8)."""

from __future__ import annotations

import pytest

from datafactory import runtime as rt
from datafactory.config import Config, load_config


def test_detect_cores():
    c = rt.detect_cores()
    assert c.logical >= 1
    assert c.physical >= 1
    assert c.physical <= c.logical * 2


def test_detect_memory():
    m = rt.detect_memory()
    assert m.total_gb > 0
    assert 0 < m.available_gb <= m.total_gb


def test_detect_gpu_never_raises():
    g = rt.detect_gpu()
    assert isinstance(g.available, bool)
    if not g.available:
        assert g.reason            # honest reason when absent


def test_resolve_accel_cpu_mode():
    st = rt.resolve_accel("cpu")
    assert st.mode == "cpu" and st.gpu_used is False and st.fallback is False


def test_resolve_accel_auto_matches_hardware():
    st = rt.resolve_accel("auto")
    if st.gpu.available:
        assert st.mode in ("gpu", "mixed") and st.gpu_used
    else:
        assert st.mode == "cpu" and not st.gpu_used


def test_resolve_accel_gpu_falls_back_without_gpu():
    st = rt.resolve_accel("gpu")
    if st.gpu.available:
        assert st.mode == "gpu" and st.gpu_used and not st.fallback
    else:  # graceful CPU fallback — must not crash (spec §2)
        assert st.mode == "cpu" and st.fallback and not st.gpu_used
        assert st.reason.startswith("cpu_fallback:")


def test_resolve_accel_invalid_mode():
    with pytest.raises(ValueError):
        rt.resolve_accel("tpu")


def test_accel_report_is_honest():
    rep = rt.resolve_accel("auto").report()
    assert rep["gpu_used"] is (True if rep["gpu_available"] else False) or \
        rep["effective_mode"] == "cpu"
    assert "reason" in rep


def test_memory_budget_explicit_and_auto():
    cfg = Config()
    cfg.resources.memory_budget_gb = 25
    assert rt.resolve_memory_budget_gb(cfg.resources.memory_budget_gb) <= \
        rt.detect_memory().total_gb
    auto = rt.resolve_memory_budget_gb("auto")
    assert 0 < auto <= rt.detect_memory().available_gb


def test_memory_budget_auto_is_fraction_of_available():
    auto = rt.resolve_memory_budget_gb("auto")
    avail = rt.detect_memory().available_gb
    assert auto <= avail  # never claims more than the machine has


def test_resolve_workers_auto_and_clamped():
    cores = rt.detect_cores()
    auto = rt.resolve_workers("auto", cores)
    assert 1 <= auto <= cores.logical
    # absurd explicit value is clamped (no 500-worker defaults, spec §8)
    assert rt.resolve_workers(500, cores) <= cores.logical * 2
    # explicit values honoured up to the safety clamp
    assert rt.resolve_workers("8", cores) == min(8, cores.logical * 2)


def test_as_auto_int():
    assert rt.as_auto_int("auto", 4) == 4
    assert rt.as_auto_int("6", 4) == 6
    assert rt.as_auto_int(3, 4) == 3
    assert rt.as_auto_int(None, 4) == 4


def test_peak_and_current_rss():
    assert rt.peak_rss_bytes() > 0
    # current RSS may be 0 on exotic systems; peak must be real
    assert rt.current_rss_bytes() >= 0


def test_under_memory_pressure():
    assert rt.under_memory_pressure(0) is False      # disabled budget
    assert rt.under_memory_pressure(10_000) is False  # far above real RSS


def test_estimate_batch_size_respects_vram_margin():
    assert rt.estimate_batch_size(64, vram_gb=0.5, margin_gb=1.0) >= 1
    small = rt.estimate_batch_size(64, vram_gb=8, margin_gb=1, item_mb=1)
    big = rt.estimate_batch_size(64, vram_gb=8, margin_gb=0.1, item_mb=0.1)
    assert 1 <= small <= 64 and 1 <= big <= 64


def test_hw_report_shape():
    rep = rt.hw_report(workers=4, memory_budget_gb=1.5)
    for key in ("cpu_logical", "ram_total_gb", "peak_rss_gb", "effective_mode",
                "gpu_used", "workers", "memory_budget_gb"):
        assert key in rep


def test_gpu_similarity_backend_honest():
    usable, reason = rt.gpu_similarity_available()
    assert isinstance(usable, bool) and reason


def test_gpu_jaccard_returns_none_without_backend():
    np = pytest.importorskip("numpy")
    a = np.ones((2, 8), dtype=bool)
    out = rt.gpu_jaccard_batch(a, a)
    usable, _ = rt.gpu_similarity_available()
    if not usable:
        assert out is None


def test_config_sections_load():
    cfg = load_config()
    assert cfg.accel.mode == "auto"
    assert cfg.resources.workers == "auto"
    assert cfg.accel.gpu_batch_size == 32
