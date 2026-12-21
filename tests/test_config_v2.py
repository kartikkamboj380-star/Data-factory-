"""v2 configuration tests: new sections + example configs (spec §12)."""

from __future__ import annotations

from pathlib import Path

from datafactory.config import AccelConfig, Config, ResourcesConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_has_v2_sections():
    cfg = Config()
    assert isinstance(cfg.accel, AccelConfig)
    assert isinstance(cfg.resources, ResourcesConfig)
    assert cfg.accel.mode == "auto"
    assert cfg.accel.gpu_batch_size == 32
    assert cfg.resources.workers == "auto"
    assert cfg.resources.memory_budget_gb == "auto"
    assert cfg.export.overwrite is False
    assert cfg.export.task_format == "auto"
    assert cfg.export.provenance == "separate"
    assert cfg.quality.accepted_labels == []
    assert cfg.quality.min_quality_score == 0.0
    assert cfg.quality.redact_emails is True
    assert cfg.quality.safety_filter is True
    assert cfg.crawl.adaptive_concurrency is True


def test_default_yaml_matches_dataclass():
    cfg = load_config(ROOT / "config" / "default.yaml")
    assert cfg.accel.mode == "auto"
    assert cfg.export.provenance == "separate"
    assert cfg.quality.validate_code_syntax is True


def test_example_configs_load():
    expected = {
        "csharp.yaml": ("auto", "csharp-dotnet"),
        "auto-fast.yaml": ("auto", "auto-fast"),
        "cpu-only.yaml": ("cpu", "cpu-only"),
        "gpu.yaml": ("gpu", "gpu-accelerated"),
    }
    for name, (mode, dataset) in expected.items():
        path = ROOT / "config" / name
        assert path.is_file(), f"missing example config {name}"
        cfg = load_config(path)
        assert cfg.accel.mode == mode, name
        assert cfg.dataset_name == dataset, name


def test_csharp_config_shape():
    cfg = load_config(ROOT / "config" / "csharp.yaml")
    assert "github" in cfg.providers
    gh = cfg.provider_options["github"]
    assert gh["fetch_files"] is True
    assert ".cs" in [e.lower() for e in gh["file_extensions"]]
    assert cfg.export.provenance == "separate"
    assert "VERIFIED" in cfg.quality.accepted_labels


def test_gpu_config_requests_gpu_with_fallback_semantics():
    cfg = load_config(ROOT / "config" / "gpu.yaml")
    assert cfg.accel.mode == "gpu"          # requested...
    # ...resolution happens at runtime with CPU fallback (runtime.py tests)
    assert cfg.accel.vram_margin_gb > 0


def test_auto_fast_config_has_tuner_caps():
    cfg = load_config(ROOT / "config" / "auto-fast.yaml")
    assert cfg.crawl.adaptive_concurrency is True
    assert 0 < cfg.crawl.max_concurrency <= 64
    assert cfg.crawl.concurrency <= cfg.crawl.max_concurrency


def test_env_override_for_new_keys(monkeypatch):
    monkeypatch.setenv("DATAFACTORY_ACCEL__MODE", "cpu")
    monkeypatch.setenv("DATAFACTORY_QUALITY__MIN_QUALITY_SCORE", "0.25")
    cfg = load_config()
    assert cfg.accel.mode == "cpu"
    assert cfg.quality.min_quality_score == 0.25
