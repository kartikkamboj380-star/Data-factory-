"""Configuration management for DATA FACTORY.

Layered configuration: defaults -> config file (YAML) -> environment
overrides -> per-run CLI overrides.  Everything the pipeline does is
driven from configuration; nothing about sizes or concurrency is hardcoded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .util import parse_size

DEFAULT_CONFIG_PATHS = [
    Path("config/default.yaml"),
    Path("config.yaml"),
]


@dataclass
class NetworkConfig:
    user_agent: str = "DataFactoryBot/0.1 (+https://github.com/datafactory; dataset research)"
    timeout_seconds: float = 30.0
    connect_timeout_seconds: float = 10.0
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    per_host_rps: float = 2.0            # per-host request rate limit
    per_host_burst: int = 4
    max_response_bytes: int = 20 * 1024 * 1024
    respect_robots: bool = True
    verify_ssl: bool = True
    http2: bool = False
    proxy_url: str = ""


@dataclass
class CrawlConfig:
    max_depth: int = 2
    max_pages_per_host: int = 50
    max_pages_total: int = 5000
    allowed_domains: list[str] = field(default_factory=list)
    blocked_domains: list[str] = field(default_factory=list)
    url_include_patterns: list[str] = field(default_factory=list)  # substrings/regex
    url_exclude_patterns: list[str] = field(default_factory=list)
    concurrency: int = 8
    same_domain_only: bool = True
    fetch_sitemaps: bool = True
    sitemap_max_urls: int = 2000
    # Adaptive concurrency (spec §8): tuner starts at `concurrency`,
    # grows/shrinks on measured outcomes, and logs every decision.
    adaptive_concurrency: bool = True
    max_concurrency: int = 0            # 0 = auto (max(16, concurrency*2), cap 64)
    tuner_window_seconds: float = 5.0
    tuner_latency_target: float = 2.0   # seconds; above 2.5x -> back off


@dataclass
class CollectConfig:
    # Hard ceilings so a runaway job cannot fill the disk.
    max_raw_bytes: str = "20 GB"
    max_records: int = 2_000_000
    batch_size: int = 200                # records per extraction/cleaning batch
    queue_size: int = 500                # backpressure bound between stages
    provider_timeout_seconds: float = 900.0


@dataclass
class QualityConfig:
    min_text_chars: int = 200
    max_text_chars: int = 200_000
    min_word_count: int = 40
    max_boilerplate_ratio: float = 0.55
    near_dup_threshold: float = 0.85     # Jaccard similarity considered duplicate
    minhash_num_perm: int = 64
    minhash_bands: int = 16
    corroboration_min_sources: int = 2   # independent sources to mark VERIFIED
    enable_contradiction_check: bool = True
    languages_allowed: list[str] = field(default_factory=list)  # empty = all
    min_relevance: float = 0.03         # topic-overlap floor for keeping
    # --- acceptance policy (spec §5) ---
    min_quality_score: float = 0.0      # 0 = disabled; else floor on `overall`
    accepted_labels: list[str] = field(default_factory=list)
    # empty = legacy policy from export.include_* flags; non-empty = exact
    # label set allowed to export.  PENDING is never accepted (hard rule).
    validate_code_syntax: bool = True   # ast.parse Python code records
    redact_emails: bool = True          # personal data off by default (§10)
    safety_filter: bool = True          # harmful-instruction reject (§10)


@dataclass
class ExportConfig:
    formats: list[str] = field(default_factory=lambda: ["jsonl"])
    shard_size: str = "256 MB"
    include_unverified: bool = False     # export VERIFIED only by default
    include_uncertain: bool = True       # ...but keep UNCERTAIN, flagged
    hf_compatible: bool = True
    checksums: bool = True
    overwrite: bool = False    # never clobber a completed run unless asked
    task_format: str = "auto"  # auto | instruction | qa | code | docs (§6)
    provenance: str = "separate"   # separate | inline | none (spec §4)


@dataclass
class LLMConfig:
    enabled: bool = False
    provider: str = "openai_compat"      # openai_compat | ollama | none
    base_url: str = ""
    api_key_env: str = "DATAFACTORY_API_KEY"
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 2048
    use_tool_calling: bool = True


@dataclass
class MonitorConfig:
    progress_interval_seconds: float = 5.0
    sample_interval_seconds: float = 2.0
    write_jsonl_log: bool = True


@dataclass
class AccelConfig:
    """CPU/GPU processing mode (spec §2, §8).

    mode: auto | cpu | gpu | mixed — 'gpu'/'mixed' fall back to CPU at
    runtime when no compatible GPU is confirmed; never crash, never lie.
    """
    mode: str = "auto"
    gpu_batch_size: int = 32
    vram_margin_gb: float = 1.0


@dataclass
class ResourcesConfig:
    """Automatic resource tuning (spec §2, §8).

    workers: 'auto' or explicit count (clamped to hardware).
    memory_budget_gb: 'auto' (~75% of currently available RAM) or GB
    number — a budget is a *ceiling*, never a pre-allocation.
    """
    workers: Any = "auto"
    memory_budget_gb: Any = "auto"
    memory_pressure_margin: float = 0.9   # RSS fraction triggering downshift


@dataclass
class Config:
    workdir: str = "workdir"
    dataset_name: str = "dataset"
    topic: str = ""
    dataset_type: str = "general"        # programming | qa | instruction | ...
    target_size: str = "100 MB"
    # True when the operator set the size directly (CLI/env); only then does
    # config override a size mentioned in the natural-language instruction.
    target_size_explicit: bool = False
    seed: int = 42
    log_level: str = "INFO"

    network: NetworkConfig = field(default_factory=NetworkConfig)
    crawl: CrawlConfig = field(default_factory=CrawlConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    accel: AccelConfig = field(default_factory=AccelConfig)
    resources: ResourcesConfig = field(default_factory=ResourcesConfig)

    # providers enabled for this run (empty = auto from plan)
    providers: list[str] = field(default_factory=list)
    provider_options: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------------ util
    @property
    def target_bytes(self) -> int:
        return parse_size(self.target_size)

    @property
    def workdir_path(self) -> Path:
        return Path(self.workdir)

    @property
    def shard_bytes(self) -> int:
        return parse_size(self.export.shard_size)

    @property
    def max_raw_bytes(self) -> int:
        return parse_size(self.collect.max_raw_bytes)


def _merge(base: Any, override: dict[str, Any]) -> Any:
    """Recursively merge a dict of overrides into a dataclass instance."""
    if not isinstance(override, dict):
        return override
    for key, value in override.items():
        if not hasattr(base, key):
            raise KeyError(f"unknown config key: {key}")
        current = getattr(base, key)
        if dataclasses_is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(base, key, value)
    return base


def dataclasses_is_dataclass(obj: Any) -> bool:
    import dataclasses
    return dataclasses.is_dataclass(obj) and not isinstance(obj, type)


def _apply_env(cfg: Config) -> None:
    """Environment overrides: DATAFACTORY_<SECTION>__<KEY>=value"""
    prefix = "DATAFACTORY_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix):].lower().split("__")
        obj: Any = cfg
        for part in path[:-1]:
            if not hasattr(obj, part):
                obj = None
                break
            obj = getattr(obj, part)
        if obj is None or not hasattr(obj, path[-1]):
            continue
        current = getattr(obj, path[-1])
        if isinstance(current, bool):
            setattr(obj, path[-1], value.lower() in ("1", "true", "yes", "on"))
        elif isinstance(current, int):
            setattr(obj, path[-1], int(value))
        elif isinstance(current, float):
            setattr(obj, path[-1], float(value))
        elif isinstance(current, list):
            setattr(obj, path[-1], [v for v in value.split(",") if v])
        else:
            setattr(obj, path[-1], value)


def load_config(path: str | Path | None = None,
                overrides: dict[str, Any] | None = None) -> Config:
    """Load configuration from YAML (optional), env vars and overrides."""
    cfg = Config()
    candidates = [Path(path)] if path else DEFAULT_CONFIG_PATHS
    for candidate in candidates:
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            _merge(cfg, data)
            break
    if overrides:
        _merge(cfg, overrides)
    _apply_env(cfg)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    import dataclasses
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, sort_keys=False,
                       allow_unicode=True)
