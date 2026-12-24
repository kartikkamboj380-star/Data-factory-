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
    # dataset-research crawler identity
    user_agent: str = ("DataFactoryBot/0.1 (+https://github.com/datafactory)")
    timeout_seconds: float = 30.0
    connect_timeout_seconds: float = 10.0
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    per_host_rps: float = 2.0            # per-host request rate limit
    per_host_burst: int = 4
    # API hosts with documented limits well above polite-crawling rates
    api_host_rps: dict[str, float] = field(default_factory=lambda: {
        "api.github.com": 10.0, "pypi.org": 10.0})
    rate_limit_max_wait: float = 60.0    # longer waits skip the host instead
    circuit_breaker_failures: int = 5    # consecutive network errors per host
    circuit_breaker_cooldown: float = 60.0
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


@dataclass
class CollectConfig:
    # Hard ceilings so a runaway job cannot fill the disk.
    max_raw_bytes: str = "20 GB"
    max_records: int = 2_000_000
    batch_size: int = 200                # records per extraction/cleaning batch
    queue_size: int = 500                # backpressure bound between stages
    provider_timeout_seconds: float = 900.0
    # content-addressed cache for downloads/extracted artifacts
    cache_dir: str = ""                  # empty = <workdir>/cache
    max_cache_bytes: str = "2 GB"


@dataclass
class RetentionConfig:
    """Which intermediate stages survive a successful export."""
    keep_raw: bool = False               # raw stage is deleted after export
    keep_intermediate: bool = False      # extracted/cleaned/rejected deleted
    delete_workdir_on_success: bool = False


@dataclass
class QualityConfig:
    min_text_chars: int = 200
    max_text_chars: int = 200_000
    # documents are cut at headings into chunks of at most this many
    # characters (code blocks are never cut); smaller sections are merged or
    # dropped below the minimum
    chunk_max_chars: int = 4000
    chunk_min_chars: int = 120
    min_word_count: int = 40
    max_boilerplate_ratio: float = 0.55
    near_dup_threshold: float = 0.85     # Jaccard similarity considered duplicate
    minhash_num_perm: int = 128
    minhash_bands: int = 16
    corroboration_min_sources: int = 2   # independent sources to mark VERIFIED
    enable_contradiction_check: bool = True
    languages_allowed: list[str] = field(default_factory=list)  # empty = all
    min_relevance: float = 0.03         # topic-overlap floor for keeping
    code_verification: bool = True      # static code checks (syntax/AST)
    execute_code_tests: bool = False    # sandboxed execution (opt-in)
    # flag dangerous commands/code (chmod 777, shell=True, rm -rf /...);
    # flagged records cap at LIKELY and are quarantined in strict mode
    safety_flags: bool = True
    # flag Python-2-only/stale constructs (print statement, xrange,
    # urllib2, except E, v ...); flagged records cap at LIKELY and are
    # quarantined in strict mode so legacy material is never silently
    # presented as current training data
    stale_content_check: bool = True
    # When True, stale Python-2-only content is EXCLUDED from current
    # Python training exports in ALL quality profiles (balanced included),
    # not just strict.  Set include_legacy_python2=True to opt into a
    # separate legacy-data export instead.
    stale_content_exclude: bool = True
    # Opt-in: allow stale Python-2 records into the current-Python export
    # as a separate legacy-data stream.  Only meaningful when
    # stale_content_exclude is True.
    include_legacy_python2: bool = False
    # Optional GPU near-duplicate candidate generation (mission §4).  OFF by
    # default: the CPU path is the measured, verified default.  When True
    # AND torch+CUDA are present AND mode is gpu/hybrid, batch signature
    # generation runs on the GPU while exact Jaccard verification stays on
    # the CPU — acceptance semantics never change.  Requires the 'gpu'
    # extra; nothing is downloaded automatically.
    gpu_minhash: bool = False


@dataclass
class ExportConfig:
    formats: list[str] = field(default_factory=lambda: ["jsonl"])
    shard_size: str = "256 MB"
    include_unverified: bool = False     # export VERIFIED only by default
    include_uncertain: bool = True       # ...but keep UNCERTAIN, flagged
    hf_compatible: bool = True
    checksums: bool = True
    adapter_format: str = ""             # "" | chat | instruction_io
    # records whose license is unknown or unrecognised are quarantined unless
    # this is set (for internal use; they are marked redistributable=false)
    include_unknown_license: bool = False
    # grouped by source project, deterministic; used by the HF layout
    split_ratios: list[float] = field(
        default_factory=lambda: [0.9, 0.05, 0.05])   # train, validation, test
    split_seed: int = 0
    # target_reached means exported bytes >= target * (1 - tolerance)
    target_tolerance: float = 0.03
    # hard cap: target_size limits FINAL exported bytes (default).  True
    # restores the old unbounded export (documented escape hatch).
    allow_overshoot: bool = False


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
    # v0.6 hardening (mission §1A.B): bounded, cancellable, size-limited
    timeout_seconds: float = 60.0
    max_retries: int = 2                 # transient network errors only
    max_response_bytes: int = 1_000_000  # huge/malformed responses rejected
    cache_plans: bool = True             # reuse refined plans keyed by
    # normalized request + planner/taxonomy version (safe: keys include
    # taxonomy_version, so taxonomy changes invalidate the cache)


@dataclass
class MonitorConfig:
    progress_interval_seconds: float = 5.0
    sample_interval_seconds: float = 2.0
    write_jsonl_log: bool = True


@dataclass
class AIConfig:
    """AI-powered NLU planner (mission: AI-first understanding).

    The provider and model are user configuration: ``openai_compat`` covers
    any OpenAI-compatible API (OpenAI, vLLM, LM Studio, llama.cpp server,
    Together, Groq, OpenRouter, ...), ``ollama`` covers compatible local
    models, ``anthropic`` the Anthropic Messages API.

    Honesty rules: when ``enabled`` is false, or the provider is not
    configured/reachable, the deterministic planner is used and the fallback
    is RECORDED in the plan + manifest — the system never claims AI
    understanding happened when it did not.  An AI response that fails the
    strict JSON schema never reaches the execution engine.
    """
    enabled: bool = False
    provider: str = "openai_compat"       # openai_compat | ollama | anthropic
    model: str = ""                       # user-configured model name
    base_url: str = ""                    # provider default when empty
    api_key_env: str = "DATAFACTORY_API_KEY"
    timeout_seconds: float = 45.0
    max_retries: int = 2
    max_tokens: int = 1200
    temperature: float = 0.1
    min_confidence: float = 0.5
    cache: bool = True
    prompt_version: str = "2026.12"

    def to_nlu(self) -> "AIConfig":
        return self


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
    # quality profile: strict | balanced | fast (see datafactory/quality/policy.py)
    quality_profile: str = "balanced"
    # dataset natural-language scope (e.g. "hi,en") and region context ("IN")
    languages: str = ""
    region: str = ""
    # requested record types (empty = mixed/all); e.g. ["qa", "code"]
    record_types: list[str] = field(default_factory=list)
    # difficulty focus: beginner|intermediate|advanced|expert|mixed|""
    difficulty: str = ""
    # hardware mode: auto | cpu | gpu | hybrid (auto falls back to CPU
    # honestly; hybrid allows CPU+GPU stages to share work where measured)
    hardware_mode: str = "auto"
    # planner mode (v0.7): auto uses the AI NLU planner when it is enabled
    # AND a provider is configured AND reachable; otherwise the deterministic
    # planner runs and the fallback reason is recorded.  "ai" forces the AI
    # planner (clear error when unavailable); "deterministic" never calls a
    # model.  CLI: --planner auto|ai|deterministic
    planner_mode: str = "auto"
    # RAM cap in MB (0 = the auto budget: 15 GiB target on big machines,
    # scaled down to 70% of measured available RAM on smaller systems)
    max_ram_mb: int = 0
    # worker override (0 = auto per stage from the hardware profile)
    workers: int = 0
    # compute device for optional GPU stages: auto | cpu | cuda
    device: str = "auto"

    network: NetworkConfig = field(default_factory=NetworkConfig)
    crawl: CrawlConfig = field(default_factory=CrawlConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)

    # providers enabled for this run (empty = auto from plan)
    providers: list[str] = field(default_factory=list)
    provider_options: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------------ util
    def to_dict(self) -> dict[str, Any]:
        """Complete effective config as a JSON-safe dict (reproducibility)."""
        import dataclasses
        try:
            return dataclasses.asdict(self)
        except (TypeError, ValueError):  # pragma: no cover
            out: dict[str, Any] = {}
            for f in dataclasses.fields(self):
                val = getattr(self, f.name)
                out[f.name] = val if isinstance(
                    val, (str, int, float, bool, list, dict, type(None))
                ) else str(val)
            return out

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
