"""Pipeline orchestrator: plan -> collect -> extract -> clean -> verify ->
export, with durable checkpoints, pause/resume and live monitoring.

Concurrency model
-----------------
* provider tasks (async) produce RawItems into a *bounded* queue (backpressure)
* one consumer task extracts/cleans in batches via worker threads (CPU offload)
* a corroboration index is built during collection; verification is a
  streaming second pass over the cleaned stage
* all state needed for resume lives in sqlite + append-only stage files

Stop semantics
--------------
``signal_stop``  - user asked to pause (SIGINT/SIGTERM) -> checkpoint & exit
``provider_stop`` - budgets reached -> stop collecting, continue to verify/export
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .. import __version__ as _ENGINE_VERSION
from ..clean import CleanPipeline
from ..clean.pipeline import CleanResult
from ..collect.fetcher import AsyncFetcher
from ..config import Config
from ..discovery import (
    DiscoveryContext,
    RawItem,
    get_provider,
    load_all_providers,
    topic_keywords,
)
from ..export.dataset import ExportOutcome, export_dataset, provider_report
from ..export.hf import SplitWriter, write_attributions, write_hf_layout
from ..export.manifest import build_manifest, target_reached, write_manifest
from ..export.quarantine import ReasonReport
from ..export.writers import SourceJsonlWriter, make_writer
from ..extract import extract_records_from_raw
from ..licensing import normalize_license
from ..quality import Verifier, admission_check, policy_from_config
from ..quality.language import LANGUAGE_SCRIPT
from ..records import Record, Stage
from ..report.metrics import Metrics, reconcile_provenance
from ..storage import (
    DedupIndex,
    JobState,
    Phase,
    ProgressTracker,
    ResourceMonitor,
    StageWriter,
    iter_stage_records,
    stage_bytes,
    stage_dir,
    stage_stats,
)
from ..storage.cache import ContentAddressedCache
from ..util import human_size, now_iso, parse_size
from .llm import LLMClient, build_llm, chat_with_retry
from ..util import atomic_write_json, atomic_write_text
from .planner import Plan, apply_config_overrides, build_plan
from .tools import TOOL_SCHEMAS, ToolExecutor

log = logging.getLogger("datafactory.orchestrator")

# a request about these keeps README setup sections
_SETUP_TOPIC_RE = re.compile(
    r"(?i)\b(install|setup|set up|packag|deploy|environment)")


class Orchestrator:
    def __init__(self, cfg: Config, instruction: str,
                 plan: Plan | None = None, llm: LLMClient | None = None):
        self.cfg = cfg
        self.instruction = instruction
        self.workdir = cfg.workdir_path
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.state = JobState(self.workdir / "job.sqlite")
        self.plan = plan
        self.llm = llm if llm is not None else build_llm(cfg.llm)
        self.signal_stop = asyncio.Event()     # user pause request
        self.provider_stop = asyncio.Event()   # budget reached / shutdown
        self.progress = ProgressTracker()
        self.monitor = ResourceMonitor(cfg.monitor.sample_interval_seconds)
        self.counters_local: dict[str, int] = {}
        self._counter_flushed = time.monotonic()
        self.errors: list[str] = []
        self.started_at = time.time()
        self._raw_writer: StageWriter | None = None
        self._extracted_writer: StageWriter | None = None
        self._cleaned_writer: StageWriter | None = None
        self._verified_writer: StageWriter | None = None
        self._rejected_writer: StageWriter | None = None
        self._pipeline: CleanPipeline | None = None
        self._verifier: Verifier | None = None
        self._clean_batch: list[Record] = []
        # collected items whose records are still in _clean_batch:
        # (url, frontier_url), marked done only once the batch is durable
        self._pending_items: list[tuple[str, str]] = []
        self._pending_urls: set[str] = set()
        self._budget_hit = False
        self._provider_results: dict[str, str] = {}
        self._split_ids: dict[str, list[str]] = {}
        self._split_groups: dict[str, str] = {}
        self.metrics = Metrics()
        self.run_id = uuid.uuid4().hex[:12]
        self.engine_version = _ENGINE_VERSION
        self.git_commit = _git_commit()
        # unknown licenses stay out unless configured; strict always does.
        # stale Python-2-only content is excluded unless legacy data is
        # explicitly opted into (both gates run in admission_check).
        self.policy = policy_from_config(
            cfg.quality_profile,
            require_known_license=(cfg.quality_profile == "strict"
                                   or not cfg.export.include_unknown_license),
            exclude_stale_content=cfg.quality.stale_content_exclude,
            include_legacy_python2=cfg.quality.include_legacy_python2)
        cache_dir = (cfg.collect.cache_dir
                     or str(self.workdir / "cache"))
        self.cache = ContentAddressedCache(
            cache_dir,
            max_bytes=parse_size(cfg.collect.max_cache_bytes))
        load_all_providers()

    # ------------------------------------------------------------- helpers
    @property
    def stopped(self) -> bool:
        return self.signal_stop.is_set()

    def _bump(self, key: str, n: int = 1) -> None:
        self.counters_local[key] = self.counters_local.get(key, 0) + n

    def _counters(self) -> dict[str, int]:
        """Persisted totals plus the increments not flushed yet."""
        totals = self.state.counters()
        for key, value in self.counters_local.items():
            totals[key] = totals.get(key, 0) + value
        return totals

    def _flush_counters(self, force: bool = False) -> None:
        now = time.monotonic()
        # while a batch is uncommitted its counters stay in memory, so a
        # crash does not leave counts for work that resume will redo
        if not force and (self._pending_items
                          or now - self._counter_flushed < 2.0):
            return
        if self.counters_local:
            self.state.add_counters(self.counters_local)
            self.counters_local.clear()
        self._counter_flushed = now

    def _install_signals(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, self._on_signal)

    def _on_signal(self) -> None:
        if not self.signal_stop.is_set():
            log.warning("pause signal received - finishing current items...")
            self.state.log_event("WARN", "pause signal received")
        self.signal_stop.set()
        self.provider_stop.set()

    def _note_error(self, msg: str) -> None:
        if len(self.errors) < 500:
            self.errors.append(f"{now_iso()} {msg}")

    def _apply_hardware_profile(self) -> None:
        """Tune batch size / report mode from measured hardware (auto mode).

        Explicit operator config always wins: tuning only replaces the
        *default* batch size (200), never a user-set value.  GPU mode is
        reported honestly — stages without GPU implementations run on CPU.
        """
        from ..hardware import HardwareProfile
        self.hardware_profile = HardwareProfile.detect(
            mode=self.cfg.hardware_mode, max_ram_mb=self.cfg.max_ram_mb)
        prof = self.hardware_profile
        if self.cfg.hardware_mode == "auto" \
                and self.cfg.collect.batch_size == 200:
            self.cfg.collect.batch_size = prof.recommended_batch_size
        if self.cfg.workers:
            # explicit --workers override: crawl concurrency + queues
            self.cfg.crawl.concurrency = max(2, self.cfg.workers)
        if prof.effective_mode == "cpu" and self.cfg.hardware_mode in (
                "gpu", "hybrid"):
            self.state.log_event(
                "WARN", "GPU requested but not available; running on CPU")
        self.metrics.bump("hardware_mode", 0)
        self.metrics.set_provider(
            "hardware", prof.effective_mode,
            cpu_cores=prof.cpu_cores, ram_mb=prof.ram_total_mb,
            gpu_available=prof.gpu.available)
        # (Cleaning stays single-threaded per batch: it is CPU-bound Python
        # work, so under the GIL a thread pool adds no throughput.  The
        # dedup index still benefits from batched commits -- one fsync per
        # batch instead of one per record -- in CleanPipeline.process.)

    def _check_disk_headroom(self) -> None:
        """Reserve disk space before starting; stop safely before exhaustion."""
        usage = shutil.disk_usage(self.workdir)
        need = self.cfg.target_bytes * 3          # stages + export + slack
        free = usage.free
        if need > free:
            raise RuntimeError(
                f"insufficient disk space: need ~{human_size(need)}, "
                f"free {human_size(free)} at {self.workdir}")
        self.metrics.bump("disk_free_bytes_at_start", free)

    def _apply_language_scope(self) -> None:
        """Map requested natural-language codes to script gates.

        e.g. 'hi,en' -> ['devanagari', 'latin'].  Empty scope = allow all.
        """
        codes = [c.strip().lower() for c in (self.plan.languages or "").split(",")
                 if c.strip()]
        if not codes:
            return
        scripts = list(dict.fromkeys(
            LANGUAGE_SCRIPT[code.split("-")[0]] for code in codes
            if code.split("-")[0] in LANGUAGE_SCRIPT))
        if scripts:
            self.cfg.quality.languages_allowed = scripts

    # -------------------------------------------------------------- LLM plan
    async def _refine_plan_with_llm(self) -> None:
        if self.llm is None or self.plan is None:
            return
        # reuse a previously refined plan? keyed by normalized request +
        # planner/taxonomy version so taxonomy changes invalidate it
        cache_key = (f"{self.plan.normalized_request}|{self.plan.topic}|"
                     f"{self.plan.planner_meta.get('taxonomy_version', '')}"
                     f"|{self.engine_version}")
        if self.cfg.llm.cache_plans and self._load_plan_cache(cache_key):
            log.info("LLM plan refinement loaded from cache")
            return
        executor = ToolExecutor(self.plan, self.state,
                                progress_fn=self._agent_progress)
        messages = [
            {"role": "system", "content": executor.system_prompt()},
            {"role": "user", "content":
                f"Instruction from the user: {self.instruction}\n"
                "Review the draft plan, adjust providers/options if needed, "
                "then call finish."},
        ]
        try:
            for _ in range(8):
                resp = await chat_with_retry(
                    self.llm, messages, tools=TOOL_SCHEMAS,
                    timeout_seconds=self.cfg.llm.timeout_seconds,
                    max_retries=self.cfg.llm.max_retries,
                    max_response_bytes=self.cfg.llm.max_response_bytes)
                if resp.tool_calls:
                    for tc in resp.tool_calls:
                        result = await executor.execute(tc.name, tc.arguments)
                        call_id = tc.id or f"call_{tc.name}"
                        messages.append({
                            "role": "assistant", "content": "",
                            "tool_calls": [{
                                "id": call_id, "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }],
                        })
                        messages.append({"role": "tool",
                                         "tool_call_id": call_id,
                                         "content": result})
                        if executor.finished:
                            break
                else:
                    messages.append({"role": "assistant",
                                     "content": resp.content})
                if executor.finished:
                    log.info("LLM finished plan refinement")
                    break
            # record how this plan was produced (mission §1A.B)
            self.plan.planner_meta["llm_assisted"] = True
            self.plan.planner_meta["mode"] = (
                "llm_assisted" if not getattr(self.plan, "field_evidence",
                                              {})
                else "hybrid")
            self.plan.planner_meta["llm_audit"] = executor.audit_log[-20:]
            if self.cfg.llm.cache_plans:
                self._save_plan_cache(cache_key)
        except Exception as exc:  # noqa: BLE001 - LLM is optional refinement
            self._note_error(f"llm_refine_failed:{type(exc).__name__}")
            log.warning("LLM plan refinement failed (%s); using "
                        "deterministic plan", exc)

    def _plan_cache_path(self) -> Path:
        return self.workdir / "plan_cache.json"

    def _load_plan_cache(self, key: str) -> bool:
        path = self._plan_cache_path()
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        entry = data.get(key) if isinstance(data, dict) else None
        if not isinstance(entry, dict):
            return False
        try:
            restored = Plan.from_dict(entry)
        except (TypeError, ValueError):
            return False
        self.plan = restored
        return True

    def _save_plan_cache(self, key: str) -> None:
        path = self._plan_cache_path()
        try:
            data = {}
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
            data = {k: v for k, v in list(data.items())[:20]}  # bounded cache
            data[key] = self.plan.to_dict()
            atomic_write_json(path, data)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            log.warning("plan cache not saved: %s", exc)

    def _agent_progress(self) -> dict[str, Any]:
        return {
            "phase": self.state.get_phase(),
            "counters": self._counters(),
            "stages_bytes": {s.value: stage_bytes(self.workdir, s)
                             for s in Stage},
            "frontier": self.state.frontier_counts(),
        }

    # ------------------------------------------------------------ main run
    async def run(self) -> dict[str, Any]:
        self._install_signals()
        self._apply_hardware_profile()
        self._check_disk_headroom()
        self.monitor.start()
        resume_phase = self.state.get_phase()
        job = self.state.get_job()
        if job and job.get("config_json") and resume_phase not in (
                Phase.INIT, None) and self.plan is None:
            try:
                saved = json.loads(job["config_json"])
                if "plan" in saved:
                    self.plan = Plan.from_dict(saved["plan"])
                if not self.instruction:
                    self.instruction = saved.get("instruction", "")
            except (json.JSONDecodeError, KeyError) as exc:
                log.warning("could not restore saved plan: %s", exc)

        if self.plan is None:
            self.state.set_phase(Phase.PLANNING)
            # AI NLU is the primary understanding path when configured;
            # build_plan_auto records any fallback honestly in planner_meta.
            from .nlu.planner import (PlanningClarificationNeeded,
                                      build_plan_auto)
            plan, outcome = await build_plan_auto(self.instruction, self.cfg)
            if plan is None:
                self.state.log_event(
                    "INFO", "clarification needed: "
                            f"{outcome.clarification_question}")
                raise PlanningClarificationNeeded(
                    outcome.clarification_question, outcome)
            self.plan = plan
            await self._refine_plan_with_llm()
        assert self.plan is not None
        # operator config always wins over a persisted plan (resume support)
        apply_config_overrides(self.plan, self.cfg)
        self._apply_language_scope()

        config_blob = json.dumps({
            "instruction": self.instruction,
            "plan": self.plan.to_dict(),
            "config": {"target_size": self.cfg.target_size,
                       "workdir": str(self.workdir)},
        }, ensure_ascii=False)
        self.state.init_job(self.instruction, config_blob)
        self.state.log_event(
            "INFO", f"plan ready: {self.plan.dataset_name} "
                    f"target={self.plan.target_size} "
                    f"providers={[p.name for p in self.plan.providers]}")

        result: dict[str, Any] = {}
        try:
            await self._collect_phase()
            if self.signal_stop.is_set():
                await self._pause()
                return {"status": "paused", "phase": self.state.get_phase()}
            await self._verify_phase()
            if self.signal_stop.is_set():
                await self._pause()
                return {"status": "paused", "phase": self.state.get_phase()}
            result = await self._export_phase()
        except asyncio.CancelledError:
            await self._pause()
            raise
        except Exception as exc:
            log.exception("job failed")
            self._note_error(f"fatal:{type(exc).__name__}:{exc}")
            self.state.set_phase(Phase.FAILED, error=str(exc)[:1000])
            self._flush_counters(force=True)
            self.monitor.stop()
            raise
        self.state.set_phase(Phase.DONE)
        self._flush_counters(force=True)
        self.monitor.stop()
        result["status"] = "done"
        return result

    async def _pause(self) -> None:
        await self._flush_clean_batch_local()
        self._flush_counters(force=True)
        with contextlib.suppress(Exception):
            self._close_writers()
        self.state.set_phase(Phase.PAUSED)
        self.state.log_event("INFO", "job paused (checkpoint saved)")
        log.info("job paused - resume with: datafactory resume --workdir %s",
                 self.workdir)
        self.monitor.stop()

    # ------------------------------------------------------ collect phase
    async def _collect_phase(self) -> None:
        assert self.plan is not None
        # If collection already finished in a previous run and budgets are
        # met, this returns almost immediately (idempotent resume).
        self.state.set_phase(Phase.COLLECTING)
        cfg = self.cfg
        shard = cfg.shard_bytes
        self._raw_writer = StageWriter(stage_dir(self.workdir, Stage.RAW),
                                       shard)
        self._extracted_writer = StageWriter(
            stage_dir(self.workdir, Stage.EXTRACTED), shard)
        self._cleaned_writer = StageWriter(
            stage_dir(self.workdir, Stage.CLEANED), shard)
        self._rejected_writer = StageWriter(
            self.workdir / "stages" / "rejected", shard)
        if self._pipeline is None:
            teaching = (self.plan.dataset_type != "technical_docs"
                        and not _SETUP_TOPIC_RE.search(self.plan.topic or ""))
            language = getattr(self.plan, "language", "")
            self._pipeline = CleanPipeline(
                cfg.quality,
                DedupIndex(self.workdir / "dedup.sqlite", autocommit=False),
                topic_keywords=topic_keywords(self.plan.topic,
                                              self.plan.dataset_type),
                min_relevance=cfg.quality.min_relevance,
                record_types=getattr(self.plan, "record_types", []),
                # a difficulty RANGE ("beginner-to-expert") must not
                # force-label every record: only a single level focuses
                difficulty=(self.plan.difficulty
                            if "," not in (self.plan.difficulty or "") else ""),
                topic_language=language,
                natural_languages=(getattr(self.plan, "languages", "")
                                   or "").split(","),
                teaching=teaching,
                # programming datasets: READMEs contribute code examples
                example_language=(language if teaching and (
                    language or self.plan.dataset_type == "programming")
                    else None))
        if self._verifier is None:
            self._verifier = Verifier(cfg.quality,
                                      self.workdir / "verification.sqlite")

        if not self.plan.providers:
            raise RuntimeError("plan contains no providers")

        from ..collect.revalidate import ValidatorStore
        validator_store = ValidatorStore(
            self.workdir / "revalidators.json")
        fetcher = AsyncFetcher(cfg.network,
                               validator_store=validator_store)
        self.fetcher = fetcher
        self.validator_store = validator_store
        queue: asyncio.Queue[RawItem | None] = asyncio.Queue(
            maxsize=max(16, cfg.collect.queue_size))

        # tiers run in order and stop at the byte budget, so the best
        # sources are collected first and weaker ones only fill the rest
        tiers: dict[int, list] = {}
        for p in self.plan.providers:
            tiers.setdefault(int(p.options.get("tier", 1)), []).append(p)
        tasks: list[asyncio.Task] = []
        try:
            for tier in sorted(tiers):
                if self._budget_hit or self.signal_stop.is_set():
                    break
                await self._collect_from(tiers[tier], fetcher, queue, tasks)
        finally:
            self.provider_stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._flush_clean_batch(force=True)
            self._close_writers()
            await fetcher.close()
        log.info("collection finished: %s", self._stage_summary())

    async def _collect_from(self, providers: list, fetcher: AsyncFetcher,
                            queue: asyncio.Queue,
                            tasks: list[asyncio.Task]) -> None:
        """Run ``providers`` concurrently, consuming until all finish or
        the collection budget is reached."""
        # each provider task receives its own DiscoveryContext (no shared
        # mutable provider_options between concurrent providers)
        started = [
            asyncio.create_task(
                self._provider_task(p, self._make_ctx(fetcher), queue))
            for p in providers
        ]
        tasks.extend(started)
        remaining = len(started)
        while remaining > 0:
            if self.signal_stop.is_set():
                break
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                if self._check_budget():
                    break
                self._flush_counters()
                continue
            if item is None:
                remaining -= 1
                continue
            if self._check_budget():
                break
            try:
                await self._consume_item(item)
            except Exception as exc:  # noqa: BLE001
                self._note_error(f"consume:{type(exc).__name__}:{exc}")
                log.warning("failed to process %s: %s", item.url, exc)
            self._flush_counters()

    def _make_ctx(self, fetcher: AsyncFetcher) -> DiscoveryContext:
        assert self.plan is not None
        return DiscoveryContext(
            fetcher=fetcher, config=self.cfg, topic=self.plan.topic,
            dataset_type=self.plan.dataset_type,
            budget_bytes=self.plan.target_bytes * 3,
            stop_event=self.provider_stop,
            provider_options={}, state=self.state,
            counters=self.counters_local,
            cache=self.cache,
        )

    def _check_budget(self) -> bool:
        """True when collection should stop; sets provider_stop."""
        if self._budget_hit:
            return True
        reasons = []
        # Overshoot: verification still rejects some records and the export
        # has a hard byte cap, so collect 20% more than the target of what
        # can actually be exported (unknown licenses cannot, by default)
        exportable = (self.counters_local.get("exportable_bytes", 0)
                      + self.state.get_counter("exportable_bytes"))
        if exportable >= int(self.plan.target_bytes * 1.2):
            reasons.append("cleaned_target_reached")
        if stage_bytes(self.workdir, Stage.RAW) >= self.cfg.max_raw_bytes:
            reasons.append("max_raw_bytes")
        total_records = (self.counters_local.get("cleaned_records", 0)
                         + self.state.get_counter("cleaned_records"))
        if total_records >= self.cfg.collect.max_records:
            reasons.append("max_records")
        if reasons:
            self._budget_hit = True
            self.provider_stop.set()
            log.info("collection budget reached (%s)", ", ".join(reasons))
            self.state.log_event("INFO", f"budget reached: {reasons}")
            return True
        return False

    async def _provider_task(self, plan, ctx: DiscoveryContext,
                             queue: Any) -> None:
        name = plan.name
        try:
            provider = get_provider(name)
        except KeyError as exc:
            self._note_error(str(exc))
            self._provider_results[name] = "unknown"
            await queue.put(None)
            return
        ctx.provider_options = dict(plan.options)
        try:
            produced = 0
            async for item in provider.discover(ctx):
                await queue.put(item)
                produced += 1
                self._bump("discovered")
            self._provider_results[name] = f"ok:{produced}"
            self.metrics.set_provider(name, "ok", produced=produced)
            self.state.set_provider_state(name, {"produced": produced},
                                          done=True)
            log.info("provider %s finished (%d items)", name, produced)
        except asyncio.CancelledError:
            # cancelled either by budget stop (normal end of collection) or
            # by a user pause — label it accurately in the manifest
            label = ("stopped_by_budget" if self._budget_hit
                     else "stopped_by_user")
            self._provider_results.setdefault(name, label)
            raise
        except Exception as exc:  # noqa: BLE001
            self._provider_results[name] = f"error:{type(exc).__name__}"
            self.metrics.set_provider(name, f"error:{type(exc).__name__}",
                                      detail=str(exc)[:200])
            self._note_error(f"provider:{name}:{type(exc).__name__}:{exc}")
            log.warning("provider %s failed: %s", name, exc)
            with contextlib.suppress(Exception):
                self.state.set_provider_state(
                    name, {"error": str(exc)[:300]}, done=False)
        finally:
            with contextlib.suppress(Exception):
                await queue.put(None)

    # -------------------------------------------------------- item handling
    async def _consume_item(self, item: RawItem) -> None:
        if not item.body:
            return
        if (item.url in self._pending_urls
                or self.state.url_processed(item.url)):
            self._bump("skipped_resume")
            # an arrival that is skipped still entered the ledger (byte
            # counters are NOT double-counted)
            self.metrics.stage_in("collect")
            self.metrics.stage_skip("collect")
            return
        self.metrics.stage_in("collect", bytes_=len(item.body))
        raw_bytes = len(item.body)
        self.progress.add_bytes("raw_bytes", raw_bytes)
        self._bump("raw_bytes", raw_bytes)
        self._bump("pages" if "html" in (item.content_type or "")
                   else "payloads")

        done = (item.url, str(item.meta.get("frontier_url") or ""))
        raw_rec = Record(
            text=item.body.decode("utf-8", "replace"),
            source_url=item.url,
            source_provider=item.provider,
            source_host=_host(item.url),
            source_id=str(item.meta.get("source_id", "")),
            license=str(item.meta.get("license", ""))[:200],
            # full SPDX normalization happens at extraction time
            content_bytes=raw_bytes,
            http_status=int(item.meta.get("status", 200) or 200),
            title=str(item.meta.get("title", ""))[:500],
            extraction={"content_type": item.content_type,
                        "provider_meta": _trim_meta(item.meta)},
        ).finalize()
        self._raw_writer.write_record(raw_rec)

        # chunk oversized docs below the cleaning 'too_long' threshold
        chunk_limit = max(10_000, int(self.cfg.quality.max_text_chars * 0.9))
        records = await asyncio.to_thread(extract_records_from_raw, item,
                                          self.plan.topic_label or
                                          self.plan.topic, chunk_limit)
        if not records:
            self._bump("extract_empty")
            self.metrics.stage_reject("collect")
            self._commit_items([done])          # nothing left to lose
            return
        for rec in records:
            # never the raw provider string: unrecognised means unknown (the
            # original is kept as evidence in the provider metadata)
            if not rec.license and item.meta.get("license"):
                rec.license = normalize_license(str(item.meta["license"]))
            if not rec.title and item.meta.get("title"):
                rec.title = str(item.meta["title"])[:500]
            self._extracted_writer.write_record(rec)
            self.progress.add_bytes("extracted_bytes",
                                    len(rec.text.encode("utf-8")))
        self._bump("extracted_records", len(records))
        # ledger: accept counts the consumed ITEM (parent); the 1 -> N
        # extracted-record expansion is a documented transformation
        self.metrics.stage_accept("collect", records=1)
        if len(records) > 1:
            self.metrics.note_once(
                "collect", "extract_expansion: 1 item -> N extracted records "
                "(counted via extracted_records metric)")

        self._clean_batch.extend(records)
        self._pending_items.append(done)
        self._pending_urls.add(item.url)
        if len(self._clean_batch) >= self.cfg.collect.batch_size:
            await self._flush_clean_batch()

    def _commit_items(self, items: list[tuple[str, str]]) -> None:
        """Mark (url, frontier_url) pairs as fully processed.

        * ``processed``  - orchestrator-level idempotency (API + web items)
        * ``frontier_url`` completion - deferred crawl handshake, so a URL
          fetched but not yet committed is re-queued on resume
        """
        self.state.commit_items([url for url, _ in items],
                                [f for _, f in items if f])

    async def _flush_clean_batch(self, force: bool = False) -> None:
        shutting_down = (force or self.signal_stop.is_set()
                         or self.provider_stop.is_set() or self._budget_hit)
        if not self._clean_batch:
            return
        if len(self._clean_batch) < self.cfg.collect.batch_size \
                and not shutting_down:
            return
        batch, self._clean_batch = self._clean_batch, []
        items, self._pending_items = self._pending_items, []
        try:
            await self._clean_and_store(batch)
            # order matters: records on disk, then the dedup entries that
            # describe them, then "done".  A crash before the last step only
            # means these items are processed again.
            self._cleaned_writer.sync()
            self._rejected_writer.sync()
            self._pipeline.index.commit()
            self._commit_items(items)
        except BaseException:
            self._pipeline.index.rollback()
            raise
        finally:
            self._pending_urls.difference_update(url for url, _ in items)

    async def _clean_and_store(self, batch: list[Record]) -> None:
        result = await asyncio.to_thread(self._pipeline.process, batch)
        # CleanPipeline.process committed the buffered dedup writes; a second
        # commit here is a cheap no-op that guards batches flushed by any
        # other caller.
        self._pipeline.index.commit()
        self._write_clean_result(result, n_in=len(batch))

    def _write_clean_result(self, result: CleanResult, n_in: int) -> None:
        """Stage-writer + metrics side of a finished cleaning batch.

        ``n_in`` is the number of parent records consumed for this batch
        (1 parent -> N typed children is a documented transformation, so the
        ledger counts accepted parents, not emitted children).
        """
        batch = result.kept  # kept children of this batch
        self.metrics.stage_in("clean", records=n_in)
        for rec in batch:
            text_bytes = len(rec.text.encode("utf-8"))
            written = self._cleaned_writer.write_record(rec)
            if rec.license or not self.policy.require_known_license:
                self._bump("exportable_bytes", written)
            self.progress.add_bytes("cleaned_bytes", text_bytes)
            self._bump("cleaned_records")
            self._bump("cleaned_bytes", text_bytes)
        # accepted counts *consumed parent records* (the documented
        # transformation: 1 parent -> N typed children) so the ledger
        # invariant in == accepted + rejected + quarantined holds exactly
        kept = result.stats.get("kept", len(batch))
        self.metrics.stage_accept(
            "clean", records=kept,
            bytes_=sum(len(r.text.encode("utf-8")) for r in batch))
        if any(k.startswith("typed:") for k in result.stats):
            n_children = sum(v for k, v in result.stats.items()
                             if k.startswith("typed:"))
            self.metrics.bump("structured_children", n_children)
            self.metrics.note_once(
                "clean", "children_expansion: 1 parent -> N typed children")
        self._verifier.index_facts(result.kept)
        for rec in [r for r, _reasons in result.rejected] + result.dropped:

            rec.text = rec.text[:2000]   # bounded reject log (disk safety)
            self._rejected_writer.write_record(rec)
        self.metrics.stage_reject("clean", records=len(result.rejected))
        for key, val in result.stats.items():
            self._bump(key if key.startswith("clean_") else f"clean_{key}", val)
            self.metrics.bump(f"clean_{key}" if not key.startswith("clean_")
                              else key, val)

    async def _flush_clean_batch_local(self) -> None:
        with contextlib.suppress(Exception):
            await self._flush_clean_batch(force=True)

    def _close_writers(self) -> None:
        for w in (self._raw_writer, self._extracted_writer,
                  self._cleaned_writer, self._verified_writer,
                  self._rejected_writer):
            if w:
                with contextlib.suppress(Exception):
                    w.close()

    # ------------------------------------------------------- verify phase
    async def _verify_phase(self) -> None:
        self.state.set_phase("verifying")
        verified_d = stage_dir(self.workdir, Stage.VERIFIED)
        done: set[str] = set()
        if verified_d.exists():
            done = await asyncio.to_thread(self._kept_verified_ids)
            if not done:
                shutil.rmtree(verified_d, ignore_errors=True)
        self._verified_writer = StageWriter(verified_d, self.cfg.shard_bytes)
        if self._verifier is None:
            self._verifier = Verifier(self.cfg.quality,
                                      self.workdir / "verification.sqlite")
        verifier = self._verifier

        if not stage_dir(self.workdir, Stage.CLEANED).exists():
            log.warning("no cleaned stage found; nothing to verify")
            return

        if self._corroboration_empty(verifier):
            log.info("building corroboration index from cleaned stage")

            def _reindex() -> None:
                n = 0
                for rec in iter_stage_records(self.workdir, Stage.CLEANED):
                    verifier.index_facts([rec])
                    n += 1
                    if n % 5000 == 0:
                        log.info("indexed %d records for cross-checking", n)
            await asyncio.to_thread(_reindex)

        def _run_verify() -> int:
            count = 0
            batch: list[Record] = []
            # a batch replayed after a crash is in the cleaned stage twice
            seen_ids: set[str] = set(done)
            for rec in iter_stage_records(self.workdir, Stage.CLEANED):
                if rec.id in seen_ids:
                    continue
                seen_ids.add(rec.id)
                batch.append(rec)
                if len(batch) >= self.cfg.collect.batch_size:
                    count += self._verify_write_batch(batch, verifier)
                    batch = []
            if batch:
                count += self._verify_write_batch(batch, verifier)
            return count

        count = await asyncio.to_thread(_run_verify)
        self._verified_writer.close()
        log.info("verification finished: %d records", count)

    def _kept_verified_ids(self) -> set[str]:
        """Ids of verified records to keep, empty to re-verify everything.

        After retention removed the cleaned stage (or part of it), the
        verified records are the only copy of the earlier work: keep them and
        verify just the newly cleaned ones.
        """
        verified = {r.id for r in iter_stage_records(
            self.workdir, Stage.VERIFIED, include_text=False)}
        cleaned = {r.id for r in iter_stage_records(
            self.workdir, Stage.CLEANED, include_text=False)}
        return verified if verified - cleaned else set()

    @staticmethod
    def _corroboration_empty(verifier: Verifier) -> bool:
        try:
            row = verifier._conn.execute(
                "SELECT COUNT(*) FROM facts").fetchone()
            return not row or row[0] == 0
        except Exception:  # noqa: BLE001
            return True

    def _verify_write_batch(self, batch: list[Record],
                            verifier: Verifier) -> int:
        n = 0
        self.metrics.stage_in("verify", records=len(batch))
        for rec in batch:
            verifier.verify_one(rec)
            self._verified_writer.write_record(rec)
            self.progress.add_bytes("verified_bytes",
                                    len(rec.text.encode("utf-8")))
            self.metrics.set_verdict(rec.verdict)
            n += 1
        self.metrics.stage_accept("verify", records=n)
        self._bump("verified_records", n)
        return n

    # ------------------------------------------------------- export phase
    async def _export_phase(self) -> dict[str, Any]:
        """Write the final dataset.

        Everything is built in a staging directory and swapped into place
        only when complete, so a crash never leaves a partial export and never
        destroys the previous one.
        """
        self.state.set_phase(Phase.EXPORTING)
        assert self.plan is not None
        cfg = self.cfg
        export_root = self.workdir / "export"
        out_dir = export_root / self.plan.dataset_name
        staging_root = self.workdir / ".export-staging"
        shutil.rmtree(staging_root, ignore_errors=True)
        staging = staging_root / self.plan.dataset_name
        staging.mkdir(parents=True, exist_ok=True)

        formats = list(self.plan.export_formats)
        adapter = cfg.export.adapter_format
        writers = [make_writer(f, staging, "data", cfg.shard_bytes,
                               adapter=adapter) for f in formats]
        # v0.6: the provenance sidecar (source.jsonl) — one row per exported
        # record, never counted against the dataset byte budget
        source_writer = SourceJsonlWriter(staging, cfg.shard_bytes)
        hf_splits = (SplitWriter(staging / "hf" / "data")
                     if cfg.export.hf_compatible else None)

        policy = self.policy
        include_unverified = cfg.export.include_unverified
        include_uncertain = cfg.export.include_uncertain
        export_stage = Stage.VERIFIED
        if not stage_dir(self.workdir, export_stage).exists():
            export_stage = Stage.CLEANED

        def _admit(rec: Record) -> list[str]:
            # legacy escape hatches (back-compat)
            if rec.verdict == "INVALID" and not include_unverified:
                return ["verdict_invalid"]
            if rec.verdict == "UNCERTAIN" and not include_uncertain:
                return ["verdict_uncertain"]
            # policy gate (single acceptance authority)
            return admission_check(rec, policy)[1]

        # ---- hard export byte budget (v0.4): target_size means FINAL bytes
        # of the primary format.  allow_overshoot exports everything.
        export_budget = max(1, int(self.plan.target_bytes))
        budget = None if cfg.export.allow_overshoot else export_budget

        outcome = await asyncio.to_thread(
            export_dataset,
            lambda: iter_stage_records(self.workdir, export_stage), writers,
            admit=_admit, budget=budget, adapter=adapter,
            split_ratios=cfg.export.split_ratios,
            split_seed=cfg.export.split_seed, split_writer=hf_splits,
            source_writer=source_writer, split_ids=self._split_ids,
            group_map=self._split_groups)
        export_files: dict[str, list] = {}
        for fmt, w in zip(formats, writers):
            export_files[fmt] = await asyncio.to_thread(w.close)
        source_files = await asyncio.to_thread(source_writer.close)
        if hf_splits is not None:
            hf_splits.close()

        n_exported = outcome.exported
        quarantine_reasons = {reason: entry["count"] for reason, entry
                              in outcome.reasons.to_dict().items()}
        self.metrics.stage_in("export", records=outcome.considered)
        self.metrics.stage_accept("export", records=n_exported)
        self.metrics.stage_quarantine("export", records=outcome.quarantined)
        for reason, count in quarantine_reasons.items():
            self.metrics.bump(f"quarantine:{reason}", count)
        self._export_budget_skipped = outcome.budget_skipped
        self._export_budget_exhausted = outcome.budget_skipped > 0

        verification_summary: dict[str, Any] = {}
        if self._verifier is not None:
            verification_summary = self._verifier.summary.to_dict()

        counters = self._counters()
        cleaning_stats = {(k.removeprefix("clean_")): v
                          for k, v in counters.items()
                          if k.startswith("clean_")}
        cleaning_stats["rejected_records"] = counters.get(
            "rejected_records", counters.get("clean_rejected", 0))

        stage_stats_data = stage_stats(self.workdir)
        stage_stats_data["target_bytes"] = self.plan.target_bytes

        # Target accounting uses the PRIMARY format only (formats[0]) so
        # multi-format exports don't double-count the same records.
        primary_fmt = formats[0] if formats else "jsonl"
        primary_bytes = sum(f.get("bytes", 0)
                            for f in export_files.get(primary_fmt, []))
        exported_bytes = sum(f.get("bytes", 0)
                             for files in export_files.values()
                             for f in files)
        tolerance = cfg.export.target_tolerance
        reached = target_reached(primary_bytes, self.plan.target_bytes,
                                 tolerance)

        # ---- authoritative reconciliation against the real files
        reconciliation = await asyncio.to_thread(
            self.metrics.reconcile_export, staging, n_exported)
        if "jsonl" not in formats:
            reconciliation = {"ledger_records": n_exported, "matches": None,
                              "note": "not recounted: no jsonl output"}
            self.metrics.reconcile = reconciliation
        # ---- provenance reconciliation: dataset ids <-> source.jsonl ids
        provenance = await asyncio.to_thread(reconcile_provenance, staging)
        self.metrics.invariant_violations = self.metrics.check_invariants()
        await asyncio.to_thread(self.metrics.write_json,
                                staging / "metrics.json")

        distributions = outcome.distributions()
        manifest = build_manifest(
            dataset_name=self.plan.dataset_name,
            topic=self.plan.topic_label or self.plan.topic,
            dataset_type=self.plan.dataset_type,
            target_size=self.plan.target_size,
            target_tolerance=tolerance,
            stage_stats=stage_stats_data,
            record_counts={"exported": n_exported,
                           "quarantined": outcome.quarantined,
                           "by_type": dict(outcome.record_types)},
            verification=verification_summary,
            cleaning_stats=cleaning_stats,
            sources=dict(outcome.providers),
            export_files=export_files,
            licenses=dict(outcome.licenses),
            splits=dict(outcome.splits),
            source_files=source_files,
            provenance=provenance,
            extra={
                "run_id": self.run_id,
                "engine_version": self.engine_version,
                "engine_commit": self.git_commit,
                "instruction": self.instruction,
                "keywords": self.plan.keywords,
                "subtopics": self.plan.subtopics,
                "subtopic_budgets": getattr(self.plan,
                                            "subtopic_budgets", {}),
                "record_types_requested": getattr(self.plan,
                                                  "record_types", []),
                "difficulty_requested": getattr(self.plan,
                                                "difficulty", ""),
                "region": self.plan.region,
                "languages": self.plan.languages,
                "provider_results": dict(self._provider_results),
                "provider_report": provider_report(self._provider_results,
                                                   outcome.providers),
                "counters": counters,
                "errors": self.errors[:50],
                "target_reached": reached,
                "target_tolerance": tolerance,
                "license_policy": ("include_unknown"
                                   if cfg.export.include_unknown_license
                                   else "known_licenses_only"),
                "distributions": distributions,
                "resources": self.monitor.snapshot(),
                "hardware": getattr(self, "hardware_profile",
                                    {}).to_dict() if getattr(
                    self, "hardware_profile", None) else {},
                "quality_policy": policy.to_dict(),
                "metrics": self.metrics.to_dict(),
                "reconciliation": reconciliation,
                "quarantine_reasons": quarantine_reasons,
                "cache": self.cache.stats(),
                "coverage": self._coverage_report(
                    dict(outcome.record_types), dict(outcome.providers)),
                "shortfall": self._shortfall_report(primary_bytes,
                                                    quarantine_reasons),
                "budget_exhausted": self._export_budget_exhausted,
                "export_budget_bytes": export_budget,
                "budget_skipped_records": outcome.budget_skipped,
            },
        )
        report_data = await asyncio.to_thread(
            self._quarantine_report, outcome, cleaning_stats)
        (staging / "quarantine_report.json").write_text(
            json.dumps(report_data, ensure_ascii=False, indent=2),
            encoding="utf-8")
        write_attributions(staging / "ATTRIBUTIONS.tsv", outcome.attributions)
        if hf_splits is not None:
            write_hf_layout(staging / "hf",
                            {**manifest, "languages": {
                                k: v for k, v in outcome.languages.items()
                                if k != "unknown"}},
                            hf_splits, outcome.attributions, adapter)

        # ---- v0.6 export layout: splits.json, dataset card, quarantine
        await asyncio.to_thread(self._write_export_extras, staging, outcome,
                                report_data, provenance)

        # ---- finalize: point the manifest at the final paths, then swap
        def _final(path: str) -> str:
            return str(export_root / Path(path).relative_to(staging_root))

        for files in manifest["files"].values():
            for entry in files:
                entry["path"] = _final(entry["path"])
        for entry in manifest.get("source_files", []):
            entry["path"] = _final(entry["path"])
        manifest["file_checksums_sha256"] = {
            _final(path): digest
            for path, digest in manifest["file_checksums_sha256"].items()}
        manifest["source_checksums_sha256"] = {
            _final(path): digest
            for path, digest in manifest.get("source_checksums_sha256",
                                             {}).items()}
        write_manifest(manifest, staging)
        self._publish_export(staging_root, export_root)

        # ---- complete effective config sidecar (reproducibility)
        try:
            cfg_path = self.cfg.workdir_path / "effective_config.json"
            effective = {
                "run_id": self.run_id,
                "engine_version": self.engine_version,
                "engine_commit": self.git_commit,
                "created_at": now_iso(),
                "instruction": self.instruction,
                "config": self.cfg.to_dict(),
                "plan": self.plan.to_dict() if hasattr(self.plan,
                                                      "to_dict") else {},
                "structured_plan": (self.plan.structured()
                                    if hasattr(self.plan, "structured")
                                    else {}),
            }
            atomic_write_json(cfg_path, effective)
        except (OSError, TypeError) as exc:
            self.state.log_event("WARN",
                                 f"effective config not saved: {exc}")

        report = {
            "dataset_name": self.plan.dataset_name,
            "export_dir": str(out_dir),
            "records_exported": n_exported,
            "records_quarantined": outcome.quarantined,
            "export_budget_bytes": export_budget,
            "budget_exhausted": self._export_budget_exhausted,
            "budget_skipped_records": outcome.budget_skipped,
            "exported_bytes": primary_bytes,
            "exported_human": human_size(primary_bytes),
            "exported_bytes_all_formats": exported_bytes,
            "primary_format": primary_fmt,
            "target_size": self.plan.target_size,
            "target_reached": reached,
            "splits": dict(outcome.splits),
            "quality_profile": policy.name,
            "reconciled": reconciliation.get("matches", False),
            "manifest": str(out_dir / "manifest.json"),
        }
        excluded = quarantine_reasons.get("license_unknown", 0)
        if excluded:
            report["license_note"] = (
                f"{excluded} records with unknown or unrecognised licenses "
                "were quarantined; --include-unknown-license keeps them for "
                "internal use (marked redistributable=false)")
            log.warning("%s", report["license_note"])
        log.info("export complete: %d records, %s (target %s, reached=%s, "
                 "quarantined=%d, reconciled=%s)",
                 n_exported, report["exported_human"],
                 self.plan.target_size, reached,
                 outcome.quarantined, report["reconciled"])
        await asyncio.to_thread(self._apply_retention)
        return report

    def _publish_export(self, staging_root: Path, export_root: Path) -> None:
        """Atomically replace the previous export with the finished one."""
        previous = self.workdir / ".export-previous"
        shutil.rmtree(previous, ignore_errors=True)
        if export_root.exists():
            os.replace(export_root, previous)
        os.replace(staging_root, export_root)
        shutil.rmtree(previous, ignore_errors=True)

    def _write_export_extras(self, staging: Path, outcome: ExportOutcome,
                             quarantine_report: dict[str, Any],
                             provenance: dict[str, Any]) -> None:
        """Write the v0.6 export-layout side files (mission §2 layout).

        * ``splits.json``   - counts + per-record train/validation/test ids
        * ``README.md``     - dataset card (what the fields mean, limitations)
        * ``quarantine.jsonl`` - rejected/uncertain records with reason codes
        * ``report.md``     - the run's markdown quality report
        All writes go through the atomic helper.
        """

        counts = {s: len(ids) for s, ids in self._split_ids.items()}
        # per-record group keys let `splits_audit` prove leak-freedom from the
        # published files rather than from a promise about the splitter
        rows = [{"id": rid, "split": split,
                 "group_key": self._split_groups.get(rid, rid)}
                for split, ids in self._split_ids.items() for rid in ids]
        from ..export.splits import split_leakage
        leak = split_leakage(rows)
        atomic_write_json(staging / "splits.json", {
            "ratios": self.cfg.export.split_ratios,
            "seed": self.cfg.export.split_seed,
            "grouping": ("curated=per document; named source=project; "
                         "otherwise registrable domain"),
            "counts": counts or {"train": outcome.exported},
            "record_ids": {s: ids for s, ids in self._split_ids.items()},
            "records": rows,
            "leakage": {"leak_free": leak["leak_free"],
                        "groups": leak["groups"],
                        "leaked_group_count": leak["leaked_group_count"],
                        "leaked_groups": dict(
                            list(leak["leaked_groups"].items())[:20])},
        })
        atomic_write_text(staging / "README.md", _dataset_card(
            self.plan, outcome, counts, provenance))
        # quarantine: every considered-but-not-exported record with its
        # reason codes — cleaning-stage rejections (rejected store) AND
        # export-stage admissions (license policy, verdict flags, budget),
        # so nothing is silently discarded. Compact rows; full records stay
        # in the workdir stores for audit/revalidation.
        if outcome.quarantined:
            with open(staging / "quarantine.jsonl", "w",
                      encoding="utf-8", newline="") as fh:
                for rec in iter_stage_records(self.workdir, "rejected"):
                    reasons = (rec.checks.get("reject_reasons")
                               or rec.verdict_reasons or ["unknown_reason"])
                    fh.write(json.dumps({
                        "id": rec.id,
                        "record_type": rec.record_type,
                        "topic": rec.topic[:120],
                        "verdict": rec.verdict,
                        "reason_codes": reasons,
                        "origin": rec.origin,
                    }, ensure_ascii=False) + "\n")
                for row in outcome.quarantined_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        # the run report alongside the dataset
        try:
            from ..report.progress import build_report_markdown
            md = build_report_markdown(self.workdir)
            if md:
                atomic_write_text(staging / "report.md", md)
        except (OSError, ValueError) as exc:
            log.warning("report.md not written: %s", exc)
        _ = quarantine_report  # counts already in manifest.quarantine_reasons

    def _quarantine_report(self, outcome: ExportOutcome,
                           cleaning_stats: dict[str, int]) -> dict[str, Any]:
        """Reasons and samples for everything that did not reach the export."""
        samples = ReasonReport()
        seen: set[str] = set()
        for rec in iter_stage_records(self.workdir, "rejected"):
            if rec.id not in seen:      # replayed after a crash
                seen.add(rec.id)
                for reason in (rec.checks.get("reject_reasons")
                               or rec.verdict_reasons):
                    samples.add(reason, rec)
        cleaning = samples.to_dict()
        # counts come from the persisted counters: they survive resumes and
        # retention, which the reject log does not
        for key, count in cleaning_stats.items():
            if key.startswith("reject:"):
                cleaning.setdefault(key[7:], {"samples": []})["count"] = count
        return {
            "export": outcome.reasons.to_dict(),
            "cleaning": cleaning,
            "dropped_sections": {
                key.split(":", 1)[1]: count
                for key, count in cleaning_stats.items()
                if key.startswith("section_dropped:")},
        }

    def _coverage_report(self, record_types: dict[str, int],
                         providers: dict[str, int]) -> dict[str, Any]:
        """Per-subtopic coverage vs the planned budget (gap detection).

        Record subtopic labels are content-derived, so they are matched to
        the planned taxonomy by token overlap; unmatched records are counted
        under ``unmapped_records`` rather than hidden.
        """
        budgets = getattr(self.plan, "subtopic_budgets", {}) or {}
        planned = list(getattr(self.plan, "subtopics", []))
        sub_counts = self._subtopic_counts()
        planned_counts = {s: 0 for s in planned}
        unmapped = 0
        for label, n in sub_counts.items():
            match = self._match_planned(label, planned)
            if match:
                planned_counts[match] += n
            else:
                unmapped += n
        uncovered = [s for s in planned if planned_counts[s] == 0]
        over = {s: planned_counts[s] for s in planned
                if budgets.get(s) and planned_counts[s] > budgets[s]}
        return {
            "planned_subtopics": planned,
            "records_by_subtopic": sub_counts,
            "planned_coverage": planned_counts,
            "subtopic_budgets": budgets,
            "uncovered_subtopics": uncovered,
            "over_budget_subtopics": over,
            "unmapped_records": unmapped,
            "providers": providers,
        }

    @staticmethod
    def _match_planned(label: str, planned: list[str]) -> str:
        """Map a content-derived subtopic label to the nearest planned one.

        Token overlap (>= 50% of the planned subtopic's tokens matched);
        returns '' when nothing matches honestly.
        """
        tokens = set(re.findall(r"[a-z0-9]+", label.lower()))
        if not tokens:
            return ""
        best, best_score = "", 0.0
        for p in planned:
            ptoks = set(re.findall(r"[a-z0-9]+", p.lower()))
            if not ptoks:
                continue
            overlap = len(tokens & ptoks) / len(ptoks)
            if overlap > best_score:
                best, best_score = p, overlap
        return best if best_score >= 0.5 else ""

    def _subtopic_counts(self) -> dict[str, int]:
        """Count verified-stage records per subtopic (bounded scan)."""
        counts: dict[str, int] = {}
        try:
            for rec in iter_stage_records(self.workdir, Stage.VERIFIED):
                key = (rec.subtopic or rec.topic or "general")[:60]
                counts[key] = counts.get(key, 0) + 1
        except Exception:  # noqa: BLE001 - reporting must never fail a run
            pass
        return counts

    def _shortfall_report(self, achieved_bytes: int,
                          quarantine: dict[str, int] | None = None
                          ) -> dict[str, Any]:
        """Honest accounting when the target was not reached."""
        target = self.plan.target_bytes
        tolerance = self.cfg.export.target_tolerance
        if target_reached(achieved_bytes, target, tolerance):
            return {"target_met": True, "tolerance": tolerance,
                    "skipped_records": self._export_budget_skipped}
        gap = target - achieved_bytes
        reasons: list[str] = []
        if self._export_budget_skipped:
            reasons.append("records_larger_than_remaining_budget")
        if (quarantine or {}).get("license_unknown"):
            reasons.append("unknown_licenses_excluded")
        if any(v.startswith("error") for v in self._provider_results.values()):
            reasons.append("provider_errors")
        if any(v == "stopped_by_budget" for v in self._provider_results.values()):
            reasons.append("collection_budget_hit")
        if self.metrics.counters.get("clean_rejected", 0) > \
                self.metrics.counters.get("cleaned_records", 1):
            reasons.append("high_quality_rejection_rate")
        if any(v.startswith("network") or v.startswith("error:HTTP")
               for v in self._provider_results.values()):
            reasons.append("network_or_api_limits")
        if not reasons:
            reasons.append("source_exhaustion_for_topic")
        suggestions = {
            "provider_errors": "retry with --provider allowlist or check "
                               "network reachability of failing providers",
            "collection_budget_hit": "raise collect.max_raw_bytes or "
                                     "max_records if disk allows",
            "high_quality_rejection_rate": "broaden the topic wording or "
                                           "add more providers",
            "network_or_api_limits": "configure API tokens (GITHUB_TOKEN) "
                                     "or lower per_host_rps pressure",
            "records_larger_than_remaining_budget":
                "raise the target size or lower quality.chunk_max_chars",
            "unknown_licenses_excluded":
                "add providers with licensed sources, or set "
                "export.include_unknown_license for internal use",
            "source_exhaustion_for_topic": "add providers, widen the topic, "
                                           "or reduce the target size",
        }
        return {
            "target_met": False,
            "target_bytes": target,
            "achieved_bytes": achieved_bytes,
            "gap_bytes": gap,
            "gap_human": human_size(gap),
            "reasons": reasons,
            "suggested_next_steps": [suggestions[r] for r in reasons
                                     if r in suggestions],
        }

    def _apply_retention(self) -> None:
        """Delete intermediate stages per the retention policy.

        Runs only after a successful export.  The verified stage and export
        directory are always kept; raw + intermediates follow config flags.
        """
        from ..records import Stage as _Stage
        keep_raw = self.cfg.retention.keep_raw
        keep_inter = self.cfg.retention.keep_intermediate
        if not keep_raw:
            _rm_stage(self.workdir, _Stage.RAW)
        if not keep_inter:
            _rm_stage(self.workdir, _Stage.EXTRACTED)
            _rm_stage(self.workdir, _Stage.CLEANED)
            _rm_stage(self.workdir, self.workdir / "stages" / "rejected")

    # ---------------------------------------------------------------- misc
    def _stage_summary(self) -> dict[str, int]:
        return {s.value: stage_bytes(self.workdir, s) for s in Stage}

    async def close(self) -> None:
        vs = getattr(getattr(self, "fetcher", None), "validator_store", None)
        if vs is not None:
            try:
                vs.flush()
            except Exception:  # noqa: BLE001 - flush must never fail a run
                pass
        self.monitor.stop()
        with contextlib.suppress(Exception):
            self.state.close()


def _git_commit() -> str:
    """Best-effort engine commit id ("" when unavailable, never guessed)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).parent)
        if out.returncode == 0:
            return (out.stdout or "").strip()[:12]
    except Exception:  # noqa: BLE001 - version metadata is best-effort
        pass
    return ""


def _rm_stage(workdir: Path, stage: Any) -> None:
    """Remove a stage directory if it exists (retention cleanup)."""
    d = stage if isinstance(stage, Path) else stage_dir(workdir, stage)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        log.info("retention: removed stage %s", d)


def _host(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1).lower() if m else ""


def _trim_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in list(meta.items())[:20]:
        s = str(v)
        out[k] = s[:300]
    return out


def _dataset_card(plan: Plan, outcome: ExportOutcome,
                  split_counts: dict[str, int],
                  provenance: dict[str, Any]) -> str:
    """The dataset card written to README.md inside every export (v0.6)."""
    prov = provenance or {}
    sep = "OK" if prov.get("separation_ok") else "CHECK manifest.provenance"
    types = ", ".join(f"{k}: {v}" for k, v in
                      outcome.record_types.most_common(8)) or "-"
    verdicts = ", ".join(f"{k}: {v}" for k, v in
                         outcome.verdicts.most_common(6)) or "-"
    licenses = ", ".join(f"{k}: {v}" for k, v in
                         outcome.licenses.most_common(8)) or "unknown"
    langs = ", ".join(f"{k}: {v}" for k, v in
                      outcome.languages.most_common(8)) or "-"
    subs = plan.subtopics or []
    lines = [
        f"# {plan.dataset_name}",
        "",
        f"**Topic:** {plan.topic_label or plan.topic}  ",
        f"**Dataset type:** {plan.dataset_type}  ",
        f"**Programming language:** {plan.language or 'n/a'}  ",
        f"**Region:** {plan.region or 'n/a'}  ",
        f"**Natural-language scope:** {plan.languages or 'any'}  ",
        f"**Difficulty:** {plan.difficulty or 'unrestricted'}  ",
        f"**Purpose:** {plan.purpose or 'n/a'}",
        "",
        "Collected, cleaned, deduplicated and evaluated by DATA FACTORY.",
        "",
        "## Layout",
        "",
        "| file | contents |",
        "|---|---|",
        "| `data-*.jsonl` | **clean training rows only** (id + content + "
        "task labels) — no source URLs, licenses or quality metadata |",
        "| `source.jsonl` | provenance for every dataset record, keyed by "
        "the same stable `id` (provider, URL, license, retrieval, verdict "
        "evidence) |",
        "| `splits.json` | per-record train/validation/test assignment |",
        "| `quarantine.jsonl` | rejected/uncertain records with reason "
        "codes |",
        "| `manifest.json` | counts, checksums, reconciliation |",
        "| `report.md` | quality and execution report |",
        "| `ATTRIBUTIONS.tsv` | per-source URL + license + record count |",
        "",
        f"Provenance reconciliation: **{sep}** "
        f"({prov.get('dataset_records', 0)} dataset records, "
        f"{prov.get('source_records', 0)} provenance rows, "
        f"{prov.get('missing_provenance_count', 0)} missing, "
        f"{prov.get('orphan_source_count', 0)} orphan)",
        "",
        "## Contents",
        "",
        f"- records: {outcome.exported}",
        f"- splits: {split_counts or {'train': outcome.exported}}",
        f"- record types: {types}",
        f"- verdicts: {verdicts}",
        f"- licenses: {licenses}",
        f"- languages: {langs}",
        f"- subtopics planned: {len(subs)}"
        + (f" ({', '.join(subs[:6])}…)" if subs else ""),
        "",
        "## Schema",
        "",
        "Dataset rows (schema v3): `id`, `record_type`, `schema_version`, "
        "`text`, `title`, `prompt`, `content`, `fields`, `topic`, "
        "`subtopic`, `language`, `difficulty`, `region`, `content_type`, "
        "`origin`, `created_at`. `origin` is `synthetic` for generated "
        "records; everything else was collected from external sources and "
        "is traceable through `source.jsonl`.",
        "",
        "## Limitations",
        "",
        "- Quality verdicts are automated checks, not human review.",
        "- Licenses are normalized to SPDX where possible; records with "
        "unknown licenses are quarantined by default.",
        "- You are responsible for confirming your rights to use this "
        "material for your intended purpose.",
    ]
    return "\n".join(lines) + "\n"
