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
import re
import shutil
import signal
import time
from pathlib import Path
from typing import Any

from .. import runtime as rt
from ..clean import CleanPipeline
from ..collect.fetcher import AsyncFetcher
from ..config import Config
from ..discovery import (DiscoveryContext, RawItem, get_provider,
                         load_all_providers, topic_keywords)
from ..export.hf import write_hf_layout
from ..export.manifest import build_manifest, write_manifest
from ..export.policy import AcceptancePolicy
from ..export.writers import ProvenanceWriter, make_writer
from ..extract import extract_records_from_raw
from ..formats import convert_task_record, validate_task_record
from ..quality import Verifier
from ..records import Record, Stage
from ..storage import (DedupIndex, JobState, Phase, ProgressTracker,
                       ResourceMonitor, StageWriter, iter_stage_records,
                       stage_bytes, stage_dir, stage_stats)
from ..tuning import AdaptiveTuner, make_tuner
from ..util import file_sha256, human_size, now_iso
from .llm import LLMClient, build_llm
from .planner import Plan, apply_config_overrides, build_plan
from .tools import TOOL_SCHEMAS, ToolExecutor

log = logging.getLogger("datafactory.orchestrator")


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
        self._budget_hit = False
        self._provider_results: dict[str, str] = {}
        # runtime tuning (spec §2, §8)
        self.tuner: AdaptiveTuner | None = None
        self.accel = None
        self.workers = 1
        self.memory_budget_gb = 0.0
        self._clean_lock = asyncio.Lock()
        self._fetch_stats: dict[str, Any] = {}
        self._wall_start = 0.0
        self._cpu_start = 0.0
        load_all_providers()

    # ------------------------------------------------------------- helpers
    @property
    def stopped(self) -> bool:
        return self.signal_stop.is_set()

    def _bump(self, key: str, n: int = 1) -> None:
        self.counters_local[key] = self.counters_local.get(key, 0) + n

    def _flush_counters(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._counter_flushed < 2.0:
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

    # -------------------------------------------------------------- LLM plan
    async def _refine_plan_with_llm(self) -> None:
        if self.llm is None or self.plan is None:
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
                resp = await self.llm.chat(messages, tools=TOOL_SCHEMAS)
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
        except Exception as exc:  # noqa: BLE001 - LLM is optional refinement
            self._note_error(f"llm_refine_failed:{type(exc).__name__}")
            log.warning("LLM plan refinement failed (%s); using "
                        "deterministic plan", exc)

    def _agent_progress(self) -> dict[str, Any]:
        return {
            "phase": self.state.get_phase(),
            "counters": {**self.state.counters(), **self.counters_local},
            "stages_bytes": {s.value: stage_bytes(self.workdir, s)
                             for s in Stage},
            "frontier": self.state.frontier_counts(),
        }

    # ------------------------------------------------------------ main run
    async def run(self) -> dict[str, Any]:
        self._install_signals()
        self._wall_start = time.monotonic()
        self._cpu_start = time.process_time()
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
            self.plan = build_plan(self.instruction, self.cfg)
            await self._refine_plan_with_llm()
        assert self.plan is not None
        # operator config always wins over a persisted plan (resume support)
        apply_config_overrides(self.plan, self.cfg)

        # Resolve hardware reality once per run (spec §2): accel mode with
        # CPU fallback, worker count, memory budget — then log it honestly.
        self.accel = rt.resolve_accel(self.cfg.accel.mode)
        self.workers = rt.resolve_workers(self.cfg.resources.workers)
        self.memory_budget_gb = rt.resolve_memory_budget_gb(
            self.cfg.resources.memory_budget_gb)
        log.info("runtime: %s", json.dumps(
            rt.hw_report(self.accel, self.workers, self.memory_budget_gb),
            ensure_ascii=False))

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
        except Exception as exc:  # noqa: BLE001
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
            self._pipeline = CleanPipeline(
                cfg.quality, DedupIndex(self.workdir / "dedup.sqlite"),
                topic_keywords=topic_keywords(self.plan.topic,
                                              self.plan.dataset_type),
                min_relevance=cfg.quality.min_relevance)
        if self._verifier is None:
            self._verifier = Verifier(cfg.quality,
                                      self.workdir / "verification.sqlite")

        if not self.plan.providers:
            raise RuntimeError("plan contains no providers")

        # Adaptive concurrency tuner (spec §8): one shared observer for all
        # fetches; crawlers gate their in-flight work on its decisions.
        if cfg.crawl.adaptive_concurrency:
            max_c = cfg.crawl.max_concurrency or max(
                16, cfg.crawl.concurrency * 2)
            self.tuner = make_tuner(
                cfg.crawl.concurrency, max_c,
                window_seconds=cfg.crawl.tuner_window_seconds,
                latency_target=cfg.crawl.tuner_latency_target)
        else:
            self.tuner = None
        fetcher = AsyncFetcher(cfg.network, tuner=self.tuner)
        queue: asyncio.Queue[RawItem | None] = asyncio.Queue(
            maxsize=max(16, cfg.collect.queue_size))

        # each provider task receives its own DiscoveryContext (no shared
        # mutable provider_options between concurrent providers)
        tasks = [
            asyncio.create_task(
                self._provider_task(p, self._make_ctx(fetcher), queue))
            for p in self.plan.providers
        ]
        pressure_task = asyncio.create_task(self._pressure_loop())
        try:
            remaining = len(tasks)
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
                # Micro-batch: drain what is already queued and extract the
                # batch concurrently (spec §2 — batch small tasks, use all
                # cores instead of one serial to_thread call per item).
                micro = [item]
                while len(micro) < max(1, self.workers):
                    try:
                        nxt = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if nxt is None:
                        remaining -= 1
                        continue
                    micro.append(nxt)
                if self._check_budget():
                    break
                results = await asyncio.gather(
                    *(self._consume_item(it) for it in micro),
                    return_exceptions=True)
                for r in results:
                    if isinstance(r, Exception):
                        self._note_error(
                            f"consume:{type(r).__name__}:{r}")
                        log.warning("failed to process item: %s", r)
                self._flush_counters()
        finally:
            self.provider_stop.set()
            pressure_task.cancel()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(pressure_task, return_exceptions=True)
            await self._flush_clean_batch(force=True)
            self._close_writers()
            self._fetch_stats = dict(fetcher.stats)
            await fetcher.close()

    async def _pressure_loop(self) -> None:
        """Watch RSS against the memory budget; shrink concurrency when
        pressure rises (spec §2 — automatic worker-count downshift)."""
        if self.tuner is None or self.memory_budget_gb <= 0:
            return
        margin = getattr(self.cfg.resources, "memory_pressure_margin", 0.9)
        while True:
            await asyncio.sleep(10.0)
            try:
                if rt.under_memory_pressure(self.memory_budget_gb, margin):
                    d = self.tuner.on_memory_pressure()
                    if d is not None:
                        log.info("memory pressure: concurrency %d -> %d",
                                 d.old, d.new)
                        self.state.log_event(
                            "INFO", f"memory_pressure:{d.old}->{d.new}")
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - monitoring must not kill jobs
                log.debug("pressure check failed", exc_info=True)
        log.info("collection finished: %s", self._stage_summary())

    def _make_ctx(self, fetcher: AsyncFetcher) -> DiscoveryContext:
        assert self.plan is not None
        return DiscoveryContext(
            fetcher=fetcher, config=self.cfg, topic=self.plan.topic,
            dataset_type=self.plan.dataset_type,
            budget_bytes=self.plan.target_bytes * 3,
            stop_event=self.provider_stop,
            provider_options={}, state=self.state,
            counters=self.counters_local,
            tuner=self.tuner,
        )

    def _check_budget(self) -> bool:
        """True when collection should stop; sets provider_stop."""
        if self._budget_hit:
            return True
        reasons = []
        # Overshoot factor: stage files carry full record metadata while the
        # export schema is leaner (~3% smaller) and verification may drop a
        # little — collecting to 105% of target makes the *exported* primary
        # format land at/above the requested size without padding.
        budget_target = int(self.plan.target_bytes * 1.05)
        if stage_bytes(self.workdir, Stage.CLEANED) >= budget_target:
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
        if self.state.url_processed(item.url):
            self._bump("skipped_resume")
            return
        raw_bytes = len(item.body)
        self.progress.add_bytes("raw_bytes", raw_bytes)
        self._bump("raw_bytes", raw_bytes)
        self._bump("pages" if "html" in (item.content_type or "")
                   else "payloads")

        raw_rec = Record(
            text=item.body.decode("utf-8", "replace"),
            source_url=item.url,
            source_provider=item.provider,
            source_host=_host(item.url),
            source_id=str(item.meta.get("source_id", "")),
            license=str(item.meta.get("license", ""))[:200],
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
                                          self.plan.topic, chunk_limit)
        if not records:
            self._bump("extract_empty")
            self._mark_item_done(item)
            return
        for rec in records:
            if not rec.license and item.meta.get("license"):
                rec.license = str(item.meta["license"])[:200]
            if not rec.title and item.meta.get("title"):
                rec.title = str(item.meta["title"])[:500]
            self._extracted_writer.write_record(rec)
            self.progress.add_bytes("extracted_bytes",
                                    len(rec.text.encode("utf-8")))
        self._bump("extracted_records", len(records))
        self._mark_item_done(item)

        self._clean_batch.extend(records)
        if len(self._clean_batch) >= self.cfg.collect.batch_size:
            await self._flush_clean_batch()

    def _mark_item_done(self, item: RawItem) -> None:
        """Record that this URL has been fully converted to records.

        * ``processed``  - orchestrator-level idempotency (API + web items)
        * ``frontier_url`` completion - deferred crawl handshake so a crash
          between fetch and consume re-queues the URL on resume
        """
        frontier_url = str(item.meta.get("frontier_url") or "")
        if frontier_url:
            with contextlib.suppress(Exception):
                self.state.frontier_complete(frontier_url)
        self.state.mark_processed(item.url)

    async def _flush_clean_batch(self, force: bool = False) -> None:
        shutting_down = (force or self.signal_stop.is_set()
                         or self.provider_stop.is_set() or self._budget_hit)
        if not self._clean_batch:
            return
        # Lock: concurrent micro-batch consumers must not interleave the
        # batch swap / clean-process / write sequence.
        async with self._clean_lock:
            if not self._clean_batch:
                return
            if len(self._clean_batch) < self.cfg.collect.batch_size \
                    and not shutting_down:
                return
            batch, self._clean_batch = self._clean_batch, []
            result = await asyncio.to_thread(self._pipeline.process, batch)
            for rec in result.kept:
                text_bytes = len(rec.text.encode("utf-8"))
                self._cleaned_writer.write_record(rec)
                self.progress.add_bytes("cleaned_bytes", text_bytes)
                self._bump("cleaned_records")
                self._bump("cleaned_bytes", text_bytes)
            self._verifier.index_facts(result.kept)
            for rec, _reasons in result.rejected:
                rec.text = rec.text[:2000]   # bounded reject log (disk safety)
                self._rejected_writer.write_record(rec)
            for key, val in result.stats.items():
                self._bump(key if key.startswith("clean_")
                           else f"clean_{key}", val)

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
        if verified_d.exists():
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
            for rec in iter_stage_records(self.workdir, Stage.CLEANED):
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

    @staticmethod
    def _corroboration_empty(verifier: Verifier) -> bool:
        try:
            row = verifier._conn.execute(
                "SELECT COUNT(*) FROM corroboration").fetchone()
            return not row or row[0] == 0
        except Exception:  # noqa: BLE001
            return True

    def _verify_write_batch(self, batch: list[Record],
                            verifier: Verifier) -> int:
        n = 0
        for rec in batch:
            verifier.verify_one(rec)
            self._verified_writer.write_record(rec)
            self.progress.add_bytes("verified_bytes",
                                    len(rec.text.encode("utf-8")))
            n += 1
        self._bump("verified_records", n)
        return n

    # ------------------------------------------------------- export phase
    async def _export_phase(self) -> dict[str, Any]:
        self.state.set_phase(Phase.EXPORTING)
        assert self.plan is not None
        cfg = self.cfg
        export_root = self.workdir / "export"
        out_dir = export_root / self.plan.dataset_name
        # Spec §7: never overwrite a previous *successful* run unless the
        # operator explicitly asked (export.overwrite / CLI --force).
        if (out_dir / "manifest.json").exists() and not cfg.export.overwrite:
            raise RuntimeError(
                f"refusing to overwrite completed export: {out_dir} "
                "(set export.overwrite: true or pass --force)")
        if export_root.exists():
            shutil.rmtree(export_root, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        formats = list(self.plan.export_formats)
        # Clean training view vs provenance sidecar (spec §4):
        #   separate -> task-schema files + provenance-*.jsonl audit file
        #   inline   -> legacy merged rows (old consumers)
        #   none     -> task files only
        prov_mode = (cfg.export.provenance or "separate").lower().strip()
        if prov_mode not in ("separate", "inline", "none"):
            raise ValueError(
                f"export.provenance must be separate|inline|none, "
                f"got {prov_mode!r}")
        inline_prov = prov_mode == "inline"
        writers = [make_writer(f, out_dir, "data", cfg.shard_bytes,
                               task_format=cfg.export.task_format,
                               inline_provenance=inline_prov)
                   for f in formats]
        prov_writer = (ProvenanceWriter(out_dir, "provenance",
                                        cfg.shard_bytes)
                       if prov_mode == "separate" else None)

        include_unverified = cfg.export.include_unverified
        include_uncertain = cfg.export.include_uncertain
        export_stage = (Stage.CLEANED if include_unverified
                        else Stage.VERIFIED)
        if not stage_dir(self.workdir, export_stage).exists():
            export_stage = Stage.CLEANED

        # Acceptance policy (spec §5): labels, quality floor, PENDING rule.
        policy = AcceptancePolicy(
            accepted_labels=cfg.quality.accepted_labels,
            min_quality_score=cfg.quality.min_quality_score,
            include_unverified=include_unverified,
            include_uncertain=include_uncertain,
            verifier=self._verifier,
        )

        providers: dict[str, int] = {}
        licenses: dict[str, int] = {}
        label_counts: dict[str, int] = {}
        skip_reasons: dict[str, int] = {}
        n_exported = 0

        def _do_export() -> None:
            nonlocal n_exported
            for rec in iter_stage_records(self.workdir, export_stage):
                ok, reason = policy.check(rec)
                if not ok:
                    skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                    continue
                # schema validation before export (spec §6): honest
                # conversion, no fabricated structure
                task, fmt_used = convert_task_record(
                    rec, cfg.export.task_format)
                errors = validate_task_record(task, fmt_used)
                if errors:
                    skip_reasons["schema_invalid"] = (
                        skip_reasons.get("schema_invalid", 0) + 1)
                    continue
                for w in writers:
                    w.write(rec)
                if prov_writer is not None:
                    prov_writer.write(rec)
                n_exported += 1
                label_counts[rec.verdict] = label_counts.get(rec.verdict, 0) + 1
                pkey = rec.source_provider or "unknown"
                providers[pkey] = providers.get(pkey, 0) + 1
                lic = rec.license.strip() or "unknown"
                licenses[lic] = licenses.get(lic, 0) + 1

        await asyncio.to_thread(_do_export)
        export_files: dict[str, list] = {}
        for fmt, w in zip(formats, writers):
            export_files[fmt] = await asyncio.to_thread(w.close)
        provenance_info: dict[str, Any] | None = None
        if prov_writer is not None:
            prov_files = await asyncio.to_thread(prov_writer.close)
            if prov_files:
                provenance_info = {
                    "files": [f["path"] for f in prov_files],
                    "records": sum(f["records"] for f in prov_files),
                    "bytes": sum(f.get("bytes", 0) for f in prov_files),
                    "mode": "separate",
                }

        # Rejected-records diagnostic file with reasons (spec §9).
        # Kept OUT of export_files so it never counts as training data.
        rejected_info: dict[str, Any] | None = None
        rej_dir = stage_dir(self.workdir, "rejected")
        if rej_dir.exists():
            def _write_rejected() -> tuple[int, str]:
                path = out_dir / "rejected-00000.jsonl"
                tmp = path.with_name(path.name + ".tmp")
                n = 0
                with open(tmp, "w", encoding="utf-8") as fh:
                    for rec in iter_stage_records(self.workdir, "rejected"):
                        fh.write(json.dumps({
                            "id": rec.id,
                            "text": rec.text[:2000],
                            "verdict": rec.verdict,
                            "reject_reasons": (
                                rec.checks.get("reject_reasons")
                                or rec.verdict_reasons),
                            "source_url": rec.source_url,
                            "source_provider": rec.source_provider,
                            "license": rec.license,
                            "quality_scores": rec.quality_scores,
                        }, ensure_ascii=False) + "\n")
                        n += 1
                tmp.replace(path)
                return n, str(path)

            n_rej, rej_path = await asyncio.to_thread(_write_rejected)
            if n_rej:
                rejected_info = {
                    "path": rej_path,
                    "records": n_rej,
                    "sha256": await asyncio.to_thread(
                        lambda: file_sha256(rej_path)),
                }

        verification_summary: dict[str, Any] = {}
        if self._verifier is not None:
            verification_summary = self._verifier.summary.to_dict()

        counters = {**self.state.counters(), **self.counters_local}
        cleaning_stats = {(k[6:] if k.startswith("clean_") else k): v
                          for k, v in counters.items()
                          if k.startswith("clean_")}
        cleaning_stats["rejected_records"] = counters.get(
            "rejected_records", counters.get("clean_rejected", 0))

        stage_stats_data = stage_stats(self.workdir)
        stage_stats_data["target_bytes"] = self.plan.target_bytes

        # Performance report (spec §9): measured, never invented.
        wall = max(0.001, time.monotonic() - self._wall_start)
        performance: dict[str, Any] = {
            "wall_seconds": round(wall, 2),
            "cpu_seconds": round(time.process_time() - self._cpu_start, 2),
            "peak_rss_gb": round(rt.peak_rss_bytes() / rt.GB, 3),
            "accel": self.accel.report() if self.accel else {},
            "gpu_used": bool(self.accel and self.accel.gpu_used),
            "workers": self.workers,
            "memory_budget_gb": self.memory_budget_gb,
            "network": dict(self._fetch_stats),
            "tuner": self.tuner.summary() if self.tuner else None,
            "avg_records_per_sec": round(n_exported / wall, 3),
            "monitor": self.monitor.snapshot(),
        }

        # Target accounting uses the PRIMARY format only (formats[0]) so
        # multi-format exports don't double-count the same records.
        primary_fmt = formats[0] if formats else "jsonl"
        primary_bytes = sum(f.get("bytes", 0)
                            for f in export_files.get(primary_fmt, []))
        exported_bytes = sum(f.get("bytes", 0)
                             for files in export_files.values()
                             for f in files)
        manifest = build_manifest(
            dataset_name=self.plan.dataset_name,
            topic=self.plan.topic,
            dataset_type=self.plan.dataset_type,
            target_size=self.plan.target_size,
            stage_stats=stage_stats_data,
            record_counts={},
            verification=verification_summary,
            cleaning_stats=cleaning_stats,
            sources=providers,
            export_files=export_files,
            licenses=licenses,
            extra={
                "instruction": self.instruction,
                "keywords": self.plan.keywords,
                "provider_results": dict(self._provider_results),
                "counters": counters,
                "errors": self.errors[:50],
                "target_reached": primary_bytes >= self.plan.target_bytes,
                "resources": self.monitor.snapshot(),
                # acceptance / label accounting (spec §5, §9)
                "acceptance": policy.stats.to_dict(),
                "label_counts": label_counts,
                "skip_reasons": skip_reasons,
                "rejected_file": rejected_info,
                "provenance_file": provenance_info,
                "performance": performance,
            },
        )
        write_manifest(manifest, out_dir)

        if cfg.export.hf_compatible:
            data_files = {
                fmt: [f["path"] for f in files
                      for f in [f] if Path(f["path"]).suffix in (
                          ".jsonl", ".json", ".parquet")]
                for fmt, files in export_files.items()
            }
            write_hf_layout(out_dir / "hf", manifest, data_files)

        report = {
            "dataset_name": self.plan.dataset_name,
            "export_dir": str(out_dir),
            "records_exported": n_exported,
            "exported_bytes": primary_bytes,
            "exported_human": human_size(primary_bytes),
            "exported_bytes_all_formats": exported_bytes,
            "primary_format": primary_fmt,
            "target_size": self.plan.target_size,
            "target_reached": primary_bytes >= self.plan.target_bytes,
            "manifest": str(out_dir / "manifest.json"),
            "label_counts": label_counts,
            "skip_reasons": skip_reasons,
            "rejected_file": rejected_info,
            "provenance_file": provenance_info,
            "performance": performance,
        }
        log.info("export complete: %d records, %s (target %s, reached=%s)",
                 n_exported, report["exported_human"],
                 self.plan.target_size, report["target_reached"])
        return report

    # ---------------------------------------------------------------- misc
    def _stage_summary(self) -> dict[str, int]:
        return {s.value: stage_bytes(self.workdir, s) for s in Stage}

    async def close(self) -> None:
        self.monitor.stop()
        with contextlib.suppress(Exception):
            self.state.close()


def _host(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1).lower() if m else ""


def _trim_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in list(meta.items())[:20]:
        s = str(v)
        out[k] = s[:300]
    return out
