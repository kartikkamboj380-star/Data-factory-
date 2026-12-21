"""Live progress reporting and final run reports.

All numbers shown come from *measured* state: sqlite counters, on-disk stage
sizes and sampled throughput — nothing is estimated or invented.  ETA is
computed from real byte throughput against the remaining target.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from ..storage import format_duration
from ..util import human_size, now_iso

log = logging.getLogger("datafactory.progress")


class ProgressReporter:
    """Prints a progress line at a fixed interval while a job runs."""

    def __init__(self, orchestrator: Any,
                 interval: float | None = None):
        self.orch = orchestrator
        self.interval = interval or orchestrator.cfg.monitor.progress_interval_seconds
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self.last_line = ""

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = self.snapshot_line()
                if line:
                    self.last_line = line
                    print(line, flush=True)
                    self._write_jsonl(line)
            except Exception as exc:  # noqa: BLE001
                log.debug("progress render failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(),
                                       timeout=self.interval)
            except asyncio.TimeoutError:
                pass

    def _write_jsonl(self, line: str) -> None:
        if not self.orch.cfg.monitor.write_jsonl_log:
            return
        try:
            path = self.orch.workdir / "progress.jsonl"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": now_iso(), "line": line,
                    **self.orch.state.counters(),
                }, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def snapshot_line(self) -> str:
        orch = self.orch
        state = orch.state
        counters = {**state.counters(), **orch.counters_local}
        stages = {s.value: _stage_size(orch.workdir, s)
                  for s in _stages()}
        target = orch.plan.target_bytes if orch.plan else 0
        cleaned = stages.get("cleaned", 0)
        remaining = max(0, target - cleaned)
        rate = orch.progress.rate("cleaned_bytes")
        eta = (remaining / rate) if rate > 0 and remaining > 0 else None
        res = orch.monitor.snapshot()
        frontier = state.frontier_counts()
        errors = len(orch.errors)
        dup_rej = (counters.get('clean_reject:duplicate_exact', 0)
                   + counters.get('clean_reject:duplicate_near', 0))
        parts = [
            f"[{now_iso()}]",
            f"phase={state.get_phase()}",
            f"discovered={counters.get('discovered', 0)}",
            f"pages={counters.get('pages', 0)}",
            f"raw={human_size(stages.get('raw', 0))}",
            f"extracted={human_size(stages.get('extracted', 0))}",
            f"cleaned={human_size(cleaned)}",
            f"verified={human_size(stages.get('verified', 0))}",
            f"records(c/e/cl/v)="
            f"{counters.get('payloads', 0) + counters.get('pages', 0)}"
            f"/{counters.get('extracted_records', 0)}"
            f"/{counters.get('cleaned_records', 0)}"
            f"/{counters.get('verified_records', 0)}",
            f"dup_rej={dup_rej}",
            f"rejected={counters.get('clean_rejected', 0)}",
            f"frontier(p/d/f)={frontier.get('pending', 0)}"
            f"/{frontier.get('done', 0)}/{frontier.get('failed', 0)}",
            f"speed={human_size(int(rate))}/s",
            f"eta={format_duration(eta)}",
            f"cpu={res['cpu_percent']}%",
            f"ram={human_size(res['process_rss_bytes'])}",
        ]
        if errors:
            parts.append(f"errors={errors}")
        return " ".join(parts)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=self.interval + 1)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                self._task.cancel()
            self._task = None


def _stages():
    from ..records import Stage
    return list(Stage)


def _stage_size(workdir: Path, stage: Any) -> int:
    from ..storage import stage_bytes
    return stage_bytes(workdir, stage)


# --------------------------------------------------------------------- report
def build_report_markdown(workdir: Path, manifest: dict[str, Any] | None = None
                          ) -> str:
    """Human-readable final report (markdown) for a completed/any job."""
    workdir = Path(workdir)
    if manifest is None:
        # find newest manifest
        candidates = sorted((workdir / "export").glob("*/manifest.json"))
        if candidates:
            with open(candidates[-1], "r", encoding="utf-8") as f:
                manifest = json.load(f)
    if manifest is None:
        return "# DATA FACTORY report\n\n(no manifest found yet)\n"

    sizes = manifest.get("actual_sizes", {})
    quality = manifest.get("quality", {})
    ver = quality.get("verification", {})
    sources = manifest.get("sources", {})
    extra = manifest.get("extra", {})
    target_reached = manifest.get("records", {}).get("target_reached", False)

    lines = [
        f"# DATA FACTORY report - {manifest.get('dataset_name', 'dataset')}",
        "",
        f"- **Topic:** {manifest.get('topic', '')}",
        f"- **Type:** {manifest.get('dataset_type', '')}",
        f"- **Created:** {manifest.get('created_at', '')}",
        f"- **Target size:** {manifest.get('target_size', '')}"
        f" ({human_size(manifest.get('target_bytes', 0))})",
        f"- **Target reached:** {'yes' if target_reached else 'NO'}",
        "",
        "## Size accounting (measured on disk)",
        "",
        "| stage | bytes | human |",
        "|---|---:|---|",
    ]
    for key in ("raw_bytes", "extracted_bytes", "cleaned_bytes",
                "verified_bytes", "exported_bytes"):
        b = sizes.get(key, 0)
        lines.append(f"| {key.replace('_bytes', '')} | {b} "
                     f"| {human_size(b)} |")
    lines += [
        "",
        "## Records",
        "",
        f"- raw: {manifest.get('records', {}).get('raw', 0)}",
        f"- extracted: {manifest.get('records', {}).get('extracted', 0)}",
        f"- cleaned: {manifest.get('records', {}).get('cleaned', 0)}",
        f"- exported: {manifest.get('records', {}).get('exported', 0)}",
        f"- rejected during cleaning: "
        f"{quality.get('rejected_records', 0)}",
        f"- quarantined at export: "
        f"{manifest.get('records', {}).get('quarantined', 0)}",
        f"- by record type: "
        f"{manifest.get('records', {}).get('by_record_type', {})}",
        f"- verification: VERIFIED={ver.get('verified', 0)}, "
        f"LIKELY={ver.get('likely', 0)}, UNCERTAIN={ver.get('uncertain', 0)}, "
        f"INVALID={ver.get('invalid', 0)}, NOT_RUN={ver.get('not_run', 0)}",
        f"- corroborated across sources: {ver.get('corroborated', 0)}",
        "",
        "## Sources",
        "",
        f"- providers: {sources.get('by_provider', {})}",
        f"- distinct providers used: {sources.get('distinct_hosts', 0)}",
        "",
        "## Trust & reconciliation",
        "",
    ]
    metrics = (extra.get("metrics") or {})
    recon = (extra.get("reconciliation") or {})
    policy = (extra.get("quality_policy") or {})
    lines += [
        f"- quality profile: **{policy.get('name', 'balanced')}** "
        f"(allowed verdicts: {policy.get('allowed_verdicts', [])})",
        f"- export ledger: {recon.get('ledger_records', '?')} records; "
        f"recounted from files: {recon.get('recounted_records', '?')}; "
        f"match: **{'yes' if recon.get('matches') else 'NO'}**",
        f"- malformed lines found during recount: "
        f"{recon.get('malformed_lines', '?')}",
        f"- metric invariants (in == accepted + rejected + quarantined + "
        f"skipped per stage): "
        f"**{'OK' if metrics.get('invariants_ok') else 'VIOLATED'}**",
        f"- cache: {json.dumps(extra.get('cache', {}))}",
        "",
        "## Licenses",
        "",
    ]
    for lic, n in list(manifest.get("licenses", {}).items())[:15]:
        lines.append(f"- {lic}: {n}")
    lines += ["", "## Provider results", ""]
    for k, v in (extra.get("provider_results") or {}).items():
        lines.append(f"- **{k}**: {v}")
    if extra.get("counters"):
        lines += ["", "## Counters", "", "```json",
                  json.dumps(extra["counters"], indent=2), "```"]
    if extra.get("errors"):
        lines += ["", "## Errors / recovery", ""]
        for e in extra["errors"][:20]:
            lines.append(f"- {e}")
    if not target_reached:
        lines += [
            "",
            "## Why the target was not reached",
            "",
            "The system reports actual measured output and never pads with "
            "duplicates or filler text. Common causes: reachable permitted "
            "sources exhausted for the topic, rate limits, network "
            "restrictions in the environment, or resource budgets "
            "(max raw bytes / max records) reached first.",
        ]
    lines += ["", "## Files", ""]
    for fmt, files in (manifest.get("files") or {}).items():
        for f in files:
            lines.append(f"- `{f.get('path')}` - {f.get('records', 0)} "
                         f"records, {human_size(f.get('bytes', 0))}")
    if manifest.get("file_checksums_sha256"):
        lines += ["", "### SHA-256 checksums", "", "```"]
        for p, c in manifest["file_checksums_sha256"].items():
            lines.append(f"{c}  {Path(p).name}")
        lines.append("```")
    lines.append("")
    return "\n".join(lines)
