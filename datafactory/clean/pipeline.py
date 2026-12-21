"""Batch cleaning pipeline: ordered checks + incremental deduplication.

Input: extracted records (streamed in batches).  Output: kept records with
attached scores, plus rejected records carrying machine-readable reasons.
The pipeline is pure CPU + sqlite — no network, no LLM required.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from ..config import QualityConfig
from ..records import Record
from ..storage.chunkstore import DedupIndex
from . import quality_checks as qc
from .dedup import MinHasher, exact_key
from .redact import redact

log = logging.getLogger("datafactory.clean")


@dataclass
class CleanResult:
    kept: list[Record] = field(default_factory=list)
    rejected: list[tuple[Record, list[str]]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    def add_stat(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


class CleanPipeline:
    def __init__(self, cfg: QualityConfig, index: DedupIndex,
                 topic_keywords: list[str] | None = None,
                 min_relevance: float = 0.0):
        self.cfg = cfg
        self.index = index
        self.keywords = topic_keywords or []
        self.min_relevance = min_relevance
        self.hasher = MinHasher(num_perm=cfg.minhash_num_perm,
                                bands=cfg.minhash_bands)
        self._seen_exact: set[str] = set()   # in-run exact cache (bounded)
        self._exact_cap = 500_000

    # ---------------------------------------------------------------- run
    def process(self, records: Iterable[Record]) -> CleanResult:
        out = CleanResult()
        for rec in records:
            self.process_one(rec, out)
        return out

    def process_one(self, rec: Record, out: CleanResult | None = None) -> None:
        if out is None:
            out = CleanResult()
        res = qc.CheckResult()

        # 0) credential / PII redaction BEFORE dedup or any scoring
        #    (spec §10): visible markers, hits recorded for the audit
        redacted, hits = redact(rec.text,
                                redact_emails=self.cfg.redact_emails)
        if hits:
            rec.text = redacted
            rec.checks["redactions"] = hits
            for h in set(hits):
                out.add_stat(f"redact:{h}")

        # 1) exact duplicate (disk index + in-run cache)
        key = exact_key(rec.text)
        if key in self._seen_exact:
            self._reject(rec, out, ["duplicate_exact"], res)
            return
        prior = self.index.seen_exact(key)
        if prior and prior != rec.id:
            rec.duplicate_of = prior
            self._reject(rec, out, ["duplicate_exact"], res)
            return

        # 2) structural / encoding / boilerplate / spam
        qc.check_encoding(rec.text, res)
        qc.check_structure(rec.text, self.cfg.min_text_chars,
                           self.cfg.min_word_count,
                           self.cfg.max_text_chars, res)
        qc.check_boilerplate(rec.text, self.cfg.max_boilerplate_ratio, res)
        qc.check_spam(rec.text, res)
        qc.check_language(rec.text, self.cfg.languages_allowed, res)
        qc.check_relevance(rec.text, self.keywords, self.min_relevance, res)
        qc.check_content_scores(rec.text, res)
        qc.check_code_syntax(rec.text, res, rec.content_type,
                             enabled=self.cfg.validate_code_syntax)
        if self.cfg.safety_filter:
            qc.check_safety(rec.text, res)
        if self.cfg.enable_contradiction_check:
            qc.check_contradiction(rec.text, res)

        # 3) near-duplicate (MinHash LSH, verified similarity)
        if res.ok:
            dup_id = self.hasher.find_near_dup(
                self.index, rec.text, rec.id,
                threshold=self.cfg.near_dup_threshold)
            if dup_id:
                rec.duplicate_of = dup_id
                self._reject(rec, out, ["duplicate_near"], res)
                return

        if not res.ok:
            self._reject(rec, out, res.reasons, res)
            return

        # ---- keep
        rec.quality_scores.update(res.scores)
        rec.quality_scores["overall"] = qc.overall_quality(rec.quality_scores)
        if res.scores.get("contradiction"):
            rec.checks["contradiction"] = True
            rec.verdict_reasons.append("internal_numeric_conflict")
        self.index.add_exact(key, rec.id)
        if len(self._seen_exact) < self._exact_cap:
            self._seen_exact.add(key)
        out.kept.append(rec)
        out.add_stat("kept")

    @staticmethod
    def _reject(rec: Record, out: CleanResult, reasons: list[str],
                res: qc.CheckResult) -> None:
        rec.verdict = "REJECTED"     # spec §5 label (INVALID = legacy alias)
        rec.verdict_reasons.extend(dict.fromkeys(
            list(rec.verdict_reasons) + reasons))
        rec.quality_scores.update(res.scores)
        rec.checks["reject_reasons"] = reasons
        out.rejected.append((rec, reasons))
        for r in reasons:
            out.add_stat(f"reject:{r}")
        out.add_stat("rejected")
