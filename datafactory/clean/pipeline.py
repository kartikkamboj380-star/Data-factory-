"""Batch cleaning pipeline: ordered checks + incremental deduplication.

Input: extracted records (streamed in batches).  Output: kept records with
attached scores, plus rejected records carrying machine-readable reasons.

After the check suite passes, each surviving document record is expanded into
typed structured children (see :mod:`datafactory.extract.structuring`);
deduplication then runs on the *task content* (instruction+code / question+
answer) so near-identical examples cannot leak into the export even when the
surrounding page text differs.

The pipeline is pure CPU + sqlite — no network, no LLM required.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from ..config import QualityConfig
from ..discovery.reference_sources import CURATED_PROVIDERS
from ..extract.structuring import FENCE_TAGS, structure_records
from ..quality.code_verify import scan_and_redact_secrets
from ..quality.content_analysis import (danger_scan,
                                        is_navigation_or_marketing,
                                        detect_code_language,
                                        detect_prose_language)
from ..records import Record
from ..storage.chunkstore import DedupIndex
from . import quality_checks as qc
from .quality_checks import stale_python2_scan
from .dedup import MinHasher, exact_key, task_key

log = logging.getLogger("datafactory.clean")


_LANGUAGE_REGISTRY = {"python": "pypi", "javascript": "npm",
                      "typescript": "npm", "rust": "crates",
                      "java": "maven", "c#": "nuget"}


@dataclass
class CleanResult:
    kept: list[Record] = field(default_factory=list)
    rejected: list[tuple[Record, list[str]]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    # duplicate typed children (logged, not counted: the parent is the unit)
    dropped: list[Record] = field(default_factory=list)

    def add_stat(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


class CleanPipeline:
    def __init__(self, cfg: QualityConfig, index: DedupIndex,
                 topic_keywords: list[str] | None = None,
                 min_relevance: float = 0.0,
                 record_types: list[str] | None = None,
                 difficulty: str = "",
                 topic_language: str = "",
                 natural_languages: list[str] | None = None,
                 teaching: bool = False,
                 example_language: str | None = None):
        self.cfg = cfg
        # teaching datasets drop project housekeeping from READMEs, and keep
        # from them only code examples in example_language ("" = any)
        self.teaching = teaching
        self.example_language = example_language
        # requested natural languages (ISO 639-1); empty = any
        self.natural_languages = {
            code.strip().lower().split("-")[0]
            for code in (natural_languages or []) if code.strip()}
        self.index = index
        self.keywords = topic_keywords or []
        self.min_relevance = min_relevance
        # requested record types (empty = keep everything produced) and the
        # difficulty focus used to annotate typed records
        self.record_types = {t.strip().lower() for t in (record_types or [])
                             if t.strip() and t.strip().lower() != "mixed"}
        self.difficulty = (difficulty or "").strip().lower()
        # target programming language for language routing: code records in
        # *other* languages are rejected honestly (language_mismatch) instead
        # of polluting e.g. a Python-only dataset with shell/Git/Clojure
        self.topic_language = (topic_language or "").strip().lower()
        self.hasher = MinHasher(num_perm=cfg.minhash_num_perm,
                                bands=cfg.minhash_bands)
        self._seen_exact: set[str] = set()   # in-run exact cache (bounded)
        # structured task key -> id of the record that was kept (bounded)
        self._seen_task: dict[str, str] = {}
        self._exact_cap = 500_000

    # ---------------------------------------------------------------- run
    def process(self, records: Iterable[Record]) -> CleanResult:
        out = CleanResult()
        for rec in records:
            self.process_one(rec, out)
        # persist buffered dedup writes once per batch (fsync amortized
        # across the whole batch instead of once per record)
        self.index.commit()
        return out

    @staticmethod
    def _contradicts(text: str) -> bool:
        res = qc.CheckResult()
        qc.check_contradiction(text, res)
        return bool(res.scores.get("contradiction"))

    def _on_topic_evidence(self, rec: Record) -> bool:
        """For a programming-language topic, the source or fenced code can
        establish relevance even when the prose never names the language."""
        language = self.topic_language
        if language not in _LANGUAGE_REGISTRY:
            return False
        if (rec.source_provider in CURATED_PROVIDERS
                or rec.source_provider == _LANGUAGE_REGISTRY[language]):
            return True
        if str(rec.extraction.get("repo_language", "")).lower() == language:
            return True
        fences = FENCE_TAGS.get(language, (language,))
        return any(f"```{tag}\n" in rec.text for tag in fences)

    def process_one(self, rec: Record, out: CleanResult | None = None) -> None:
        if out is None:
            out = CleanResult()
        res = qc.CheckResult()

        # 1) exact duplicate on the full document text (disk index + cache)
        key = exact_key(rec.text)
        if key in self._seen_exact:
            self._reject(rec, out, ["duplicate_exact"], res)
            return
        prior = self.index.seen_exact(key)
        if prior and prior != rec.id:
            rec.duplicate_of = prior
            self._reject(rec, out, ["duplicate_exact"], res)
            return

        # 2) record-level relevance: navigation lists, badge marketing
        nav, nav_reason = is_navigation_or_marketing(rec.text)
        if nav:
            self._reject(rec, out, [nav_reason], res)
            return

        # 2b) structural / encoding / boilerplate / spam / contamination
        qc.check_encoding(rec.text, res)
        qc.check_structure(rec.text, self.cfg.min_text_chars,
                           self.cfg.min_word_count,
                           self.cfg.max_text_chars, res)
        qc.check_boilerplate(rec.text, self.cfg.max_boilerplate_ratio, res)
        qc.check_spam(rec.text, res)
        qc.check_language(rec.text, self.cfg.languages_allowed, res)
        if self._on_topic_evidence(rec):
            res.scores["relevance"] = 1.0
        else:
            qc.check_relevance(rec.text, self.keywords, self.min_relevance,
                               res)
        qc.check_contamination(rec.text, res, title=rec.title)
        qc.check_prompt_injection(rec.text, res)
        qc.check_context_free(rec.text, res)
        if self.cfg.enable_contradiction_check:
            qc.check_contradiction(rec.text, res)
        self._label_language(rec, res)
        if not res.ok:
            self._reject(rec, out, res.reasons, res)
            return

        # 3) secrets scanning + redaction (kept records only; flagged)
        rec.text, n_secrets = scan_and_redact_secrets(rec.text)
        if n_secrets:
            rec.checks["secrets_redacted"] = n_secrets
            out.add_stat("secrets_redacted", n_secrets)
            key = exact_key(rec.text)   # text changed: re-key

        # 4) near-duplicate on the document (MinHash LSH, verified similarity)
        dup_id = self.hasher.find_near_dup(
            self.index, rec.text, rec.id,
            threshold=self.cfg.near_dup_threshold)
        if dup_id:
            rec.duplicate_of = dup_id
            self._reject(rec, out, ["duplicate_near"], res)
            return

        # 5) structure into typed children; dedup each on task content
        rec.quality_scores.update(res.scores)    # children inherit these
        children = structure_records(
            rec, chunk_max=self.cfg.chunk_max_chars,
            chunk_min=self.cfg.chunk_min_chars, teaching=self.teaching,
            example_language=self.example_language)
        for reason, n in rec.checks.get("dropped_sections", {}).items():
            out.add_stat(f"section_dropped:{reason}", n)
        if not children:
            self._reject(rec, out, ["no_useful_sections"], res)
            return
        children, routed = self._route_languages(children, out)
        if not children:
            # every child was another-language content -> reject the PARENT
            # (the parent is the ledger unit; routed languages are recorded
            # in the reasons and stats)
            langs = ",".join(sorted(routed)) or "other"
            rec.checks["reject_reasons"] = [f"language_mismatch:{langs}"]
            out.add_stat(f"reject:language_mismatch_{langs}")
            out.add_stat("rejected")
            out.rejected.append((rec, [f"language_mismatch:{langs}"]))
            return
        if self.record_types:
            wanted = set(self.record_types)
            typed = [c for c in children if c.record_type in wanted]
            # keep at least the parent-as-docs_chunk when nothing matches
            if not typed and "document" in wanted:
                typed = [c for c in children
                         if c.record_type == "docs_chunk"]
            if not typed:
                rec.checks["reject_reasons"] = ["record_type_filtered"]
                out.add_stat("reject:record_type_filtered")
                out.add_stat("rejected")
                out.rejected.append((rec, ["record_type_filtered"]))
                return
            children = typed
        # 5b) safety flags: dangerous commands/code are kept but marked —
        # the verifier caps them at LIKELY (never "verified safe")
        if self.cfg.safety_flags:
            for child in children:
                hits = danger_scan(child.text)
                if hits:
                    child.checks["safety_flags"] = hits
                    child.verdict_reasons.append("safety_flagged")
                    out.add_stat("safety_flagged", 1)
        if self.cfg.stale_content_check:
            for child in children:
                hits = stale_python2_scan(child.text)
                if hits:
                    child.checks["stale_python2"] = hits
                    child.verdict_reasons.append("stale_content")
                    out.add_stat("stale_python2_flagged", 1)
        if self.difficulty and self.difficulty != "mixed":
            for child in children:
                if not child.difficulty:
                    child.difficulty = self.difficulty
        kept_any = False
        for child in children:
            if self._child_is_duplicate(child, out):
                continue
            # only children that contain the conflicting claims themselves
            if (res.scores.get("contradiction")
                    and self._contradicts(child.text)):
                child.checks["contradiction"] = True
                child.verdict_reasons.append("internal_numeric_conflict")
            out.kept.append(child)
            out.add_stat(f"typed:{child.record_type}")
            kept_any = True
        if kept_any:
            self.index.add_exact(key, rec.id)
            if len(self._seen_exact) < self._exact_cap:
                self._seen_exact.add(key)
            out.add_stat("kept")
            if len(children) > 1:
                out.add_stat("structured_docs", 1)
        else:
            # every child was a duplicate — the parent is consumed too
            rec.duplicate_of = rec.duplicate_of or children[0].id
            rec.checks["reject_reasons"] = ["duplicate_task_content"]
            out.rejected.append((rec, ["duplicate_task_content"]))
            out.add_stat("reject:duplicate_task_content")
            out.add_stat("rejected")

    def _label_language(self, rec: Record, res: qc.CheckResult) -> None:
        """Record the text's natural language; reject a confident mismatch."""
        lang, conf = detect_prose_language(rec.text)
        rec.language = "" if lang == "unknown" else lang
        rec.checks["language_evidence"] = {
            "prose_language": lang or "none", "confidence": conf}
        if (self.natural_languages and rec.language and conf >= 0.6
                and rec.language not in self.natural_languages):
            res.fail("natural_language_mismatch")

    def _route_languages(self, children: list[Record],
                         out: CleanResult
                         ) -> tuple[list[Record], list[str]]:
        """Route records whose code is a different language than the target.

        A Python-target dataset must not silently contain shell/Git-only/
        Clojure/PowerShell "learning content".  Code children whose language
        does not match the target are ROUTED OUT (returned as routed) — the
        caller rejects the parent when nothing remains.  Routed children are
        counted via stats, never as ledger rejections (children are not the
        ledger unit).
        """
        if not self.topic_language:
            return children, []
        aliases = {"csharp": "c#", "cpp": "c++", "golang": "go",
                   "dotnet": ".net"}
        target = aliases.get(self.topic_language, self.topic_language)
        kept: list[Record] = []
        routed_langs: list[str] = []
        for child in children:
            if child.record_type not in ("code", "coding_qa",
                                         "code_completion"):
                kept.append(child)
                continue
            code = str(child.fields.get("code", "") or "")
            detected, conf = detect_code_language(code)
            detected_n = aliases.get(detected, detected)
            if not detected_n or detected_n == target \
                    or detected_n == self.topic_language:
                kept.append(child)
                continue
            routed_langs.append(detected_n)
            child.checks["language_evidence"] = {
                **(child.checks.get("language_evidence") or {}),
                "routed_code_language": detected_n,
                "confidence": conf}
            out.add_stat(f"routed_children_{detected_n}")
        if routed_langs:
            out.add_stat("routed_children", len(routed_langs))
        return kept, routed_langs

    def _child_is_duplicate(self, child: Record, out: CleanResult) -> bool:
        """Exact + near dedup on the child's canonical task content."""
        tkey = task_key(child)
        if tkey in self._seen_task:
            self._drop(child, out, self._seen_task[tkey],
                       "duplicate_task_content")
            return True
        # typed records live in their own namespace: compared with other
        # records, never with the parent document they were cut from
        dup_id = self.hasher.find_near_dup(
            self.index, child.text, child.id,
            threshold=self.cfg.near_dup_threshold, kind="r")
        if dup_id:
            self._drop(child, out, dup_id, "duplicate_near_task")
            return True
        if len(self._seen_task) < self._exact_cap:
            self._seen_task[tkey] = child.id
        return False

    @staticmethod
    def _drop(child: Record, out: CleanResult, kept_id: str,
              reason: str) -> None:
        """Log a duplicate child with the record that was kept instead."""
        child.duplicate_of = kept_id
        child.checks = {**child.checks, "reject_reasons": [reason]}
        out.dropped.append(child)
        out.add_stat(f"reject:{reason}")
        out.add_stat("rejected")

    @staticmethod
    def _reject(rec: Record, out: CleanResult, reasons: list[str],
                res: qc.CheckResult) -> None:
        rec.verdict = "INVALID"
        rec.verdict_reasons = list(dict.fromkeys(rec.verdict_reasons + reasons))
        rec.quality_scores.update(res.scores)
        rec.checks["reject_reasons"] = reasons
        out.rejected.append((rec, reasons))
        for r in reasons:
            out.add_stat(f"reject:{r}")
        out.add_stat("rejected")
