# v0.4 baseline audit — measured defects in the v0.3 engine

Phase 1 of the speed+quality upgrade: a live 10 MB run
(`datafactory create --topic "Python programming" --target-size 10MB
--quality balanced`) on v0.3 (commit `56b6ea0`), every exported record
inspected programmatically. All numbers below are measured, not estimated.

## Measured defect table (v0.3 baseline)

| # | Defect (spec §D/§E/§G) | Measured on the 19.46 MB / 1336-record export |
|---|---|---|
| 1 | **Byte overshoot** — target 10 MB, exported 19.46 MB (195%) | export had NO byte budget; structured fields expanded cleaned bytes |
| 2 | **False VERIFIED** — provenance treated as verification | all 473 VERIFIED records carried ONLY `primary_source_complete_provenance`; **348 of them had zero check evidence** |
| 3 | **Language mislabeling** | 1269/1336 records with empty `language`; 147 shell + 23 viml + 12 C++ code blocks inside a *Python* dataset |
| 4 | **Generic titles** | 49 records titled "Installation"/"Usage"/"Contents"/"Examples" |
| 5 | **Incomplete chunks** | 158 records (11.8%) start or end mid-sentence |
| 6 | **Difficulty missing** | 679/1336 (50.8%) with no difficulty label |
| 7 | **Weak subtopic routing** | 516 records with empty subtopic; labels like "License", "Data-Scientist-Roadmap (2021)"; only 13 django/flask-routed |
| 8 | **Marketing/badge content** | 17 badge-heavy promo records exported |

## Same audit on the v0.4 engine (final validation run)

1141 records / **10.00 MB** (budget enforced), `invariants_ok: true`,
reconciliation 1141 == 1141, 0 malformed lines:

| Metric | v0.3 | v0.4 | Change |
|---|---|---|---|
| Exported size | 19.46 MB (195% of target) | **10.00 MB (≤ target)** | hard byte budget |
| VERIFIED without evidence | 348 | **0** | provenance → LIKELY; VERIFIED only with independent corroboration |
| Records with prose-language label | 8 | **256 (+ zh/ru honestly labeled)** | calibrated stopword heuristic |
| Shell-heavy code records | 147 | 78 | language routing (rejected at parent with reasons) |
| Generic titles | 49 (3.7%) | **24 (2.1%)** | non-generic ancestor heading fallback |
| Incomplete chunks | 158 (11.8%) | **98 (8.3%)** | sentence-edge trimming; unrepairable fragments flagged |
| Difficulty labels w/ evidence | 657 (no evidence) | 388 labels + 704 records carrying explicit difficulty *evidence* incl. honest unknowns | transparent classifier |
| Safety-flagged records | 0 | 7 (flagged, capped at LIKELY, quarantined in strict) | dangerous-command scan |
| Quarantined (all reasons counted) | 152 | 1171 (incl. 705 budget-skip + routing + UNCERTAIN gate) | every skip has a reason |

Notes:
* the balanced export is now ~100% LIKELY with a handful of corroborated
  VERIFIED records — this is the *correct* semantics: independent evidence,
  not provenance, verifies. `--quality strict` therefore yields less under
  v0.4 (only corroborated/executed records); balanced is the default.
* v0.4 is **faster** than v0.3 on the same benchmark despite the added
  per-record analysis (see BENCHMARKS.md §0.4).
