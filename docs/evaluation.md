# Quality evaluation methodology and reason-code reference

## Stages

1. **Structural/schema validation** — `schemas.validate_record`: typed
   schemas per record type, version check, difficulty/verdict checks.
2. **Empty/truncated/corrupted detection** — `empty_text`, `too_short`,
   `too_long`, `encoding_corruption`, `control_characters`,
   `unicode_normalization_failed`, `nonsensical_binary_like`.
3. **Exact duplicates** — normalized-content hash; task-content keys
   (instruction+code / question+answer).
4. **Near-duplicates** — MinHash + LSH candidates, exact Jaccard
   verification (size-ratio early exit preserves exactness).
5. **Topic relevance** — keyword overlap with per-language evidence; code
   fences and repo language count as evidence for programming topics.
6. **Language consistency** — dependency-free script/function-word profile;
   code-language detection routes other-language code out
   (`language_not_allowed`).
7. **Educational usefulness** — boilerplate/navigation/marketing rejection,
   word count floors, package-listing detection (`context_free_content`,
   `boilerplate_dominant`).
8. **Q/A alignment** — question/answer presence checks for typed records;
   answers are never invented.
9. **Code checks** — Python AST syntax + conservative undefined-name scan
   (always); optional sandboxed execution (opt-in); other languages honest
   `NOT_RUN` unless the tree-sitter extra is installed.
10. **Spam/boilerplate/SEO** — `spam_content`, `promotional_content`,
    `keyword_stuffing`, `link_stuffed`, `repeated_lines`,
    `dataset_card_contamination`, `prompt_injection`.
11. **License/provenance policy** — SPDX normalization; unknown licenses
    quarantined by default (`license_unknown`); no-derivatives respected
    (`license_no_derivatives`).
12. **Confidence scoring** — per-check scores + verdicts; `VERIFIED` requires
    independent corroboration or sandboxed execution — package metadata or a
    passing syntax check is `LIKELY`, never `VERIFIED`.

## Hard failures vs soft signals

Hard failures reject (record excluded, reason codes kept). Soft signals
(quality scores: replacement_ratio, alpha_ratio, word_diversity, url_density,
relevance, …) feed verdicts and are exported in the `source.jsonl` quality
block — never silently discarded.

## Verdict honesty

| verdict | meaning |
|---|---|
| `VERIFIED` | required checks passed **with evidence** (corroboration across independent registrable domains, or sandboxed execution passed) |
| `LIKELY` | strong but incomplete evidence — excluded from strict exports |
| `UNCERTAIN` | insufficient/conflicting evidence → quarantine |
| `INVALID` | demonstrably broken (the REJECTED state) |
| `NOT_RUN` | a mandatory validator could not run (treated like UNCERTAIN) |

A record is labeled `VERIFIED` only when the exact verification criteria
passed. Gold-set floors are enforced in CI by `datafactory benchmark --gold`
(0 false accepts, precision/recall ≥ 0.9, verdict honesty — see
`docs/EVAL_CALIBRATION.md`).

## Reason codes (cleaning)

`empty_text`, `too_short`, `too_long`, `too_few_words`, `malformed_tokens`,
`encoding_corruption`, `unicode_normalization_failed`,
`control_characters`, `nonsensical_binary_like`, `low_diversity_gibberish`,
`repeated_lines`, `boilerplate_dominant`, `context_free_content`,
`off_topic`, `language_not_allowed`, `spam_content`, `promotional_content`,
`keyword_stuffing`, `link_stuffed`, `dataset_card_contamination`,
`prompt_injection`, `duplicate_exact`, `duplicate_near`,
`duplicate_near_task`, `duplicate_task_content`.

## Reason codes (policy / export admission)

`verdict_invalid`, `verdict_uncertain`, `validator_not_run`,
`license_unknown`, `license_no_derivatives`, `safety_flagged`,
`stale_content`, `stale_python2_excluded`, `export_budget_exceeded`,
`adapter_incompatible:<type>`, `duplicate_final_pass`,
`internal_numeric_conflict`.

Every rejection/quarantine decision carries its codes in
`quarantine.jsonl` (export), the rejected store (workdir), and
`manifest["extra"]["quarantine_reasons"]`.

## Gold evaluation

`datafactory/quality/golden.py` ships a hand-labelled, versioned set per
major task type; `datafactory benchmark --gold` measures precision, recall,
false accepts, false rejects per gate. Limitations are stated in the output:
each gold set is small (tens of cases) and covers the common shapes —
absolute quality claims are never made from it. Planner extraction is
additionally covered by `tests/test_plan_extraction.py` (the mission's
example requests, Hindi handling, difficulty ranges, formats, ambiguity).

## Audit / revalidation

`datafactory validate --input <data.jsonl> --strict` re-checks exported rows
(structure + provenance-leak check for dataset files). The rejected store
persists full records, so re-evaluation never re-downloads.
