# Quality audit — live 10 MB Python dataset (2026-12-22)

Real-output audit of one complete collection run, per the mission's
acceptance gates (≥95% topic relevance, ≥90% educational
usefulness/completeness in a stratified manual audit).

## Run under audit

```bash
datafactory run "Create a 10 MB Python programming dataset from beginner to advanced" \
    --workdir /tmp/live11 --keep-raw --keep-intermediate
```

- Engine: branch `arena/1185c0c8-data-factory` at `1d4a85e`, Python 3.11,
  2-core Xeon sandbox, CPU-only (no GPU visible; reported honestly).
- Output: **1,168 records, 9,999,963 bytes** (target 10 MB reached),
  one JSONL shard, host distribution github.com / raw references only
  (3 distinct hosts).
- Providers: `reference_library` 547 exported, `reference` 544, `github` 77.
- Record types: docs_chunk 936, coding_qa 186, qa 44, code 2.
- Verdicts: 1,168 × LIKELY, 0 VERIFIED (nothing was independently
  corroborated or sandbox-executed in this run, so nothing claims to be).
- Licenses (all recognized, none silently redistributed): PSF-2.0 785,
  MIT 251, CC-BY-SA-4.0 86, LGPL-3.0 17, BSD-3-Clause 11, CC-BY-3.0 7,
  Apache-2.0 4, GPL-3.0 3, AGPL-3.0 3, Unlicense 1.
- Ledger recount from files matches the export ledger (1,168 = 1,168,
  0 malformed lines); 1,168 unique IDs, 0 exact-duplicate texts
  (population-wide checks).

## Sampling

Stratified random sample by provider × record type, seed `20261222`,
**205 of 1,168 records**, every sampled record read manually
(head/tail excerpts for long chunks, full text where a boundary mattered):

| Stratum | Population | Sample |
|---|---:|---:|
| github / coding_qa | 31 | 5 |
| github / docs_chunk | 45 | 8 |
| github / qa | 1 | 1 |
| reference / code | 2 | 2 |
| reference / coding_qa | 109 | 19 |
| reference / docs_chunk | 393 | 67 |
| reference / qa | 40 | 7 |
| reference_library / coding_qa | 46 | 8 |
| reference_library / docs_chunk | 498 | 85 |
| reference_library / qa | 3 | 3 |

Criteria, judged per record:

- **Topic relevance** — the record's topic/subtopic actually describes
  its content (not a generic page title, project name, or meta heading).
- **Educational usefulness/completeness** — a learner could use the
  record as-is: complete thought, code (where promised) present,
  no dangling lead-ins, not a bare title/intro/link list.

## Results

| Gate | Threshold | Measured | Verdict |
|---|---:|---:|---|
| Topic relevance | ≥ 95% | **201/205 = 98.0%** | PASS |
| Educational usefulness | ≥ 90% | **195/205 = 95.1%** | PASS |
| Duplicate IDs / exact duplicate texts | 0 | 0 / 0 (population) | PASS |
| Unknown-license records exported as redistributable | 0 | 0 (population) | PASS |
| Target bytes vs actual file size | exact | 9,999,963 B, target reached, ledger reconciles | PASS |
| VERIFIED requires evidence | 0 false VERIFIED | 0 VERIFIED claimed at all | PASS |

### Topic-relevance failures (4)

Generic page/chapter titles survive when the document title *is* the
section name: topic `More` (×2, one book's chapter), `Policies`
(asyncio policy docs), `Extending` (asyncio extending docs). The
subtopics in all four cases are accurate, so the information is present;
the top-level topic word alone is uninformative.

### Usefulness failures (10)

- Weak `coding_qa` instructions whose answer is code only, where the
  instruction promises an explanation the record does not contain
  ("understand its various components", a bare `...` pattern fragment). (2)
- Title/introduction-only chunks (document title + 1–3 sentences, no
  example). (4: stdlib part-II intro, I/O chapter intro, argparse
  tutorial intro, asyncio Queues intro)
- Project-background chunk about the style guide itself. (1)
- Migration-resource link list with no teaching prose. (1)
- Bare exception-name list with no usage. (1)
- One additional borderline intro counted in the same class: the
  "About Python" book-chapter opener (marketing-flavoured). (1)

### Minor defects (present, not counted as gate failures)

- Cross-references to sections outside the fetched set render as quoted
  programmatic labels (`See "findpluginname" …`,
  `see "using on controlling color"`, `See "tkinter file handlers"`).
  The collected-label map now covers plain `` `label`_ `` references
  within a source; labels in *other* sources remain unresolved.
- Internal RST anchors render as relative links (`[prog](prog)`,
  `[formatter_class](formatter_class)` — 3 records population-wide, all
  in `argparse.rst`).
- Doubled backticks left in prose (`` ``x`` ``) — 3 records population-wide.
- A few chunks end with the next section's heading (tail trimming removes
  orphan headings that *end* a chunk, but a heading followed by one
  introductory sentence survives) or with a lead-in whose code starts the
  next chunk (`#135` email examples).
- The document H1 is repeated at the start of the first chunk of some
  documents (harmless duplication of the topic line).
- `curses.ascii` constant tables kept `.. data::` markers inside cells
  (1 record; fixed in `11aeb68` after this audit).

### Fixes verified in this run's output (from the previous audit round)

- DESlib README's bare `documentation_` reference now resolves to a
  markdown link (hyperlink targets collected from `.. _name: URL`).
- `email.examples` lead-ins are followed by their code: Sphinx
  `.. literalinclude::` files are fetched and inlined by the reference
  provider (all 4 sampled `email.examples` records contain the example code).
- No `Citing and credits` / `Developed By` topics; no repo-name topics
  (`particle swarm optimization - simple` → descriptive sentence topic);
  no topics ending in `:`.

## Provider contribution and failures (this run)

| Provider | Result | Items produced | Exported | Notes |
|---|---|---:|---:|---|
| reference | ok | 97 | 544 | curated tutorials/HOWTOs (CPython + pytest + mypy…) |
| reference_library | stopped_by_budget | — | 547 | extended manuals; stopped once the byte target filled, round-robin so every source is represented |
| github | ok | 177 | 77 | license + teaching gates reject the rest (mostly unrecognized licenses) |
| gitlab | **error: SearchFailed** | 0 | 0 | `ConnectError: TLS/SSL connection has been closed (EOF)` from the sandbox to gitlab.com; logged as a provider failure, run continues |
| docs | ok | 0 | 0 | no seed URLs configured for this instruction |
| web | ok | 0 | 0 | no reachable seeds configured |

Quarantine at export: 1,355 records (1,287 `export_budget_exceeded` —
verified records beyond the byte target, expected; 62 `verdict_invalid`;
6 `verdict_not_allowed:UNCERTAIN`). Cleaning rejected 147 parents.

## Limitations of this audit

- One topic (Python programming), one reviewer, excerpt-based reading of
  very long chunks; percentages are manual judgments, not detector output.
- The request was English-scoped by the planner's language rule, so the
  ≥98% language-accuracy gate is only evidenced for English here
  (population: 1,163 `en`, 5 empty; all 205 sampled records were English
  prose — the 5 empties are code-heavy records the honest detector
  declines to label). Other languages ride on the unit-tested heuristic.
- Difficulty labels: 461/1,168 records honestly unlabeled; the gate counts
  do not depend on them.
