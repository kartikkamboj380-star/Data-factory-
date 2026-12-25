# AI-Powered Natural Language Understanding (NLU)

v0.7 makes an AI model the **primary** understanding system of DATA FACTORY.
The deterministic rule planner that existed before is kept **only as a
recorded fallback** — never renamed, never presented as AI.

> **Honest model statement (this repository, this environment):** no LLM API
> key (OpenAI/Anthropic/Ollama) is configured in the development sandbox and
> no local model weights were downloadable through its network allowlist, so
> **no real model could be exercised here**. What IS verified with real
> inference plumbing: the full adapter → strict-schema → mapping pipeline
> runs end-to-end against real HTTP servers speaking the actual wire
> protocols (see `tests/test_nlu_e2e_http.py`, which boots a live TCP server
> on 127.0.0.1 speaking the OpenAI `/chat/completions` format, and
> `tests/test_nlu_providers.py`, which drives the adapters through the full
> httpx client stack). `datafactory doctor`-style probing
> (`probe_provider`) reports `"available": false` with the concrete reason
> whenever a provider is unconfigured or unreachable — configuration alone
> is never treated as proof of a working model.

## Architecture

```
instruction
    │
    ▼
build_plan_auto(cfg.planner_mode)                 datafactory/agent/nlu/planner.py
    │
    ├─ planner_mode "deterministic" ─────────────► rules planner (recorded: mode=deterministic)
    │
    ├─ auto + ai.enabled=false ──────────────────► rules planner (recorded reason)
    │
    └─ AI path:
         contract prompt (SYSTEM_PROMPT + USER_TEMPLATE)
             │
             ▼
         provider adapter                     datafactory/agent/nlu/providers.py
           openai_compat  (OpenAI, vLLM, LM Studio, llama.cpp, Together, Groq, …)
           ollama         (local models via /api/chat, format=json)
           anthropic      (Messages API)
             │  timeout, bounded retries w/ backoff, 2 MB response cap,
             │  JSON-mode with graceful no-response_format retry
             ▼
         extract_json  (fences/prose tolerant)
             ▼
         validate_nlu_json  (STRICT contract; every violation recorded)
             │  invalid ──────────────────────────► rules fallback (recorded reason)
             │  confidence < ai.min_confidence ───► rules fallback (recorded reason)
             │  needs_clarification ──────────────► question returned, NO plan
             ▼
         apply_nlu_to_plan  (understanding fields from the AI;
                             queries/providers/budgets stay deterministic)
             ▼
         Plan with planner_meta {mode: "ai", provider, model,
                                 ai_confidence, fallback_reason: ""}
```

Key invariants:

1. **`planner_meta.mode == "ai"` appears only after a real completion
   round-trip plus schema validation.** The record names the provider and
   model, the confidence, the prompt version and the NLU schema version.
2. **Every deterministic fallback carries `fallback_reason`** in
   `planner_meta` and in `plan.notes` — provider failure, unparseable
   response, schema violation, low confidence, disabled config. Nothing
   switches silently.
3. **Invalid AI plans never reach the execution engine.** The worst case is
   the deterministic plan with a disclosed reason.
4. **Clarification over invention:** when the AI cannot infer any subject it
   returns `needs_clarification: true`; the CLI/engine surfaces the question
   verbatim and produces *no plan* (`PlanningClarificationNeeded`). The
   deterministic layer correspondingly raises a `missing_topic` ambiguity
   for subject-less requests instead of inventing one.
5. **Engine independence:** the AI owns *understanding* fields (topic,
   language, difficulty, subtopics, purpose, audience, region, natural
   languages, formats, quality profile). Query generation, provider
   selection and budgets are re-derived deterministically from those fields,
   so execution never depends on the AI vendor.

## The JSON contract

`NLU_JSON_SCHEMA` (datafactory/agent/nlu/schema.py) — 17 fields:

| field | type | notes |
|---|---|---|
| `topic` | string ≤200 | required unless `needs_clarification` |
| `domain` | enum | programming, gk, math_science, history, educational, qa, technical_docs, conversational, reasoning, instruction, general |
| `programming_language` | string ≤40 | lowercased |
| `difficulty` | array | levels or range strings ("beginner_to_advanced" auto-expanded, reversed ranges normalized) |
| `subtopics` | 1–20 × ≤80 chars | deduplicated |
| `content_types` | enum array | explanations, coding_examples, coding_questions, answers, questions, exercises, tutorials, documentation, mcq, facts |
| `purpose` / `audience` / `region` | string ≤120 | only what the request says |
| `natural_languages` | BCP-47-ish codes | content language, not instruction language |
| `requested_formats` | enum | jsonl, json, csv, txt, parquet |
| `target_size` | string ≤20 | parsed with the engine's size parser |
| `quality_profile` | low/balanced/high | high → strict verification |
| `confidence` | 0..1 | below `ai.min_confidence` → recorded fallback |
| `needs_clarification` + `clarification_question` | bool/string | only when no subject is inferable |
| `assumptions` | ≤10 strings | disclosed in `plan.assumptions` |

Models are told to extract **only what the request says**; defaults they
genuinely need go into `assumptions` and are surfaced verbatim in the plan.

## Configuration

```yaml
planner_mode: auto            # auto | ai | deterministic
ai:
  enabled: true               # false (default) → deterministic planner, recorded
  provider: openai_compat     # openai_compat | ollama | anthropic
  model: gpt-4o-mini          # e.g. qwen2.5:14b for ollama (local)
  base_url: ""                # empty = provider default; point at vLLM/LM Studio
  api_key_env: DATAFACTORY_API_KEY
  timeout_seconds: 45
  max_retries: 2
  max_tokens: 1200
  temperature: 0.1
  min_confidence: 0.5
  cache: true                 # nlu_cache.json in the workdir (atomic, bounded)
  prompt_version: "2026.12"
```

CLI: `--planner auto|ai|deterministic` on `run` and `plan` overrides
`planner_mode`. Env vars follow the generic rule:
`DATAFACTORY_AI__MODEL=…`, `DATAFACTORY_PLANNER_MODE=ai`, …

Local models (no API, no data egress): install
[Ollama](https://ollama.com), `ollama pull qwen2.5:14b`, then set
`provider: ollama`, `model: qwen2.5:14b` — or any OpenAI-compatible local
server (vLLM, LM Studio, llama.cpp) via `openai_compat` + `base_url`.

## Deterministic fallback (also the offline understanding layer)

The rules planner is hardened, disclosed and independently evaluated:

- spelling correction for near-miss vocabulary (difflib, whole-word,
  ≥0.86 similarity, curated vocabulary incl. `pyton`, `pyhton`,
  `javascrip`, `beginers`, `advnaced`, `intermidiate`) — **every
  correction is disclosed in `plan.notes`**;
- difficulty synonyms (`fundamentals`, `basics`, `novice` → beginner),
  ranges (`beginner to advanced`, `novice to advanced`,
  `beginners then advanced`, `शुरुआत से उन्नत तक`) expanded to the ordered
  level list;
- Hindi Devanagari requests are transliterated word-by-word into the
  English pipeline (the original request and `instruction_language: "hi"`
  are preserved); romanized Hinglish (`mujhe … chahiye`, `banao`,
  `sawal jawab`) is normalized the same way;
- subject-word priority over record-shape words (`physics questions` is a
  physics dataset; `indian history sawal jawab` a history dataset);
- ML taxonomy, history/polity domain, MCQ/trivia/FAQ detection, coding
  problems/solutions phrasing, "high quality" → strict profile (disclosed).

## Evaluation

`tests/test_nlu_corpus.py` holds a **132-instruction corpus** (English
programming, difficulty variants, content types, GK/geography/India,
Hindi Devanagari, romanized Hinglish, spelling variants, ambiguous /
incomplete requests, sizes/formats/regions). Metrics live in
`benchmarks/results/nlu-corpus.json` (regenerate:
`python benchmarks/bench_nlu.py`). The ambiguous subset additionally pins
that subject-less requests are **flagged, never invented**
(`missing_topic`).

`test_ai_mapping_layer_on_representative_cases` exercises the
schema→plan mapping with a scripted provider; this measures the mapping
code, not a model.


---

## v0.8: the local layered NLU (no API key, no model download)

`datafactory/agent/nlu/local/` is an **NLP/NLU rule-and-lexicon system**. It is
not a language model and is never described as one. Layers:

| Layer | Module | What it does |
|---|---|---|
| L1 | `langid.py` | Unicode script (Devanagari), romanized-Hindi lexicon -> `hi-Latn`, English function words; optional fastText `lid.176.ftz` (compact only) or langdetect when installed |
| L2 | `tokens.py` | normalization, tokenization, conservative lemmatization, whole-word spelling correction (**disclosed**), phrase + fuzzy matching (RapidFuzz when present, difflib fallback), optional spaCy backend detection |
| L3 | `ontology.py` | 22 versioned topics with aliases/subtopics/exclusions, `ONTOLOGY_VERSION = 2026.12.1` |
| L4 | `slots.py` | task, topic, programming language, difficulty spans, content types, size, natural languages, region, quality, purpose, exclusions - each with confidence + evidence |
| L5 | `understander.py` | assembles the v0.7 JSON contract and validates it; low confidence -> clarification, never a silent guess |

Modes: `planner_mode` = `auto` (AI if `ai.enabled`, else local NLU), `local`,
`ai`, `deterministic` (raw regex planner, still available and labelled as a
fallback). `plan.planner_meta` records `mode`, `layers_used`, `models_used`,
`field_confidence`, `assumptions`, `ambiguities`, `llm_used`.

### Evaluation

`python benchmarks/nlu_eval.py` measures the local NLU on
`data/nlu_requests.jsonl` (236 rows: 64 train / 63 dev / 89 test / 20 stress;
60 hand-authored, 156 from disclosed template frames). Nothing is trained, so
no test leakage is possible; splits exist for a future learned layer.

Measured (2026-12-25, this repository):

- held-out **test**: request exact accuracy **1.000**, topic F1 1.000,
  difficulty micro-F1 1.000, clarification accuracy 1.000
- **stress** (phrasings the rules were not written against): **0.950**
- known miss: a corrupted mixed-script token (`पायथऩ0n`) does not resolve

These are conformance/robustness numbers for authored fixtures. They are not a
claim of general language understanding, and they are not LLM benchmarks.
