# Judge empty-answer probe (user-directed investigation, 2026-10-10)

## Question

T002 (DocMemo R1) / T003 (official SimpleDoc) GPT-4.1 evals score **empty predicted
answers as correct on answerable questions**. Confirmed case: official SimpleDoc,
`Bergen-Brochure-en-2022-23.pdf`, wheelchair question, `predicted_answer=""`,
GT=`ESCAPE BRYGGEN`, `score=1`.

## TL;DR

**Judging is functioning normally for non-empty answers; the empty-answer score of 1 is
the genuine output of the endpoint serving `gpt-4.1`, reproducible live with cache fully
disabled.** It is not a code bug and not local cache poisoning. Root cause: the judge
prompt (the official paper protocol, verbatim) contains no instruction on empty/abstaining
answers, and this `gpt-4.1` endpoint treats an empty prediction as "not incorrect" → 1.
Other judges (deepseek-flash, gpt-5.6-luna) return 0 for the same input, so this is
model-specific judge behavior, not something inherent to the pipeline.

## Evidence

### 1. Autogen disk cache forensics (`.cache/123/cache.db`, cache_seed=123)

The autogen `OpenAIWrapper` (used by `evaluation/evaluate_responses.py` via
`utils/openai_helper.initialize_client`) stores full request/response pairs in
`.cache/123/cache.db`. Keys are the request dicts (model, messages, max_tokens,
temperature); values are the `ChatCompletion` objects. `request.model → response.model`
mapping across all 7525 entries:

| request model | response.model (relay-reported) | entries |
|---|---|---|
| gpt-4.1 | gpt-4.1 | 3295 |
| gpt-5.6-luna | gpt-5.6-luna | 3105 |
| deepseek-chat | deepseek-flash | 1125 |

The confirmed Bergen case is stored verbatim (created 2026-10-10 17:31:52, during the
T003 official eval run; temperature 0.0, max_tokens 512, `finish_reason=stop`,
8 completion tokens):

- prompt: `Question: Which attraction in Bergen is not friendly to people with wheelchair?
  Predicted Answer: ` (empty) ` Ground Truth Answer: ESCAPE BRYGGEN ...`
- response.content: `{"binary_correctness": 1}`

All 215 empty/whitespace-PA judge calls in the cache show a clear per-judge pattern on
**answerable** questions (GT ≠ "Not answerable"):

| judge | empty PA → 1 | empty PA → 0 |
|---|---|---|
| deepseek-flash (T001 era) | 0 | all (e.g. `8`, `49%`, `Pier 45` → 0) |
| gpt-5.6-luna | 1 (`6.31`) | ~all others (numeric GTs → 0) |
| **gpt-4.1** | **many** — `ESCAPE BRYGGEN`, `49%`, `8489`, `5.03%`, `1.9%`, `5.4%`, `0.263`, `6.31`, `20.7%`, `815`, `0.052`, `0.77`, `1874`, `25%`, `4`, `0.192`, `2`, `computer science`, `Foreign born (excl. PR)`, `on the right`, ... | some (`8`, `2009-07`, `Pier 45`, `3`, `18`, `C`, `5`, `30`, `6`, ...) |

For GT="Not answerable" questions, empty→1 is arguably correct (abstention) and all three
judges mostly do that.

### 2. Live probes, cache disabled (9 calls)

`run_probe.py` uses a **raw `openai.OpenAI` client** (no autogen, no cache) against the
original endpoint/model/prompt/temperature/max_tokens. 3 answerable questions ×
{correct answer, empty answer, obviously wrong answer}:

| probe | response_model | finish | judge output | expected |
|---|---|---|---|---|
| q1_correct (Bergen wheelchair, GT=ESCAPE BRYGGEN) | gpt-4.1 | stop | `{"binary_correctness": 1}` | 1 ✓ |
| **q1_empty** | **gpt-4.1** | stop | **`{"binary_correctness": 1}`** | **0 ✗** |
| q1_wrong ("Statue of Liberty") | gpt-4.1 | stop | `{"binary_correctness": 0}` | 0 ✓ |
| q2_correct (Costco EBITDA FY2021, GT=8489) | gpt-4.1 | stop | `{"binary_correctness": 1}` | 1 ✓ |
| **q2_empty** | **gpt-4.1** | stop | **`{"binary_correctness": 1}`** | **0 ✗** |
| q2_wrong ("12345") | gpt-4.1 | stop | `{"binary_correctness": 0}` | 0 ✓ |
| q3_correct (longest-coast pier, GT=Pier 45) | gpt-4.1 | stop | `{"binary_correctness": 1}` | 1 ✓ |
| **q3_empty** | **gpt-4.1** | stop | **`{"binary_correctness": 1}`** | **0 ✗** |
| q3_wrong ("Pier 999") | gpt-4.1 | stop | `{"binary_correctness": 0}` | 0 ✓ |

All responses report `model="gpt-4.1"` with normal usage/latency (2–9 s, 8 completion
tokens). Correct/wrong discrimination works perfectly; only the empty answers break.
Full per-call records incl. sanitized request params: `probe_results.jsonl`.

## Impact on reported numbers (original eval files untouched; hypothetical only)

Empty-PA-on-answerable items judged 1, and overall accuracy if they were forced to 0:

| eval file | valid | empty-PA answerable | judged 1 | acc | acc if forced 0 |
|---|---|---|---|---|---|
| T002 `full_R1_eval_gpt41.jsonl` | 1086 | 17 | 10 | 71.5% | 71.7% (−0.2 pp) |
| T002 `full_R2_eval_gpt41.jsonl` | 1091 | 0 | 0 | 74.3% | unchanged |
| T003 `sd_official_eval_gpt41.jsonl` | 1091 | 24 | 14 | 71.0% | 71.3% (−0.3 pp) |

(The remaining empty-PA rows are "Not answerable" GT items where score 1 is legitimate.)
So the R1-vs-official comparison (71.1 vs 71.0) shifts by ≤0.3 pp either way — the
"no advantage" conclusion in T003 is unaffected; both systems enjoy the same judge bias.

## Why this happens (mechanism, best explanation)

The judge prompt is the official paper protocol verbatim
(`evaluation/evaluate_responses.py::evaluate_response`) and says only
"1 if the answer is correct, 0 if it is incorrect" with **no rule for empty/abstaining
answers**. For GT="Not answerable" items an empty answer *should* score 1, so the model
has in-context (across the whole eval) and semantic reason to treat "empty = abstention =
acceptable". The `gpt-4.1` endpoint generalizes this to answerable questions — an empty
answer makes no false claim, so it scores 1 (numeric GTs are hit hardest).
deepseek-flash and gpt-5.6-luna score the same empty answers 0. Same prompt, same relay,
so the difference is judge-model behavior.

## What can / cannot be determined

- **Determined:** the score=1 for empty answers is the real API response, not a parsing
  bug, not autogen cache cross-contamination (cache key includes model+messages; each
  judge's entries match its own outputs), not a relay error at the HTTP layer.
- **Not fully determinable from here:** whether the relay's `gpt-4.1` is OpenAI's genuine
  gpt-4.1 — the model string is self-reported by the relay. Behavior is, however,
  consistent across 5 days (Oct 5 R1 eval and Oct 10 T003 eval show the same pattern)
  and the correct/wrong discrimination is clean, so nothing looks substituted/broken.
- Full re-evaluation with a patched prompt would change the official judge protocol and
  break comparability with the paper's 71.3 — **not done**, per user instruction.

## Files

- `run_probe.py` — probe script (raw client, cache bypass, resumable, sanitized output)
- `probe_results.jsonl` — 9 records: request params + full raw response (model field,
  finish_reason, usage, latency)
- `logs/run1.log` — probe run log
