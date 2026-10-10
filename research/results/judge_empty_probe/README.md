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

## Impact on reported numbers (original eval files untouched; corrected 2026-10-10)

**Correction (user directive, 2026-10-10).** The table below replaces the earlier draft table,
which was wrong: it used a per-file "valid" denominator (1086 for R1, dropping samples) and
reported the forced-0 deltas in the wrong direction (forcing judged-1 empty answers to 0 can
only *lower* accuracy). Corrected rule:

- **Denominator fixed at 1091 for every system — no sample is deleted.**
- Only change: rows with **GT answerable + empty/whitespace `predicted_answer` + `score=1`**
  have their score forced to **0**.
- `score=-1` rows (judge output unparseable) are counted as **incorrect** and stay in the
  denominator — identical to the treatment in the original reports (original accuracy was
  always `count(score==1) / 1091`). See "score=-1 handling" below.

| system | correct before | correct after | denominator | acc before | acc after | Δ | flips |
|---|---|---|---|---|---|---|---|
| DocMemo (T002 R1) | 776 | 766 | 1091 | 71.1% (71.13%) | **70.2% (70.21%)** | −0.92 pp | 10 |
| SimpleDoc+ legacy (T002 R2) | 811 | 811 | 1091 | 74.3% (74.34%) | **74.3% (74.34%)** | 0.00 pp | 0 |
| SimpleDoc official (T003) | 775 | 761 | 1091 | 71.0% (71.04%) | **69.8% (69.75%)** | −1.28 pp | 14 |

Empty-PA-on-answerable row counts per file (unchanged from the draft table, now on all 1091
rows): R1 = 22 (10 scored 1 → flipped, 12 already 0), R2 = 0, T003 = 24 (14 → flipped,
10 already 0). R1 additionally has 5 pipeline-error rows ("Document QA model failed after 3
attempts", no `predicted_answer` field, already `score=0`) — they are neither empty-answer
judge errors nor affected by the correction; they stay in the 1091 denominator.
The remaining empty-PA rows are "Not answerable" GT items where score 1 is legitimate.

Conclusions under the corrected numbers:

- The DocMemo-vs-official-SimpleDoc comparison shifts from 71.1 vs 71.0 (+0.09 pp) to
  70.2 vs 69.8 (+0.46 pp) — still a tie within the ±2.5 pp CI; **T003's "no advantage"
  conclusion is unchanged.**
- SimpleDoc+ legacy (74.3%) is unaffected (it never produced an empty answer on an
  answerable question) and its advantage over both systems *grows* slightly
  (+4.13 pp over DocMemo, +4.59 pp over official SimpleDoc).

Reproduce: `python3 research/results/judge_empty_probe/compute_corrected_accuracy.py`
→ `corrected_metrics.json` (includes the per-item flip list). No API calls; operates on the
committed eval jsonl only.

### score=-1 handling (3 rows, one per eval file)

Each file has exactly one `score=-1` row — `evaluate_responses.py` assigns −1 when the judge
reply cannot be parsed as `{"binary_correctness": 0|1}`. In all three cases the judge's raw
output is a truncated JSON literal (`{"binary_correctness`, `{"binary_correctness":`,
`{"binary`) with `error=None`; the predicted answers are non-empty but degenerate
(scratchpad/reasoning text that leaked into the answer field, e.g. the Bergen "WC" map
question and the SnapNTell QA-pairs question):

| file | doc | GT | predicted_answer |
|---|---|---|---|
| `full_R1_eval_gpt41.jsonl` | Bergen-Brochure-en-2022-23.pdf | 19 | `<scratchpad>…` (reasoning text) |
| `full_R2_eval_gpt41.jsonl` | finalmediafindingspdf-…-conversion-gate02_95.pdf | Not answerable | `` ` option because…`` (reasoning text) |
| `sd_official_eval_gpt41.jsonl` | SnapNTell.pdf | 71980 | `` ` for the final response…`` (reasoning text) |

Treatment in both the original and corrected numbers: **counted as incorrect (contribute 0 to
the correct count) and retained in the 1091 denominator.** None of the three qualifies for the
empty-PA→0 correction (predicted answers are non-empty), so the correction does not touch
them; their handling is therefore unchanged between "before" and "after".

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
