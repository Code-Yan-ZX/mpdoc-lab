# T010 — SimpleDoc+ ablation: retry ON/OFF × 9-page-cap ON/OFF (user-directed 2026-10-14)

- Type: user-directed (verbatim in `USER_DIRECTIVES.md` 2026-10-14)
- Judge: **gpt-6-luna** (llm-api.net relay, `evaluation/evaluate_responses.py`)
- Backbone / config: identical to T002-R2 (`/home/yzx/doct/artifacts/run_R2.sh`):
  Qwen3.5-9B vLLM, DocMemo summaries (`$ARTIFACT_ROOT/mmlb/qwen35_9b/summaries`),
  precomputed ColQwen candidates (`data/MMLongBench/query_top_pages/top_pages_k30_full.json`),
  T=0.6 retrieval, max_iter 3, dpi 150, 1091 questions. **Only the two toggles change.**

## DESIGN

2×2, both factors on the legacy SimpleDoc+ runner `pipeline/run_simpledoc_chat.py`:

| arm | call retries | QA page cap | status |
|---|---|---|---|
| A0 | 3 (on) | 9 (on) | **exists**: `research/results/T002/full_R2_results.json`, eval `full_R2_eval_gpt6luna.jsonl` = 63.43 |
| A1 | 1 (off) | 9 (on) | run |
| A2 | 3 (on) | 0 = off | run |
| A3 | 1 (off) | 0 = off | run |

- "retry off" = `max_retries 3 → 1` in `agent/retriever_agent.py` + `agent/reasoning_agent.py`
  (plumbed via new CLI flag `--max_call_retries`, default 3 ⇒ A0 unchanged).
- "cap off" = existing semantics `--max_pages 0` (already honored: cap only applies if >0).
- Smoke: 20 questions × all three new arms, judge spot-check, before full launch.

## ANALYSIS (deliverable = "已有提升从哪里来")

- Paired deltas with 95% CI + McNemar: A0−A1 (retry effect), A0−A2 (cap effect), A0−A3,
  A2−A3 (interaction). Empty-answer counts per arm (retry's main claimed mechanism).
- Combine with T004 (summary density / GT-coverage attribution) into one explanation section
  under the gpt-6-luna judge; do NOT mix GPT-4.1 numbers into the deltas.

## RULES

- Resumable per-sample jsonl; watchdog relaunch; GPUs freed when done.
- Any deviation → `## DEVIATIONS` in report.
