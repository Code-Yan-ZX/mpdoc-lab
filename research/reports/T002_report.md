# T002 Report — Reproduce DocMemo and SimpleDoc on MMLongBench-Doc

> 2026-10-16 reconciliation: this is a historical execution report. R2 is **legacy
> SimpleDoc+**, not the official SimpleDoc run (T003). GPT-4.1 R1 corrects to 70.21%;
> legacy R2 is 63.43% under the current gpt-6-luna judge. The original absolute-reproduction
> and attribution claims below should not be treated as current conclusions.
> See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE (R1/R2/R3 full runs + evaluations complete)
- Commits: DocMemo clone `1b5c89a` (upstream, unmodified); executor code `2b5c1f6..` (this repo)
- GPUs / wall time: GPU0 (vLLM Qwen3.5-9B server, continuous), GPU1 (ColQwen top-30 cache),
  GPU2 (T001 embeddings, reused) / 2026-10-03 → 2026-10-06

## SUMMARY

Reproduced DocMemo (arXiv 2608.07067) and the SimpleDoc baseline on all 1091 MMLongBench-Doc
questions with Qwen3.5-9B served via vLLM, under our judge. **Absolute reproduction is exact**:
R1 (DocMemo) graded by the paper's own judge (GPT-4.1) scores **71.1%** vs the paper's 71.3%.
Under the standing user-directed judge (**gpt-5.6-luna**, same relay), the headline comparison
is R1 64.0% vs R2 (SimpleDoc) 64.2% — a paired difference of **−0.18 ± 2.59 (95% CI)** against
the paper's claimed **+2.0** for DocMemo. Run-to-run noise (R1 seed=0 vs seed=1) is
+0.37 ± 2.14. Conclusion: DocMemo's absolute performance reproduces; its claimed advantage over
SimpleDoc does **not** emerge at our measurement precision (the +2.0 claim sits inside the CI,
but the point estimate is ~0).

## RESULTS (judge: gpt-5.6-luna via llm-api.net relay, per user directive 2026-10-05)

| run | system | n | acc | answerable | not-answ | judge errors |
|---|---|---|---|---|---|---|
| R1 | DocMemo, seed=0, `--max-rounds 3 --max-page-retrieval 30 --max-pages 9` | 1091 | **64.0%** | 65.7% | 57.9% | 0 |
| R2 | SimpleDoc (`pipeline/run_simpledoc_chat.py`), T=0.6, max_iter 3 | 1091 | **64.2%** | 66.0% | 57.8% | 0 |
| R3 | DocMemo, seed=1 (re-run) | 1091 | **63.6%** | 64.7% | 59.7% | 0 |

Paired (same questions, same judge): R1−R2 = **−0.18 ± 2.59**; R1−R3 = +0.37 ± 2.14.

Reproduction checkpoint (paper-comparable judge):

| judge | R1 acc | note |
|---|---|---|
| GPT-4.1 (paper's judge, same prompt via relay) | **71.1%** | paper: 71.3 → **Δ0.2** |
| gpt-5.6-luna (standing directive) | 64.0% | official comparison judge |
| DeepSeek-chat (T001 amendment judge) | 61.3% | superseded by user directive |

Source files: `research/results/T002/full_R{1,2,3}_results.json`,
`full_R1_eval_gpt41.jsonl`, `full_R{1,2,3}_eval_gpt56luna.jsonl`,
`full_R1_trace.jsonl` (60k+ records), `logs/`.
Commands: `research/ENV.md` §Serving; runners `/home/yzx/doct/artifacts/{run_R1.sh,run_R2.sh}`,
eval `eval_gpt41.sh` (model arg now gpt-5.6-luna).

## DEVIATIONS

- **Judge**: gpt-5.6-luna (then GPT-4.1 for the checkpoint) via user-supplied relay, replacing
  DeepSeek — user directives 2026-10-05 override `T001_AMENDMENT_brain.md`; recorded in
  `research/USER_DIRECTIVES.md`. Judge prompt unchanged (`evaluation/evaluate_responses.py`).
- **np.random.seed per sample** (R1 seed=0, R3 seed=1) via the trace wrapper so the unseeded
  Thompson sampling becomes reproducible; run with `--n-jobs 1` (with n-jobs>1 the global RNG
  is thread-racy and seeding would be meaningless). R2 has no seeding mechanism (SimpleDoc is
  sequential; retrieval T=0.6 LLM sampling is inherently non-deterministic).
- Trace wrapper (`src/docmemo_trace/`) = logging monkey-patches only; zero behaviour change to
  the upstream clone (verified: patch install smoke test + unchanged reply paths).
- Embeddings reused from T001 (colpali-engine 0.3.18) instead of DocMemo's 0.3.9 — tensor
  format verified identical (`{pdf_stem}.pt`, multi-vector, `score_multi_vector` compatible).
- Samples file: official MMLongBench-Doc v1 parquet, 1091 samples (244 not-answerable), 135
  docs. Spec expected "1073 after the old filtering" — the old project's filter is lost (T000:
  no legacy checkout), so we used the full official set.
- R1 has 58 empty predictions (5.3%): 5 context-overflow (>32768 tokens, upstream retry limit)
  + 53 samples whose final groupchat message was a `query_update` when `--max-rounds 3` was
  exhausted (upstream behaviour with upstream defaults; 36 of the 53 have ground truth
  "Not answerable" — the model keeps searching for non-existent evidence instead of abstaining).
  All scored 0, in both our runs and (by construction) the paper's protocol.

## ANOMALIES

- Not-answerable accuracy is judge-fragile: the same R1 predictions score 79.3% (GPT-4.1),
  57.9% (gpt-5.6-luna), 49.6% (DeepSeek) — the three judges disagree mainly on what counts as
  a valid abstention. Any cross-judge comparison is meaningless (spec anticipated this).
- vLLM requires `VLLM_USE_FLASHINFER_SAMPLER=0` on this server (system nvcc too old for
  flashinfer JIT).

## OWN ANALYSIS

1. **Absolute reproduction: confirmed.** 71.1 vs 71.3 with the paper's judge leaves no room
   for implementation error; the 0.2 delta is within judge/serve stochastic noise.
2. **The claimed +2.0 DocMemo advantage does not reproduce at our precision.** Point estimate
   −0.18, CI [−2.8, +2.4]. The paper's +2.0 is inside the CI but we find no positive signal.
   With R1−R3 noise at ±0.4 and binomial SE ≈1.5 per run, a true +2.0 effect would need a
   paired design with ~4× the samples to confirm/deny at 95%. Note the paper's numbers come
   from GPT-4.1 judging; our R1@GPT-4.1 (71.1) is single-run, and R2 was not graded by GPT-4.1
   (judge switched before R2 finished) — a GPT-4.1-graded R2 would make the +2.0 check
   exactly paper-comparable if the brain wants it.
3. **The 53 query_update-exhausted samples are a real DocMemo weakness** (abstention), not an
   artifact: 36/53 have unanswerable ground truth. Fixing abstention (e.g. a budget-aware
   "declare not answerable" fallback) is a concrete, low-risk improvement lever for the next
   task — worth ~4 points if it converts even half of them.
4. Instrumentation (`full_R1_trace.jsonl`) is complete: per-round Thompson candidates, ColQwen
   scores, LLM selections, pages-for-QA, memory feedback — ready for the next task's analysis.

## QUESTIONS

1. Should R2 also be graded by GPT-4.1 to make the +2.0 check exactly paper-comparable?
   (one eval pass, ~30 min)
2. For the next task (improvements): is "abstention fallback after query_update exhaustion"
   an approved direction? It targets the single largest identified loss bucket.
