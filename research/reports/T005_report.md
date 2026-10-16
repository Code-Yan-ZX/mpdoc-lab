# T005 Report — Contrastive page summaries vs normal short summaries (user-directed, 2026-10-11)

> 2026-10-16 recount: count only `score == 1`; keep all 1091 rows and count `-1` as wrong.
> Baseline **665/1091=60.95%**, treatment **645/1091=59.12%**, paired p=0.177.
> Historical percentages below subtracted parse failures and deduplicated question keys.
> See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE
- Commit of code used: a47ddfa (src/t005/gen_contrastive_summaries.py v2, src/t005/run_contrastive_pipeline.py, scripts/t005_selection_metrics.py, scripts/t005_chain_sharded.sh)
- GPUs used / wall time: GPU0 (vLLM Qwen3.5-9B) — gen 0.6 h (3 shards × ~2.6 h pipeline, overlapped with T006/T007 on GPU1/2)

## SUMMARY

Idea 1 ("让页面摘要保留这页和其他候选页有什么不同"): for every question's top-30 candidate
pages (same cached ColQwen candidates as R2), a difference-lead was generated per page
(how this page differs from the other candidates), number-guarded against hallucination, and
composed with the original summary under the original per-page character budget (realized
0.97×). The UNMODIFIED legacy pipeline then ran on these summaries with R2's exact config.
Result: **selection barely moved and accuracy did not improve** — GT-coverage delta +0.04 pts
(57↑/57↓/730 same of 844), accuracy 58.72% vs baseline 60.73% (91W/111L, p=0.18, n.s.).
The contrastive-lead treatment is a null result at this budget.

## RESULTS

deepseek-flash judge (max_tokens 4096), full 1091 (paired n=1090):

| metric | baseline (R2) | contrastive | paired test |
|---|---|---|---|
| accuracy all | 60.73% | 58.72% | 91W/111L, p=0.18 |
| accuracy NA (244) | 52.46% | 53.28% | 27W/25L, p=0.89 |
| accuracy answerable (846) | 63.12% | 60.28% | 64W/86L, p=0.086 |
| GT coverage of selected pages | 82.5% | 82.6% | Δ+0.0004, 57↑/57↓/730= (n=844) |
| hit-rate ≥1 GT page | 88.2% | 88.5% | - |
| selection precision | 39.7% | 40.5% | - |
| top-30 ceiling (GT in candidates) | 94.1% | 94.1% | - |

Files: `research/results/T005/contrastive_summaries.jsonl` (treatment), `contrastive_results.json`
(merged shards, 1091), `contrastive_eval_deepseekflash.jsonl`, `R2_eval_deepseekflash.jsonl`
(baseline arm re-judged), `selection_metrics.json`, `selection_rows.jsonl` (per-sample for case
analysis). Reproduce: `scripts/t005_chain_sharded.sh` (gen → 3 pipeline shards → merge → judge →
selection metrics).

## DEVIATIONS

- Treatment design v2: free-form contrastive REWRITES failed smoke tests (body deletion to 25-40%
  of budget, invented numbers like "+27 points" from "more than double"). Final treatment =
  generated diff-LEAD (≤3 sentences) prepended to the ORIGINAL summary, budget-capped by
  trimming the original's untagged prose tail (tag blocks for tables/figures preserved 20/20).
  Isolates organization-of-information, not new-information acquisition (no page images read).
- Baseline arm = T002 R2 results reused, not re-run (byte-identical config and code path; saves
  ~6 GPU-h). Both arms judged under deepseek-flash for this comparison.
- 7/1091 questions had no contrastive summary (lead JSON parse failures, 0.6%) → fell back to
  baseline summaries (fallbacks logged per shard: 3+2+2).
- Number-guard dropped 3080 lead sentences (11.1% of leads contained a number absent from the
  candidate corpus); budget truncation touched 25917/27766 page summaries (prose tail only).
- Pipeline ran as 3 shards sharing the GPU0 vLLM server (user-directed speedup); merged by
  input-key dedupe (1091 unique).

## ANOMALIES

- All 7 generation failures are JSON-parse failures on docs with very long candidate summaries
  (e.g. dr-vorapptchapter1emissionsources…_95.pdf ×3, NIKE_2021_10K, AMAZON_2017_10K).
- Contrastive arm accuracy is 2 pts WORSE (n.s.). See OWN ANALYSIS.

## OWN ANALYSIS

Two facts together say the mechanism, as operationalized, does not bite: (1) selection coverage
is statistically identical — the retrieval LLM was already extracting the differentiating
details from the baseline summaries (they contain the years/numbers; the lead merely moves them
to the front), and (2) the small negative accuracy drift is consistent with the treatment being
a slight perturbation (prose-tail trimming touched 93% of pages) rather than an improvement.
The hypothesis "候选页摘要缺少区分信息" is not supported at this budget: the failure mode of
selection is not missing differentiation in summaries — the 94.1% ceiling vs 82.5% realized
coverage gap lives in the retrieval LLM's ranking choice, not in summary content. Next levers,
in expected-value order: (a) selection-focused supervision (train/prompt the retrieval LLM on
confusion pairs extracted from GT misselections in selection_rows.jsonl), (b) image-grounded
contrastive summaries (the lead generator never saw the pages — genuinely NEW differentiating
detail, e.g. which year a chart covers, is often only visible in the image), (c) T006-style
allocation applied to selection itself.

## QUESTIONS

- Is the image-grounded contrastive variant (b) worth a full run (~6-8 GPU-h), given (a) is
  cheap and the current evidence points at ranking behavior rather than summary content?
