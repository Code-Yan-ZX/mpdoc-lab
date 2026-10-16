# T007 Report — Document-summary swap/remove diagnostic (user-directed, 2026-10-11)

> 2026-10-16 recount: retain all 1061 eval rows and count only `score == 1`:
> control/swap/none = **666/666/672 correct = 62.77/62.77/63.34%**.
> Historical percentages below mix parse-failure subtraction and question-key deduplication.
> The diagnostic concerns QA document summaries with fixed images, not retrieval summaries.
> See [current review](EXPERIMENT_REVIEW.md).

- Status: DONE
- Commit of code used: a47ddfa (src/t007/run_summary_swap_diag.py, scripts/t007_flip_analysis.py)
- GPUs used / wall time: GPU1 (vLLM Qwen3.5-9B, port 8010) / ~4.5 h run + ~4 min judging

## SUMMARY

Diagnostic (idea 3): fix the ORIGINAL QA inputs (doc, question, selected pages from T002 R2)
and only change the `<document_summary>` field of the QA prompt: **control** = fresh call with
R2's own summary (noise floor), **swap** = summary of a different document, **none** = removed.
Result: the retrieval-stage document summary has **no measurable effect on QA correctness**.
Removing it entirely is if anything slightly *better* (+1.2, n.s.); poisoning it with another
document's summary costs nothing (−0.4…+0.4, n.s.). The fresh control call agrees with the
original R2 run on 89.7% of judge scores — the QA stage is nearly deterministic.

## RESULTS

deepseek-flash judge (max_tokens 4096, add_notanswerable), n=1061 (30 samples skipped: empty
page set):

| condition | acc all | acc NA (n=237) | acc answerable (n=823) | paired vs control |
|---|---|---|---|---|
| control (fresh, own summary) | 62.11% | 52.32% | 65.01% | - |
| swap (other doc's summary) | 62.49% | 51.05% | 65.86% | 77↑/72↓ (p=0.78 NA: 24/27) |
| none (removed) | 63.34% | 52.74% | 66.46% | 75↑/66↓ (p=0.35; NA 24/25 p=1.0) |

Raw answer text flips under swap/none in ~97-98% of cases (legacy answers are long
scratchpad-riddled strings, so text-level churn is expected) but score-level changes are
symmetric noise (≈7% up / ≈7% down), no systematic damage.
Noise floor: control-vs-original-R2 judge agreement 952/1061 (89.7%).
Files: `research/results/T007/swap_diag_results.jsonl`, `diag_{control,swap,none}_eval_deepseekflash.jsonl`,
`flip_analysis.json`. Reproduce: run `src/t007/run_summary_swap_diag.py` (resumable), judge
per-condition results files as in `scripts/t007_finalize.sh`, then `scripts/t007_flip_analysis.py`.

## DEVIATIONS

- 30/1091 samples skipped (no usable relevant_pages in R2 results → nothing to fix).
- Page texts are empty for ALL conditions, matching R2 exactly (text_doc/ does not exist on
  this server; legacy reasoning agent silently fell back to empty PAGE_TEXT — verified by
  code path). So the diagnostic holds the R2 condition faithfully, but "summary vs no summary"
  was only tested in the no-page-text regime.
- Judged with deepseek-flash (max_tokens 4096) per standing directive; NOT comparable to
  GPT-4.1-scale numbers from T002/T003.

## ANOMALIES

- none beyond the skipped samples above; 0 API errors in 3×1091 QA calls.

## OWN ANALYSIS

Strong negative result with two implications. (1) The QA stage ignores the retrieval-stage
document summary — under this pipeline (9 page images + no page text), answers are driven by
the page images alone; the summary neither helps nor poisons. Any "summary misled the answer"
hypothesis should target the SELECTION stage (where summaries are the only signal), not QA.
(2) This clears a confound for T005: contrastive summaries can only affect accuracy through
page selection (and the doc-summary byproduct is inert), so selection metrics are the right
primary endpoint there. Follow-up worth 1 GPU-hour: re-run `none` on the PLUS pipeline (which
injects dense PAGE_TEXT) — the summary may matter when page text is present, because the
summary then disambiguates between text and images rather than being the only context.

## QUESTIONS

- none
