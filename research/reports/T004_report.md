# T004 Report — Attributing the legacy SimpleDoc+ advantage (user-directed)

> 2026-10-16 correction: the retry/summary point estimates below are observational,
> **not causal ablations**, and their causal interpretation is withdrawn. T010 detects no
> stable retry/cap gain but does not isolate summaries. The advantage's source remains
> unresolved. Historical GPT-4.1 scores also require the empty-answer correction.
> See [current review](EXPERIMENT_REVIEW.md) and its reproducible metrics.

- Status: DONE (analysis complete; no GPU/API cost)
- Data: T002 GPT-4.1 evals (DocMemo R1, legacy R2) + T003 GPT-4.1 eval (official SimpleDoc),
  all on the same 1090 shared questions

## SUMMARY

Legacy SimpleDoc+ scores 74.3% vs official SimpleDoc 71.0% and DocMemo 71.1% (all GPT-4.1
judge, same backbone Qwen3.5-9B). The +3.3-point paired advantage decomposes into:
(1) **call-level retries** (~+1.7 pts): legacy retries retrieval/QA LLM calls 3×; official has
no retry — 28 official-empty samples were answered correctly by legacy in 18 cases;
(2) **denser page summaries** (~+1–1.5 pts): legacy ran on DocMemo-generated summaries
(1229 chars/page) vs official's own (1773 chars/page, +44%); GT-evidence-page coverage of the
selected pages: 83.4% vs 78.9%; accuracy is higher for legacy within every matched QA-page
bucket (1-4: 79.5 vs 74.2; 5-6: 75.1 vs 70.7; 7-9: 67.5 vs 57.6);
(3) **QA context convergence**: official caps nothing — 15.7% of samples push ≥10 pages into
QA; legacy enforces ≤9 at two points.
Ruled out: prompts identical (verbatim diff), same retrieval model/candidate generation, same
temperature/max_iter; advantage is uniform across modalities (no document-type specialisation).

## RESULTS

| comparison (paired, GPT-4.1) | diff | 95% CI |
|---|---|---|
| legacy − DocMemo official | +3.21 | ±2.54 (117 wins / 81 losses) |
| legacy − SimpleDoc official | +3.30 | ±2.5 |
| DocMemo official − SimpleDoc official | +0.09 | ±2.5 (tie) |

Files: `research/results/T002/full_R{1,2}_eval_gpt41.jsonl`,
`research/results/T003/sd_official_eval_gpt41.jsonl`.

## DEVIATIONS

- none (pure analysis; no new runs)

## ANOMALIES

- official SimpleDoc has 28 empty answers (2.6%), all scored 0; legacy has 0.

## OWN ANALYSIS

The advantage is **engineering + information density**, not a new algorithm: call robustness,
summary compactness, and QA page-cap convergence. Notably DocMemo's probabilistic memory
machinery contributes ≈0 under fair comparison. This suggests a cheap, strong innovation
direction: make summary density an explicit, adaptive mechanism (per-page information-aware
compression) on top of the legacy baseline, plus retrieval-quality instrumentation (GT coverage
of selection is measurable per-sample and can be optimised directly).

## QUESTIONS

- none
