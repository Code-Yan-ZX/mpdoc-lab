# T104 next-phase plan — from obligation framework to a complete method

2026-12-19. This plan turns the remaining open problems into concrete protocols. It is the
hand-off for the next long-horizon block; each item states data, experiment, metric, gate,
and the reason it is currently blocked.

## Where we are

Established with paired baselines:

- Controlled cross-page tables: certificate-triggered 552/564 (+16/0, 1,350 words) vs
  always 537/564 (+16/15, 25,330 words).
- Financial statements: automatic obligation compiler 24/25 (96%) vs VLM 1–2/15 and
  gold-page VLM 2/21; schema ablation 20/21.
- PubTables-QA column order statistics: 23/30 (76.7%) vs paired VLM 1/28 (3.6%).
- PubTables-QA sums with closure: 4/4 (100% precision, 10% coverage) vs VLM 0/18.

Established boundaries:

- Row-cell operations: POTATR 7/46 (15.2%), gold cells 15/46 (32.6%), gold + orientation
  16/46 (34.8%), gold + fuzzy 12/46; VLM transcription 0/20 low-budget, 0/8 full-budget.
- Filtered/conditional aggregates: 2/80 (2.5%); explicit condition schema 1/40.
- General semantic missingness: no tested device beats retrieval order.
- Typed closure on natural general QA did not replicate (enumerate 1.00 dev -> 0.41 confirm).

## Project A — synthetic row-cell supervision from clean structures

**Why.** Only ~50 genuine row-cell questions exist in PubTables-QA annotations, with mixed
row/column roles; the learned operation model is data-starved. Clean structures exist in
T090 (564 cross-page tables with roles, values, row and header boxes) and in PubTables-1M.

**Data.** From each T090 document, build a row × role value grid from the frozen views and
reference. Generate four templates per document (paraphrased three ways):
1. `lookup(row, role)` -> value;
2. `diff(row, role1, role2)` -> v1 - v2;
3. `ratio(row, role1, role2)` -> v1 / v2 (denominator != 0);
4. `compare(row, role1, role2)` -> the larger role (for magnitudes).
Input to the model: question + the table's row labels and column headers (closed vocabulary),
not the gold cells. Target: the two selected cells (row + role) and the operation, then
execute. Split by PDF, hold out 30% of documents.

**Experiment.** (i) Train Qwen2.5-VL-3B LoRA (text-only) on ~10–20k synthetic examples;
(ii) evaluate selection accuracy and executed answer accuracy on held-out documents;
(iii) zero-shot transfer to the PubTables-QA gold-cell row-cell set (46 questions) and to
the POTATR grids. Baselines: the prompted LLM plan (15/46 gold; 7/46 POTATR), exact/fuzzy
matching, and the unprompted 3B.

**Gate.** Start the natural transfer only if held-out synthetic selection is >= 80% and
gold-cell transfer beats the prompted plan by >= 5 questions; otherwise report a negative
and stop the learned-operation route.

## Project B — dedicated table parser

**Why.** Parsing accounts for ~8 of 46 row-cell questions (POTATR 15.2% -> gold 32.6%).
Naive VLM transcription is either too slow (full budget) or too lossy (low budget).

**Data/infra.** MinerU2.5-2509-1.2B is on disk but its Python environment is absent; a
Python 3.10 env with the MinerU package (or a batched, tuned VLM transcription with JSON
repair and per-page caching) is required.

**Experiment.** Re-parse the evidence pages of the row-cell (46), sum (40), and filtered (80)
sets; compare cell-level F1 / token agreement against POTATR and gold annotations; then
re-run the obligation compiler and report paired accuracy and cost.

**Gate.** Keep the parser only if row-cell accuracy improves by >= 5 questions over POTATR
at <= 2x the per-page cost; otherwise keep POTATR and report the cost-quality frontier.

## Project C — role resolution and filtered conditions

**Why.** Gold annotations mix row/column roles; orientation resolution adds only 1 question
(15 -> 16/46), and filtered conditions are 2/80.

**Data.** Use PubTables-1M gold cell structure (clean row/column indices) and T090 roles.
Define orientation (entities in rows vs columns) and condition (eq/ge/le/between/contains)
labels; hold out documents.

**Experiment.** Train or prompt a role/condition classifier; execute on gold cells. Report
selection accuracy, executed accuracy, and calibration (abstain when role/condition is
ambiguous). Compare to the current LLM plan and the scope classifier.

**Gate.** A role/condition model must lift the gold-cell ceiling by >= 8 questions or reduce
wrong answers on the filtered set without lowering sum precision; otherwise it remains an
ablation.

## Project D — paper completion and full-scale statistics

Once A–C produce a positive or a definitive negative:

1. Scale order statistics and sums to all matching questions in the 2,086-question set;
   report document-clustered bootstrap intervals.
2. Add the operation-family hierarchy, the gold-cell decomposition, and the parser
   cost-quality frontier to the paper.
3. Finalize the related-work differentiation (RINSE, RBA, Sufficient Context, PubTables-v2,
   LAD-RAG, evidence-graph boundary cut) and the reproducibility appendix.

## What not to do

- Do not keep tuning prompts/matching on the same 46 row-cell or 20 sum questions; the
  remaining errors are structural or data-limited, and further tuning would overfit.
- Do not report a learned operation model trained on the ~50 noisy row-cell annotations as a
  result; it is too small and role-ambiguous.
- Do not treat the VLM transcription as a parser without a cost-quality measurement.

## Immediate next action

Build the Project A data (T090 row × role grids and synthetic questions) and run the smoke
training. This is the only route that both addresses the data limitation and tests the
learned-component hypothesis with clean supervision.