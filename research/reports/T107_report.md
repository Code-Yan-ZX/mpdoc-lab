# T107 report — where is recoverable error mass in semantic-role → document-evidence binding?

- Status: **DONE (Stage 0 diagnostic + Stage 1 method cycle 1)**
- Date: 2026-12-22
- Protocol: `research/protocols/T107_joint_evidence_binding.md`
- Code: `src/t107/`
- Results: `research/results/T107/`
- Models/GPUs: Stage 0 uses no GPU. Pilot LLM runs use Qwen3.5-9B (8-bit) on GPU 2/3.

## SUMMARY

T107 re-opens the T106 negative with the three caveats the user flagged, then measures where
recoverable error mass lies in role → evidence binding on a large public gold-grid
benchmark and develops an execution-grounded alternative.

**Stage 0.** The three T106 caveats are confirmed: S0 ambiguous 0/25, the frozen oracle
still gives 0/17 rescues even with **no Top-6 truncation**, and all 7 TRIG1 reads were on
already-observed pages equal to `target_page-1`. On 1,678 PubTables-QA questions whose gold
evidence cells align exactly to the PubTables-v2 full tables, **candidate retrieval, not
combination, dominates** under BM25: all gold cells are in top-10 for 252 (15.0%) and top-50
for 811 (48.3%); independent top-n exact is 55 (3.3%), oracle-column top-n 240 (14.3%); 85%
of failures are "gold not in top-10". In a decoy-controlled pool with **100% gold recall**,
independent selections are structurally consistent 73% of the time and the column-consistency
joint constraint rescues only 13/267 (4.9%). The 9B on the gold table made 1/29 mixed-column
error; its errors are wrong/extra rows and columns, condition/aggregation errors, and
multi-hop joins. Small decoy pools raise 9B binding to 5/7, pointing to retrieval/attention
over long tables.

**Stage 1.** The method pivots to **execution-grounded typed evidence binding**: a typed
program schema (lookup/diff/ratio/aggregate/filter/rank/top2/header/compare/chain-join,
multi-answer) over a hierarchical table interface, a deterministic executor that returns
exact evidence cells, and a learned cross-encoder cell retriever trained with role-swapped
decoys (held-out containment@10 9.3%→14.3%, joint exact 13→28/558; prompt hints and
max-pooled table retrieval did not beat BM25). On 60 table-answerable dev questions the
program compiler reaches **31/60 (51.7%)** vs direct 9B cells+answer **23/60 (38.3%)** and a
Qwen3-VL-8B page-image baseline **12/60 (20.0%)**; on 60 document-disjoint held-out questions
it reaches **26/60 (43.3%)** vs direct 9B **21/60 (35.0%)** and VLM **10/60 (16.7%)**.
Combined dev+held (120 questions): **57/120 (47.5%)** vs direct 9B **44/120 (36.7%)**
(+10.8 pp, 28 wins / 15 losses, McNemar p=0.066, doc-cluster CI [-0.024, 0.240]) and VLM
**22/120 (18.3%)** (+29.2 pp, p<0.0001, CI [0.168, 0.413]); evidence exactness **51/120
(42.5%)** vs 22/120 (18.3%). Adding a second stratified batch of 100 questions (dev+held
pool, excluding the first 120): **105/220 (47.7%)** vs direct 9B **82/220 (37.3%)**,
**+10.5 pp, 50 wins / 27 losses, McNemar p=0.0117, doc-cluster CI [0.0049, 0.208]**;
evidence exact **93/220 (42.3%)** vs 38/220 (17.3%). Cross-domain, on the 25 pre-registered unseen-company 10-K blind
questions, the same operand+formula compiler reaches **19/25 (76%)** vs the direct 9B
reader 16/25 (3 wins / 0 losses, p=0.25) and the frozen T104/T105 compiler 8/25 (T106).
Negative results: program-compiler hints (10 vs 11/20), self-consistency over sampled
programs (8/20 vs greedy 11/20; agreement not a sound certificate), max-pooled table
retrieval (CE not better than BM25), and execution-feedback repair gives only +1/17 rescue.

H1 (independent per-role matching producing jointly inconsistent combinations) is real but
**minor**; H2/H3 (retrieval/semantic mapping) and H5 (program induction/execution) dominate.
Limitations: the PubTables experiments use the gold table(s) as an interface oracle (not
parsed pages); held-out/dev samples are 60 each; the 9B is slow (~10–30 s/question); the E2
within-model independent-vs-joint study has only a 7-row pilot; annotation `match` sets can
include scanned candidates, so evidence exactness is cleaner on operand/answer cases.

## STAGE 0 RESULTS

### S0.1 T106 caveats (`s0_t106_audit.json`)

| audit item | result |
|---|---|
| `ambiguous` flags, 25 unseen-company financial questions | S0: **0/25 true**; REL 2, IDR 5, IDR_SEL 1 (only after an extra read). The IDR_SEL trigger therefore fired on `status != ok`, never on interpretation ambiguity. |
| frozen oracle with `limit=6` | 0/17 residual rescues (reproduces T106) |
| frozen oracle with **no truncation** (`limit=None`) | **0/17** residual rescues; candidate counts per role were 0–32, so no residual was hidden by Top-6 |
| TRIG1 page permission | 7/112 fired; all 7 pages equal `target_page-1`, and all 7 were **already-observed** pages (not in the unobserved-page pool used by REL/ADJ/RND/IDR). TRIG1's +2/−? gain is not a page-selection result. |
| parser-free document oracle (`s0b_document_oracle.json`) | 6/17 residuals have the gold number literally somewhere in the document (several coincidental); 2/17 have a raw-number pair reproducing the ratio (8/17 reachable in total); 9/17 unreachable → definition/annotation/parser boundary |

### S1 gold-binding benchmark (`s1_binding_summary.json`, `s1_binding_rows.jsonl`)

Construction: PubTables-QA v3 test (2,086 questions, 362 documents) joined to PubTables-v2
`grid_con`; gold evidence = annotated cells with roles `{operand, match, answer, lookup,
condition}`; candidate universe = every non-empty cell of the question's gold table(s)
(untruncated); BM25 over row text + hierarchical column path + caption + cell value.

- clean (all gold cells align to grid): **1,678 / 2,086**; numeric gold answer: 893
- single-column gold: 939; single-table: 1,268
- all gold cells in top-k: k=1 5; k=3 44; k=5 101; k=10 **252**; k=20 453; k=50 **811**
- independent top-n exact: **55 / 1,678 (3.3%)**
- column-consistent joint top-n exact: **48** (hurts on multi-table/multi-column gold)
- oracle-column top-n exact: **240 (14.3%)**

Failure decomposition on the revised 1,678 (`s1b_decomposition.json`):
A candidate not in top-10 **1,426 (85.0%)**; B column wrong 71 (4.2%); C rows recoverable
given the right column 59 (3.5%); D solved independently 48 (2.9%); E rows not recoverable
74 (4.4%). (C/D are approximate for n>10 because containment is checked at top-10.)

An earlier first pass (committed in c8451c30's predecessor) filtered value roles to
numeric cells only, dropping non-numeric `answer` cells (e.g. text labels and range strings);
it is superseded by the revised construction above.

### S2 decoy-controlled binding (`s2_decoy_summary.json`, dev, single-column, n≤12)

Pool = gold cells + row/column/table decoys (content-matched to the question), header cells
excluded unless gold. **Gold in pool: 267/267 (100%)**.

| metric | n=267 |
|---|---:|
| independent top-n exact | 27 (10.1%) |
| joint column-consistent top-n exact | 39 (14.6%) |
| joint saves / hurts | 13 / 1 |
| independent selection structurally inconsistent | 72 (27.0%) |

Joint consistency helps (+4.5 pp) but the majority of errors are *consistent but wrong*
(unary scoring / semantic mapping), not inconsistent combinations.

### E1 zero-shot LLM binding, gold table (dev pilot, n=29 so far)

Qwen3.5-9B (8-bit, thinking off) gets the question + the gold table(s) rendered with
explicit `[table,row,column]` indices; outputs evidence cells + answer.

- exact evidence set: **9/29**; answer correct: **10/29**
- error classes: partial_mix 5, extra 4, column_wrong 4, parse_error 3, no_cells 2,
  row_wrong 1, mixed_columns **1**
- several answers are right despite wrong/missing cited cells (cell referencing errors)

Run: `python -m src.t107.e1_rescore` (after `e1_llm_binding.py`).

### E2 within-model independent vs joint on decoy pools (dev, 7-row pilot)

Same 9B, decoy pool (headers excluded; gold in pool 100%): JOINT selects a consistent
subset; INDEPENDENT rates each candidate 1–5 and takes top-n. On the 7 paired rows (all
from one document, so only a pilot): joint exact 5/7, independent exact 4/7 (one parse
failure); 9B binding on these small pools (~4–15 cells) is much higher than on the full
table (~31%), pointing to candidate retrieval/attention over long tables as the main
bottleneck rather than joint reasoning. Full stratified rerun pending.

### R1 learned structural cell retriever (dev-trained, held-out evaluated)

ms-marco-MiniLM-L-6-v2 cross-encoder trained on 74 dev docs (gold cells positive;
role-swapped decoys + BM25 hard negatives + random cells negative; 2 epochs, final loss
0.244), evaluated on 76 document-disjoint held-out docs (558 questions, ~345k cells):

| metric | BM25 (same 558) | learned CE |
|---|---:|---:|
| all gold cells in top-10 | 52 (9.3%) | **80 (14.3%)** |
| all gold cells in top-50 | 210 (37.6%) | 214 (38.4%) |
| independent top-n exact | 18 (3.2%) | 21 (3.8%) |
| column-consistent joint exact | 13 (2.3%) | **28 (5.0%)** |

Largest CE gains: multi_page_difference (contain@10 8→15, joint 3→9), multi_table_retrieval
(0→8), table_text_joint_reasoning (3→7), multi_page_aggregation (independent 2→6, joint
4→7); it loses on multi_table_computation (contain@10 13→10). Absolute recall is still low:
candidate retrieval remains the dominant gap.

### E3 typed program induction + deterministic execution (dev pilot)

Same 9B + gold table, but outputs a JSON program over a fixed op vocabulary
(`lookup/diff/ratio/sum/mean/max/min/count/filter_*/argmax*/argmin*`); `program_exec.execute`
resolves columns/rows, applies numeric, text (`contains`) and dynamic column-aggregate
(`value:"mean"`) filters, computes the value, and returns the exact evidence cells. On the
first 12 rows: 10/12 executable, 4/12 answer-correct and evidence-exact; errors are
program-induction errors (wrong op mean vs sum, hardcoded threshold, wrong row mapping) and
unsupported operations (reference-range comparison, multi-hop text). The executor itself is
exact: e.g. on PMC10920352 `filter_sum` with `value:"mean"` returns 3101.0, the gold answer,
while the model emitted `filter_mean` with 42.5. An improved prompt with rules/examples is
being rerun on the same sample.

### Literature check

Verified closest works: TabAlign (NeurIPS 2026, arXiv 2605.14465; per-step cell masks +
attention verifier, no global role consistency), LinkAlign (EMNLP 2025, arXiv 2503.18596;
staged schema linking for multi-database Text-to-SQL), SGAM (Findings EMNLP 2025,
arXiv 2506.04427; human-curated schema graph for multi-table QA), "When LLMs Read Tables
Carelessly" (ACL 2026, arXiv 2606.32029; data referencing errors + critic), MMLongBench-Doc
(NeurIPS 2024). No verified work binds typed roles jointly with global consistency or
measures the "all gold candidates retrievable but combination wrong" subset; our S2 decoy
construction is a candidate measurement instrument for that gap.

## METHOD — execution-grounded typed evidence binding (EGEB)

Stage 0 rejected the narrow interpretation of H1 (independent per-role matching producing
jointly inconsistent combinations) as the dominant failure: the combination-error headroom
is small on both BM25 and the 9B gold-table runs. The recoverable mass is in (i) candidate
retrieval/semantic mapping and (ii) operation/program induction and execution. The Stage-1
method therefore separates these:

1. **Structured table interface.** Each table is serialized with explicit row indices and
   hierarchical column-header paths (`header_rows` + `column_paths`), row keys containing
   group labels, and unit-tolerant numeric parsing (`parse_cell_number`). No candidate
   truncation.
2. **Typed program schema + deterministic executor** (`src/t107/program_exec.py`). Ops:
   `lookup, diff, ratio, sum, mean, max, min, count, filter_count, filter_sum, filter_mean,
   argmax_value, argmin_value, argmax_row, argmin_row, top2_ratio, top2_diff, header_of,
   row_of_value, compare, chain_join`. Programs name columns/rows by header path or `cN`/`rN`;
   filters support numeric comparisons, text `contains`, and dynamic column aggregates
   (`value: "mean"|"max"|"min"|"median"`); multi-step lists are resolved by question intent
   (multi-answer, mean/sum/difference/ratio/compare). Execution returns the exact evidence
   cells used, so binding is exact whenever the program is right, and execution failures
   are visible.
3. **Learned structural cell retriever** (`retriever_train.py`): ms-marco-MiniLM-L-6-v2
   cross-encoder trained on dev docs with gold cells positive and role-swapped decoys
   (same column other rows, same row other columns, other tables), BM25 hard negatives and
   random cells negative. Improves held-out containment@10 (9.3%→14.3%) and joint exact
   (13→28/558), but prompt-hint integration and max-pooled table retrieval did not improve
   over BM25 (negative results recorded).
4. **Consistency/execution gate.** In the dev run, all 19 correct program-compiler answers
   had structurally consistent evidence; 0/10 inconsistent-evidence rows were correct, and
   17/20 rows whose evidence equalled the gold set were correct. This supports using
   execution/evidence consistency as a certificate/abstention signal.
5. **Cross-domain use.** The same operand+formula interface, with formula execution and
   label-presence checks, is applied to 10-K statement pages (E5) without templates or
   company-specific rules.

## FALSIFICATION LEDGER

- **H1 (combinatorial binding from independent matching): rejected as dominant.** With
  100% gold recall in the decoy pool, independent BM25 selections are structurally
  consistent 73% of the time; the column-consistency joint constraint rescues only 13/267
  (4.9%). The 9B on the gold table made 1/29 mixed-column error. Joint consistency is real
  but minority.
- **H2/H3 (candidate retrieval / semantic mapping): supported.** Candidate-not-in-top-10
  accounts for 85% of clean-question failures under BM25; the 9B binds ~71% exact on small
  decoy pools vs ~31% on the full table; T106's untruncated oracle still gives 0/17
  financial rescues (so the financial residual is parser/definition, not binding).
- **H4 (definitional/annotation ceiling): measured.** 9/17 financial residuals have no
  reachable raw-number answer; many `match` annotation sets include scanned candidates, so
  evidence exactness is reported mainly on operand/answer cases.
- **H5 (operation/program induction): dominant in the program compiler.** Remaining errors
  are wrong op (mean vs sum), hardcoded vs dynamic thresholds, wrong column/row, missing
  cross-table joins, and unsupported comparisons; the executor is exact given the right
  program (e.g. `filter_sum` with `value:"mean"` → 3101 exact).

## DEVIATIONS

- Protocol Stage 0.2 said gold cells would be the annotated operative cells; the first pass
  restricted them to numeric cells and was corrected after E1 exposed dropped text/range
  answers. S1/S2 were recomputed; S0/S1b numbers from the first pass are superseded.
- E1 prompt was tightened ("minimal set of cells actually used") after the first pilot
  produced truncated long cell lists; the two parse-error rows were dropped and rerun.
- E1 was stopped at 29/148 rows to free the GPU for the program-compiler pilot; it is
  resumable (`e1_llm_binding.jsonl`).
- The executor was extended during E3 (cell-ID `cN`/`rN` resolution, unit-tolerant number
  parsing, text `contains` filters, dynamic `mean/max/min/median` thresholds, list-of-ops
  execution); earlier E3 failures due to those gaps are not model failures.

## ANOMALIES

- Several 9B outputs are truncated JSON because the model lists many candidate cells; a
  tolerant triple extractor recovers partial cells and marks `truncated_json`.
- A few T106 blind-set arms inherit `ambiguous=true` only after an extra read (`REL` 2,
  `IDR` 5), never at S0.

## OWN ANALYSIS

Under the BM25 interface and the gold-grid protocol, the user's combination-error hypothesis
is a real but minority mechanism. The dominant recoverable term is that the right evidence
cell is not retrieved/scored highly enough (A: not in top-10, 527/779 in the first-pass
decomposition; containment top-10 is 15% on the revised benchmark), followed by
row/column/period semantic mapping and condition/execution errors. The 9B pilot agrees:
even with the gold table, it mis-cites rows/columns, includes extra or omits cells, and
makes condition/aggregation errors more often than it produces jointly inconsistent
multi-column tuples.

## STAGE 1 COMMON-SAMPLE RESULTS (dev)

Common dev sample: 60 table-answerable single-answer questions (stratified by case, doc
split dev; `common_dev_60.json`). Rescore (`python -m src.t107.common_rescore`) handles
numeric and text gold, re-executes E3 saved programs with the current executor, and compares
paired methods.

| method | n | answer-correct (full denominator) | evidence-exact |
|---|---:|---:|---:|
| E1 direct 9B (cells + answer, gold table) | 60 | 23 (38.3%) | 10 (16.7%) |
| E3 v1 program compiler + executor (gold table) | 60 | 26 (43.3%) | 25 (41.7%) |
| **E3 v2 (extended op schema + multi-answer)** | 60 | **31 (51.7%)** | 25 (41.7%) |
| E4 Qwen3-VL-8B on evidence page images | 60 | 12 (20.0%) | — |

Paired (v2 current): vs E1 31 vs 23, 14 wins / 6 losses, +13.3 pp, McNemar p=0.115,
doc-cluster CI [-0.020, 0.268]; vs E4 +31.7 pp, 22/3, p=0.0002, CI [0.154, 0.482]. v1 vs
E4 was +23.3 pp, p=0.0094. Evidence exact v2 vs E1 is 25 vs 10. Consistency/execution gate:
of 10 rows whose executed evidence is structurally inconsistent, 0 are correct; of 20 rows
whose evidence equals the gold set in the v1 run, 17 are correct.

The v2 extension adds generic table operations (top2_ratio/top2_diff, header_of,
row_of_value, compare, chain_join) and list handling for multi-answer questions: when the
model emits a list of lookups for a question asking for two items (e.g. "what is X and Y"),
the executor returns both values in order; numeric list comparison is used in the rescore.
This rescued three dev questions whose lookups were exactly the gold pair, lifting v2 from
28 to **31/60 (51.7%)**. The 9B often still emits lists of lookups instead of the new
single ops (compare/chain_join), so program induction remains the main bottleneck.

Executor/annotation ceiling (`program_data_summary.json`): gold-derived single-column
programs execute to the gold answer for 229/1,678 clean questions (244 derived, 229
verified; dev 129 / held-out 100); the remaining questions require multi-table joins,
multi-hop reasoning, or text evidence.

## CROSS-DOMAIN FINANCIAL PILOT (E5/E6, unseen companies)

`e5_fin_program.jsonl` (program compiler, 25 blind questions), `e6_fin_direct.jsonl`
(direct 9B on the same pages), `e5_e6_comparison.json`.

| arm | correct | notes |
|---|---:|---|
| T106 frozen compiler | 8/25 | T106 report |
| T106 S0 structured / gold-page oracle | 7/25 / 9/25 | T106 report |
| E6 direct Qwen3.5-9B on statement pages | 16/25 | percent-normalised rescore |
| **E5 9B program compiler + executor** | **19/25** | 3 wins / 0 losses vs E6, McNemar p=0.25 |

By type (E5): current_ratio 5/5, long_term_debt 5/5, total_debt 5/5, advertising 3/3,
inventory_turnover 1/4, DPO 0/2, ROA 0/1. The total-debt cases that the frozen parser could
not bind (T106: 0/5 even on the gold page) are solved by induced sums over the statement
line items (e.g. HD: short-term debt 316 + current installments 4,582 + long-term debt
48,485). Remaining errors are formula/period errors (inventory turnover uses revenue instead
of cost of sales in some filings; DPO formula wrong; ROA rounding/units).

## HELD-OUT DOCUMENT EVALUATION (common_held_60)

60 table-answerable questions from 76 document-disjoint held-out documents
(`common_held_60.json`), same scoring as dev (full denominator, numeric + text gold):

| method | n | answer-correct | evidence-exact |
|---|---:|---:|---:|
| E3 v2 program compiler + executor | 60 | **26 (43.3%)** | 26 (43.3%) |
| E1 direct 9B (cells + answer) | 60 | 21 (35.0%) | 12 (20.0%) |
| E4 Qwen3-VL-8B page images | 60 | 10 (16.7%) | — |

Paired E3 vs E4: +26.7 pp, 20 wins / 4 losses, McNemar p=0.0015, CI [0.086, 0.45]; E3 vs
E1: +8.3 pp, 14/9, p=0.405, CI [-0.132, 0.308]. Dev→held-out gap for the program compiler:
31/60 (51.7%) → 26/60 (43.3%).

### Combined dev + held-out (120 questions, `combined_rescore.json`)

| method | n | answer-correct | evidence-exact |
|---|---:|---:|---:|
| E3 v2 program compiler + executor | 120 | **57 (47.5%)** | **51 (42.5%)** |
| E1 direct 9B cells + answer | 120 | 44 (36.7%) | 22 (18.3%) |
| E4 Qwen3-VL-8B page images | 120 | 22 (18.3%) | — |

Paired: E3 vs E4 +29.2 pp, 42 wins / 7 losses, McNemar p<0.0001, doc-cluster CI [0.168,
0.413]; E3 vs E1 +10.8 pp, 28 wins / 15 losses, p=0.066, CI [-0.024, 0.240]; E1 vs E4
+18.3 pp, 29/7, p=0.0003, CI [0.083, 0.291].

### Execution-feedback repair (dev, 17 failing programs, E8)

Sending the execution status and previous program back to the 9B for a corrected program
gave `first_ok` 4/17 → `repaired_ok` 5/17 (1 rescue, 0 regressions; `e8_exec_repair.jsonl`).
The repair does not fix semantic/wrong-cell errors because the executor only reports
structural/execution failures.

### Self-consistency over sampled programs (dev, 20 questions, E7)

Sampling K=3 programs at temperature 0.7 and voting over executed answers gives 8/20
correct vs 11/20 for greedy single pass; rows with sample agreement 1.0 are still only
7/13 correct. Sampling degrades programs and agreement is not a sound certificate at this
model scale (negative result).

### Table retrieval (held-out 60, all tables in the document)

Aggregating cell scores to table scores by max cell score: CE retrieves all gold tables at
top-1 for 39/60 (65.0%) and top-3 for 58/60 (96.7%); BM25 gets 40/60 (66.7%) and 55/60
(91.7%). Any-gold coverage is 53/60 top-1 for both, 59/60 (CE) vs 58/60 (BM25) top-3. The
learned cell retriever's gains do not transfer to max-pooled table ranking; top-3 table
recall is high enough to support an end-to-end top-3-table program compiler.

### Retriever-hints ablation (dev, 20 questions)

Appending the trained cross-encoder's top-15 cell hints to the program compiler prompt gave
10/20 correct (8 evidence-exact) vs 11/20 (9 evidence-exact) without hints (0 wins / 1 loss,
p=1.0): the naive hint integration does not help; the retriever improves candidate ranking
(R1) but the full-table program compiler already sees the table.

## EXTRA BATCH AND COMBINED 220-QUESTION EVALUATION (`extra_rescore.json`)

Second stratified batch of 100 table-answerable questions (`extra_120.json`, drawn from the
remaining dev+held pool excluding the first 120), same prompts/executor/scoring:

| batch | E3 program | E1 direct | E4 VLM | paired E3 vs E1 |
|---|---:|---:|---:|---|
| extra 100 | 48 (48.0%) | 38 (38.0%) | — | +10.0 pp, 22/12, p=0.121, CI [-0.023, 0.212] |
| dev+held 120 | 57 (47.5%) | 44 (36.7%) | 22 (18.3%) | +10.8 pp, 28/15, p=0.066, CI [-0.024, 0.240] |
| **combined 220** | **105 (47.7%)** | **82 (37.3%)** | 22/120 (18.3%) | **+10.5 pp, 50/27, p=0.0117, CI [0.005, 0.208]** |

Combined evidence exactness: E3 93/220 (42.3%) vs E1 38/220 (17.3%). The 220-question
comparison is the powered headline result for the program compiler vs the direct 9B reader;
VLM comparison remains the 120-question dev+held slice (+29.2 pp, p<0.0001).

## LEARNED PROGRAM INDUCER (LoRA, FinQA → PubTables)

To test the "learnable binding/induction" requirement, FinQA single-op programs were
converted to the typed schema (1,763 train / 266 dev verified; same-column ratio/diff and
same-row ratio_row/diff_row, adding the row-wise ops to the executor). Qwen2.5-VL-3B was
LoRA-fine-tuned (r=16, 2 epochs, 1,396 s, final loss 0.033; 1,763 FinQA + 54 PubTables dev
examples after the length filter) and evaluated with the same deterministic executor:

| split | zero-shot 3B | fine-tuned 3B |
|---|---:|---:|
| FinQA dev (266) | 0/266 | **228/266 (85.7%)**, 265/266 executable |
| PubTables held-out (60) | — | **3/60 (5.0%)**, 4 evidence-exact |

The inducer learns the program interface in-domain (85.7% vs 0% zero-shot; it emits valid
typed programs, not placeholders) but does **not** transfer to biomedical PubTables, even on
the op families it was trained on (0/6 ratio, 0/8 lookup). The 9B zero-shot program
compiler remains the stronger cross-domain option (26/60 held-out). A short PubTables-dev
adaptation on the 19 examples that fit the context was also run: 5/60 (8.3%, 4
evidence-exact) on held-out, still far below the 9B zero-shot program compiler. The
learned inducer therefore demonstrates learnable in-domain program induction but not
cross-domain transfer from 1.7k FinQA programs + tens of target examples.

## EXECUTION / CONSISTENCY CERTIFICATE FRONTIER (220 questions)

`certificate_220.json` evaluates the program compiler's checkable signals on all 220
questions:

| tier | coverage | n | accuracy | correct |
|---|---:|---:|---:|---:|
| all questions | 100.0% | 220 | 47.7% | 105 |
| executed (`ok/ok_text/ok_multi/...`) | 76.4% | 168 | 62.5% | 105 |
| executed + structurally consistent evidence | 66.4% | 146 | 65.8% | 96 |
| + evidence set size ≤ 6 | 53.6% | 118 | 68.6% | 81 |
| oracle evidence set = gold | 42.3% | 93 | 94.6% | 88 |

All correct answers are inside the executable subset (100% recall); execution failure is a
sound rejection signal but not a precision certificate. Evidence consistency and compact
evidence sets raise precision modestly; gold-evidence equality is highly precise (94.6%)
and the remaining exact-evidence errors are operation/formula errors.

## NEXT

1. Strengthen the learned program inducer with a compact table serializer / longer context
   so all PubTables dev programs fit, and add synthetic in-domain programs covering
   sum/filter/rank/join ops; evaluate whether a learned inducer can match the 9B zero-shot
   program compiler on held-out documents and transfer to 10-K.
2. Move from the gold-table interface oracle to a parsed-table pipeline (POTATR/MinerU or
   VLM table extraction) and evaluate the program compiler end-to-end.
3. Scale the held-out evaluation beyond 220 questions and add a second unseen-company
   financial cohort; add human/LLM verification of the A-token cap definitions.
4. Keep the execution-consistency certificate as an abstention/coverage mechanism and
   measure its accuracy–coverage frontier on the held-out sets.

## CONCLUSION (cycle 1–2)

The user's hypothesis that independent per-role matching produces combinatorial errors is
real but accounts for only a small part of recoverable error mass on public PubTables
data (decoy joint rescue 4.9%; 9B mixed-column 1/29). The dominant gaps are candidate
retrieval/semantic mapping and typed operation/program execution. An execution-grounded
typed program compiler with deterministic execution and exact evidence-cell output beats
the direct 9B reader on 220 questions (+10.5 pp, p=0.0117, doc-cluster CI [0.005, 0.208])
and the VLM page-image baseline (+29.2 pp, p<0.0001), more than doubles evidence
exactness (42.3% vs 17.3%), and transfers cross-domain to unseen-company 10-K filings
(19/25 vs 8/25 frozen compiler and 16/25 direct 9B). The learned cross-encoder retriever
improves candidate retrieval but does not help via prompt hints; the LoRA program inducer
achieves 85.7% in-domain FinQA program induction but does not transfer to PubTables
(5–8%). These results define a concrete ACL-style claim around faithful, executable
evidence binding and identify the next bottlenecks (in-domain program supervision and
parsed-table interfaces).
