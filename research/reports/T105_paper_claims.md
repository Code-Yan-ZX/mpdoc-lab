# T105 paper claims and evidence map

2026-12-20. Research record, not a polished manuscript. Each claim points to a committed
result file and the command in `T105_report.md`.

## Claim 1 — The sensitivity law

**Claim.** Under perfect binding, the probability that an answer changes when each artifact
is missing independently at rate `r` is `1-(1-r)^k`, where `k` is the operation's
single-deletion influence cardinality. Support-local operations (lookup, difference, ratio,
compare) have `k=1–2` and are the most robust to value loss; sum/mean/count have `k≈n` and
are the least; order statistics have `k<1` (duplicates) and lie between.

Evidence: `research/results/T105/e1_summary.json`, 5,397 instances / 984 documents / 12
operations / 5 rates. Observed vs predicted at r=.2: lookup .198/.200, diff .356/.360, max
.164/.159, top-2 .301/.296, sum .942/.942, count .960/.959. Command:
`python -m src.t105.e1_sensitivity --min-values 8`.

Why it matters: it falsifies the natural interpretation of T104's operation hierarchy.
Row-cell operations have the *smallest* value-support, so value sensitivity cannot explain
why they are the hardest; binding must.

## Claim 2 — A content-free certificate is operation-specific

**Claim.** The probability that missing evidence would change the answer is predictable from
observed evidence for order statistics, but not for mass-dependent operations. A
risk-controlled certificate raises coverage over the sound support certificate by 7–45
points for max/argmax/top-2 at δ=.2, and by ~0 for sum/mean/count. An operation-blind
certificate cannot hold the risk target.

Evidence: `e1_certificate.json`. At δ=.2: max coverage .262→.710 (risk .073), argmax
.267→.594 (.075), top-2 .258→.563 (.086); sum .265→.270 (.016). Op-blind at δ=.5: coverage
.662 at risk .222; op-aware .576 at risk .082. Command:
`python -m src.t105.e1_certificate`.

## Claim 3 — The row-cell failure is binding, not value

**Claim.** With values complete, hiding row labels collapses lookup/diff/ratio/compare
binding uniqueness to .007–.020, while leaving max/top2/sum/mean/count unchanged. With a
unique header and unique row labels, binding is unique for every operation (1.000). Row-cell
operations need three bindings; order statistics need one.

Evidence: `e2_summary.json`, 33,773 cases / 1,407 tables. Full-evidence answer-set sizes:
diff 22.8, ratio 39.1; with row labels hidden: 506.7, 1004.8. Command:
`python -m src.t105.e2_binding --limit 4000 --max-tables 1500`.

## Claim 4 — Acquisition value is identifiable in regimes

**Claim.**
- Support-local: a content-free influence score reaches the oracle for acquisition
  (lookup .10, diff .19, ratio .20, compare .19 cost-fraction; random .24/.43/.43/.42).
- Order statistics: a within-table rank prior reduces cost from .20–.35 to .18–.29 against
  an oracle of .08–.15; unconditional acquisition costs 1.0. The pivotal block is partially
  identifiable (AUC .649 for a missing maximum).
- Aggregates: every missing cell matters; no ordering reduces the closure cost (.99–1.00).
- Regime-aware policy: macro cost .493 vs best single policy .508 (influence) and oracle
  .440.

Evidence: `e4_summary.json`, 1,201 instances × 2 seeds; `e7_block_predictability.json`,
3,000 instances. Commands: `python -m src.t105.e4_acquisition --max-instances 1200
--seeds 2`; `python -m src.t105.e7_block_predictability --max-instances 3000`.

## Claim 5 — Binding competition explains the harm of unconditional acquisition

**Claim.** Adding a duplicate binding artifact (same header or same row label) makes a
previously unique correct answer non-unique in 80–100% of cases, while adding a uniquely
named artifact (value-only control) never does. Gold is always retained; the harm is
ambiguity, not deletion. This is the mechanism behind T104's 16 fixes / 15 breaks.

Evidence: `e9_harm_summary.json`, 27,840 cases / 1,407 tables. Dup header harm: lookup 1.00,
diff .92, ratio .94, max 1.00, top-2 .80, sum 1.00; unique header 0.00 everywhere. Dup row:
lookup/diff/ratio 1.00, compare .28; unique row 0.00. Command:
`python -m src.t105.e9_harm --limit 4000 --max-tables 1400`.

## Claim 6 — Calibrated intervals replace abstention

**Claim.** Split-conformal intervals conditioned on operation and missingness achieve ~90%
coverage for all numeric operations. Pooled by operation: overall .901 (n=138,932),
max .901, sum .894 under strict signs (sum .856 with the original one-sided rule). Coverage
is rate-dependent (.63 sum / .77 max at r=.5). A two-dimensional Mondrian calibration on the
observed missing count × missing fraction raises r=.5 coverage to .88–.95 for every
operation and overall coverage to .909–.979; the cost is wider max/mean intervals (.184 →
.354 for max), while sum/count intervals narrow. Point exactness is .344; intervals turn the
remaining answers into calibrated uncertainty.

Evidence: `e5_interval.json`, `e5_interval_strict.json`, `e5b_rate_calibration.json`.
Commands: `python -m src.t105.e5_interval`; `python -m src.t105.e5_interval --strict-sign`;
`python -m src.t105.e5b_rate_calibration`.

## Claim 7 — A binding policy decides what to acquire and when to stop

**Claim.** On 1,407 natural tables, a header-first / labels-only-if-informative policy
matches the oracle's success and near-oracle cost for every operation: 96–98% label
acquisition for row-cell, 0% for order statistics/aggregates, saving ~27 binding units per
case versus "both always" with no accuracy change.

Evidence: `e6_summary.json`, 33,773 cases. Command:
`python -m src.t105.e6_binding_policy --limit 4000 --max-tables 1500`.

**Capstone.** With header and labels hidden and 50% of values observed, value-only
acquisition succeeds on 1.6%; AIRA matches binding-first success (lookup .398 vs .404,
compare .463 vs .466) at 5–25% lower cost (30.4 vs 31.7; 25.6 vs 34.1); buying all values
raises success to .433/.558 at 3–4x cost. Evidence: `e20_capstone_summary.json`. Command:
`python -m src.t105.e20_capstone --max-tables 600 --seeds 2`.

## Claim 8 — Natural evidence (inherited from T104)

**Claim.** The framework has large natural advantages where the support is verifiable:
financial ratios 24/25 (96%) vs 7–13% for the reader; PubTables order statistics 23/30
(76.7%) vs 3.6%; column sums with closure 4/4 answered at 100% precision (10% coverage).
Row-cell: the parsed 7/46 (POTATR) is a **benchmark-version artifact**. The PubTables-QA
annotations and released page images share one pagination; the PMC OA PDFs used by T104
share another. On the released QA images, a schema-guided Qwen2.5-VL-3B extracts the two
named values and the operation is computed: **18/46 full page (39.1%, CI [25.5,53.2])** and
20/46 with the gold table crop; full page beats the parsed 7/46 by +23.9 points (14/3,
p=.013) and exceeds the 15/46 gold-cell annotation ceiling. The gold-cell ceiling was
annotation coverage, not a task limit. Evidence: `e21_analysis.json`,
`e21_vlm_fullpage.json`, `e21_vlm_crop.json`.

**Learned necessary evidence.** A content-free predictor over question + table labels
separates support from other cells with AUC .9988 (synthetic held-out) and .8868 (natural E33
support/control cells). It ranks/verifies evidence; it does not replace the reader (E27).
Evidence: `e34_necessary_cells.json`.

**Two-view certificate.** Running the reader on the full pages and the table crop, the two
answers agree on 17/46; among agreeing answers precision is 76.5% [53.3,94.4] versus 39.1%
for always answering. At 50% coverage precision is 65.2%. Evidence: `e22_two_view.json`.

**Multi-view consensus.** Three views (3B full, 3B crop, 8B crop) reach 39.1/43.5/47.8%
individually; a 2-of-3 majority answers 23/46 (50% coverage) at 82.6% precision, and
unanimous 3-of-3 answers 12/46 at 83.3%. A learned certificate over agreement features
predicts correctness with leave-one-document-out AUC .8705 and reaches 84.6% at 28%
coverage. Adding a higher-resolution 8B view (900 px) gives the best single reader (25/46,
54.3%); 3-of-4 agreement answers 19/46 at 89.5% precision and 2-of-4 answers 36/46 at 72.2%.
Evidence: `e24_consensus.json`, `e28_learned_certificate.json`,
`e31_consensus4.json`. Natural counterfactual deletion: masking the support cells changes
the answer 20/20 and destroys accuracy, while control masking changes 8/20 and leaves 70%
accuracy; two-view agreement abstains more under support deletion (75% vs 55%) but agrees
wrongly in 5/20, so it is a heuristic, not a sound certificate. Evidence: `e33_8b.json`,
`e33_3b.json`. A sequential policy (two 3B views, then 8B-900 on disagreement, then
8B-700 if still split) matches the all-four plurality (78.3% coverage, 72.2% precision) with
3.09 instead of 4 views. Evidence: `e32_sequential.json`. T104's 13/46 (28.3%) learned
transfer is value accuracy through the parsed grid, not selection accuracy: on the 20
questions with a clean gold operation the learned model selects all roles exactly in 13/20
(65%) and tolerantly in 15/20 (75%), and with the gold cell interface it reaches the 15/46
gold-cell ceiling. The earlier interface diagnosis (E8c/E8d) was on the mismatched PMC PDFs; the fix is the
benchmark's own page images (E21), not more role training.

Paired comparisons with document-clustered intervals: order statistics +.786 [.556, .941]
(22/0, p<1e-4), financial ratios +.867 [.600, 1.000] (13/0, p=.00024), row-cell +.353
[-.071, .667] (7/1, p=.070). Evidence: `natural_paired.json`, `research/results/T104/*`,
`T104_paper_claims.md`. T105 E8 (46 natural
row-cell questions, POTATR re-parse) is a pilot; it is not a headline until the parse and
binding policy are validated.

## Claim 9 — Necessity is not decision value

**Claim.** On natural tables, belonging to the operation's typed support (necessity) does
not mean that revealing the artifact can change the answer (decision value). For
order-statistic columns every cell is necessary, but only **3.8%** are pivotal under
single-cell deletion; for sums 96.5% are pivotal. A sound content-free test cannot exploit
the difference: without a bound it flags 100% of necessary cells, and even an oracle column
bound keeps 98.7–100% for top-2/ratio. Only max−min becomes sparse (3.2% with an oracle
bound). An empirical bound prunes 15% but misses 16% of real changes.

Evidence: `e35_decision_value.json` (27 order questions / 1,322 cells; 28 sum questions /
2,029 cells). Command: `python -m src.t105.e35_decision_value`.

**Proposition (no free pruning).** For top-k and unbounded sums, `V(a|O)=1` for every
unobserved artifact whenever the answer is not already determined, so the sound predicate is
constant and no content-free rule can prune. For max/min/range with a known bound and for
support-local operations, `V` is computable and prunes. This is the theoretical form of the
E35 measurement.

## Claim 10 — Cross-column dependencies rank, but do not certify

**Claim.** Hiding the target column and using only the other columns of the same row,
leave-one-document-out argmax AUC is .688 (position-only .599); the first pivotal row appears
at rank fraction 33.5% (top-2: 25.1%). A tie-aware acquisition simulation (E45) gives mean
reads .335 for argmax (random .422, position .633) and .516 for top-2 (random .638); the
model is best at every budget, but 50%-budget argmax accuracy ties random (.68). The signal
is real but modest, and it cannot prove an unread row is non-pivotal; the oracle rank
fraction is 2.7%.

Evidence: `e36_dependency_value.json`, `e45_order_acquisition.json` (25 questions / 1,318
rows). Commands: `python -m src.t105.e36_dependency_value`; `python -m
src.t105.e45_order_acquisition`.

## Claim 11 — Cell-level necessity selection fails end-to-end

**Claim.** The E34 content-free support predictor does not yield a viable acquisition
decision on the 46 natural row-cell questions. Top-2 recovers both support cells in 15/41
questions; with a **perfect reader** on the selected cells it answers 10/41 (24.4%), below
the full-page reader's 18/46 (39.1%). The oracle selection inside the same annotation pool
answers 12/41 (29.3%), so the interface, not only the ranker, limits the pipeline. Per-cell
AUC does not imply top-k decision value.

Evidence: `e37_selection_ceiling.json`. Command: `python -m
src.t105.e37_selection_ceiling`.

## Claim 12 — The general reader fails; schema and execution are the lever

**Claim.** With the same Qwen2.5-VL-3B and the same page images, a general answer prompt
(no schema, no executor) scores row-cell 4/46 (.087), order statistics 1/30 (.033), sums
0/40 (.000). The schema-guided/parsed arms score 18/46, 21/30 and 10/40. Removing the typed
operation drops the same reader by 25–67 points.

Evidence: `e39_general_reader.json`; arms `e21_vlm_fullpage.json`,
`e29_mineru_order.json`, `e30_mineru_sum.json`. Command: `python -m
src.t105.e39_general_reader --families rowcell,order,sum`.

## Claim 13 — The obligation compiler scales, with a binding boundary

**Claim.** On all 83 MMLongBench-Doc 10-K questions (8 companies), a company-independent
obligation library answers 49 (59.0%) and agrees exactly on 39/49 (79.6%; 40/49 within 4×
rounding). The split is 24/25 (96.0%) on the pre-registered T104 questions and 15/24 (62.5%)
on the 24 new questions. The 10 misses are binding/definition ambiguity: 5 Costco debt questions use a
benchmark definition not on the balance sheet, 2 Netflix advertising questions use a
definition other than the "Marketing" line, 1 Amazon DPO and 1 Adobe ROA are rounding/
average conventions, and 1 Costco buyback differs by one unit. The T104 96% was a curated
25-question subset; the full set exposes the `R_bind` boundary.

**T106 correction.** Only the 25 pre-registered questions are confirmatory (24/25). The 58
other questions were used to specify the added templates, so 49/83 and 15/24 are in-sample.
The original T104 library (no `EXTRA`, no question-aware grounding) answers only 2/58 of the
others (1 correct); the added hand templates account for the rest. Do not present 59.0% or
15/24 as held-out scaling.

Evidence: `e40_fin_scale.json`; corrected split `research/results/T106/t105_reaudit.json`.
Command: `python -m src.t105.e40_fin_scale`; `python -m src.t106.e1_t105_reaudit`.

## Claim 14 — Matched evidence: composition, not acquisition

**Claim.** Giving the general 3B reader exactly the statement pages the compiler used, on
the same 49 questions, yields 7/49 (14.3%) versus the compiler's 39/49 (79.6%). An 8B
reader yields 10/49 (20.4%), and giving the 3B reader the **native text layer** of the same
pages yields 8/49 (16.3%), so the gap is neither scale nor modality. The VLM also cannot replace the parser for column extraction: asked to
list the column itself, it lists any values on 6/10 order and 3/10 sum questions and answers
0/10 in both, versus the parser's 21/30 and 10/40. The +65 point gap is the typed obligation,
question-aware role grounding and programmatic composition, not page selection or text
access.

Evidence: `e41_fin_vlm_summary.json`, `e44_text_reader_summary.json`,
`e43_vlm_column_summary.json`. Commands: `python -m src.t105.e41_fin_vlm --device cuda:1`;
`python -m src.t105.e44_text_reader --device cuda:0`; `python -m src.t105.e43_vlm_column
--device cuda:1`.

## Claim 15 — A regime-routed policy matches the best arm

**Claim.** A question-text router (96.6% on 116 numeric PubTables questions) selecting the
regime's arm scores 49/116 (42.2%) versus 5/116 (4.3%) for the general reader, at 0.40 3B
calls + 0.60 parses per question versus 1.0 3B call. Document-clustered (48 docs): policy
[31.7, 52.8], general [0.9, 8.8], paired delta +37.9 pp [26.1, 49.0], 45 wins / 1 loss. It
matches the best per-family arm on every family; no fixed arm does. A softmax router on
hashed n-grams, trained leave-one-document-out, also reaches 96.6% (112/116), so the numeric
routing layer is learnable; the open problem is free-form/semantic compilation.

Evidence: `e42_regime_policy.json`. Command: `python -m src.t105.e42_regime_policy`.

## Claim 16 — Evidence-space scaling: directional, not yet significant

**Claim.** Adding same-document distractor pages to the 46 row-cell questions changes
accuracy 34.8 (K=0) → 28.3 → 26.1 → 26.1 (K=8) → **17.4 (K=16)** → **15.2% (K=24)**. The
low doses are individually non-significant; at 18–26 pages the document-clustered CI
excludes zero, the paired outcomes are 0 wins / 8 losses (K=16, −17.4 pp) and 0/9 (K=24,
−19.6 pp), and a paired permutation Page test for an ordered alternative gives p≈1e-4. The
advantage of targeted reading therefore has a **threshold between ten and eighteen pages**.

**Hard distractors.** Sampling from the document's table/evidence pages instead of random
pages is mixed: at K=8 hard is worse (.174 vs .261; 1/5), at K=16 hard is better (.217 vs
.174; 2/0). Related pages are not pure noise; the threshold is about unrelated context.

Evidence: `e38_context_scaling.json`, `e38_context_hi.json`, `e38_trend.json`,
`e38_hard.json`, `e38_hard_analysis.json`. Commands: `python -m
src.t105.e38_context_scaling --ks 0,2,4,8 --device cuda:0`; `--ks 16,24 --out
e38_context_hi`; `--hard --ks 8,16 --out e38_hard`; `python -m src.t105.e38_trend`;
`python -m src.t105.e38_hard_analysis`.

## Claim 17 — Semantic page influence is a reader-capability boundary

**Claim.** Page-level decision value is measurable on general documents only when the base
reader is stable. On 20 random MMLongBench questions, the 3B/8B readers are 8/20 and 7/20
correct; gold-page removal changes the answer 16/20 and 15/20 times, but 14/16 and 13/15 of
those changes occur on base-wrong questions. On the 28-question judged lookup sample (8B
base 12/28 correct), gold-page removal changes a **base-correct** answer **8/14** times,
while non-gold addition changes **1/12** (Fisher p=.0145). Adding 30 cross-task questions
(count/enumerate/compare/derive) and combining gives **58 questions, base 19/58**:
gold-page removal changes **23/31** base-correct answers (74.2%), non-gold addition changes
**3/19** (15.8%), Fisher **p=.0001**. By task: derive 20/20, count 16/22, compare 6/10,
enumerate 9/11. Gold pages are decision-relevant across task types, non-gold pages mostly
inert. The semantic boundary is reader capability, not the concept: base accuracy is 32.8%,
but the direction and significance hold on a cross-task sample.

Evidence: `e47_semantic_influence*.json`, `e48_lookup_influence*.json`,
`e49_lookup_large*.json`, `e53_semantic_large*.json`, judge files. Commands:
`python -m src.t105.e47_semantic_influence --n 20`; `python -m
src.t105.e48_lookup_influence --load-bits 8`; `python -m src.t105.e49_lookup_large
--load-bits 8`; `python -m src.t105.e53_semantic_large --load-bits 8`; analyses after the
gpt-6-luna judge.

## Claim 18 — DocLens is the stronger general semantic baseline

**Claim.** On exactly the 160 MMLongBench-Doc dev questions used by T049's adapted DocLens
(Qwen3.5-9B, standing gpt-6-luna judge), DocLens answers **112/160 (70.0%)**. Our general
ColPali-top-2/top-4 policy with a 3B reader answers **50/152 (32.9%)**; the agreement gate
covers 63.2% at 45.8% precision; paired 4 wins / 66 losses, −38.7 pp [−50.0,−31.6]. On a
40-question 8B subset, ours is 19/38 (50.0%) vs DocLens 25/38 (65.8%; −16.7 pp [−32.4, 0]);
scale narrows but does not close the gap. The full 160-question 8B arm was stopped at
100/160 (shared-GPU throughput). DocLens is the stronger general semantic system. The
decision-value layer is therefore **not a general-QA replacement**; its contribution is scoped
to typed questions (financial 10-K, tables) where the operation and obligation are
verifiable. On semantic questions the correct action is to defer to DocLens or abstain.

Evidence: `e50_doclens_compare_3b.json`, `e50_doclens_judge_3b.jsonl`,
`e50_doclens_analysis_3b.json`; DocLens labels `research/results/T049/judgments.jsonl`.
Commands: `python -m src.t105.e50_doclens_compare`; standing evaluator; `python -m
src.t105.e50_analysis`.

## Claim 19 — Typed head-to-head: compiler beats a DocLens-style sampler/adjudicator

**Claim.** On the 25 T104 financial questions, with the compiler's statement pages and the
standing judge, a DocLens-style pipeline (4 samples at temperature .7 + temperature-0
adjudication, Qwen3-VL-8B 8-bit) answers **3/25 (12.0%)**, versus the compiler's **24/25
(96.0%)**. The baseline's failures are grounding (wrong line/year/unit), not arithmetic;
all four samples often share the same mis-grounding, so adjudication cannot repair it. This
is the fair typed head-to-head; combined with E50 (DocLens wins general semantic QA,
112/160 vs 32.9%), it shows the two systems are complementary: DocLens for semantic
navigation, the typed compiler for verifiable operations.

Evidence: `e51_fin_doclens_style.json`, `e51_fin_doclens_style_judge_resolved.jsonl`.
Command: `python -m src.t105.e51_fin_doclens_style --load-bits 8 --samples 4
--max-new-tokens 64` + standing judge after `fin_to_eval.resolve`.

## Claim 20 — Hybrid composition improves a mixed benchmark

**Claim.** On a mixed 185-question set (160 general MMLongBench-Doc dev + 25 financial T104
questions), a doc+keyword router (10-K + ratio vocabulary → compiler; else DocLens) answers
**135/185 (73.0%)** versus **115/185 (62.2%)** for DocLens-style alone; the oracle router is
**136/185 (73.5%)**. The router sends 25/25 financial questions to the compiler and only
2/160 general questions to it; the +10.8-point gain comes from the 21 financial questions the
semantic arm misses. Caveat: the financial semantic arm is the DocLens-style
sampler/adjudicator, not the full DocLens (local vLLM/GLIBC blocked a full run), so the gain
is conditional on this proxy.

Evidence: `e52_hybrid_router.json`; inputs `research/results/T049/judgments.jsonl`,
`e51_fin_doclens_style_judge_resolved.jsonl`, `fin_*_gpt6luna.jsonl`. Command: `python -m
src.t105.e52_hybrid_router`.

## Claim 21 — Constrained compiler layers are learnable

**Claim.** On the 25 T104 financial questions, an 8B text-only selector given the closed
template library (name + formula) matches the hand regex selection on **23/25 (92.0%)**;
execution is the deterministic hand compiler (24/25). T104's free-form compiler, which must
invent the formula and operands, is **8/21 (38.1%)**. Together with E46's 96.6% numeric
operation router, this shows the constrained compiler layers (operation routing, template
selection) are learnable; the open problem is unconstrained formula invention.

Evidence: `e54_template_selector.json`. Command: `python -m
src.t105.e54_template_selector --load-bits 8` (see report for model path).

## Claim 22 — Semantic page influence is largely relevance

**Claim.** On 151 counterfactual page operations (54 questions, 40 documents), a cheap
pre-read predictor (ColPali rank, page position/document length, drop/add, answer shape, task)
reaches AUC **.773** versus **.745** for ColPali rank alone; the gold-page indicator ceiling
is .771. Within operation type, ColPali rank is as good or better (drop .678 vs .656; add
.602 vs .505). Page-level semantic influence is largely explained by retrieval relevance plus
operation type, unlike the typed case where necessity is universal and decision value sparse.
This is the semantic boundary of the account.

Evidence: `e56_page_influence_predictor.json`; inputs `e49_lookup_large.json`,
`e53_semantic_large.json`. Command: `python -m src.t105.e56_page_influence_predictor`.

## Claim 23 — A cheap page preview does not beat relevance before reading

**Claim.** Given a 300-px preview of an unread page and the provisional answer, Qwen3-VL-8B
predicts whether the page will change the answer at AUC **.552** on 54 add-page
counterfactuals, below ColPali rank **.616**; it predicts change on 9.3% of pages while
25.9% change the answer. At this scale, semantic page-level decision value is **not
identifiable before reading** better than relevance. This is the semantic counterpart of
the typed result: typed decision value is computable and sparse; semantic influence is not,
and relevance is the best available proxy.

Evidence: `e57_page_preview.json`; inputs `e49_lookup_large.json`,
`e53_semantic_large.json`. Command: `python -m src.t105.e57_page_preview --load-bits 8
--width 300`.

## Claim 24 — Selective semantic QA is possible but modest

**Claim.** On all 160 MMLongBench dev questions, a leave-one-document-out certificate
over cross-system agreement (DocLens vs our reader), question group and answer shape reaches
**90.6% precision at 20% coverage** and **78.8% at 50%**, versus **70.0%** for
always-DocLens. The gain is modest and concentrated in easy groups; the learned ranking's
AUC is .654. It gives AIRA-H's semantic arm a risk–coverage option, but it does not close the
general-QA gap.

**T106 correction.** The earlier 153-question sample was a `(doc_id, question)` join
collision; `sample_id` recovers 160. The earlier “87.1% vs 73.2%” and the tautological
“always-DocLens on the same subset” column are superseded by the full-denominator numbers
above, with random-subset and document-clustered baselines.

Evidence: `e58_selective_doclens.json`; corrected
`research/results/T106/t105_reaudit.json`. Command: `python -m src.t105.e58_selective_doclens`;
`python -m src.t106.e1_t105_reaudit`.

## Claim 25 — AIRA-H covers three families / two datasets

**Claim.** On a 301-question union (160 MMLongBench general + 25 financial 10-K + 116
PubTables tables), AIRA-H routes each family to its arm and answers **185/301 (61.5%)**;
the best single-system union answers **120/301 (39.9%)**, the general reader 55/301 (18.3%),
and typed-only 73/301 (24.3%). Each baseline is undefined on at least one family and is
scored 0 there, so this is a coverage/composition result, not a like-for-like SOTA; the
per-family head-to-heads (70% general DocLens, 96% compiler, 42.2% regime) are the fair
comparisons. AIRA-H is the only system that covers all three families.

Evidence: `e59_three_family.json`; inputs T049 judgments, T104 financial judges,
`e42_regime_policy.json`, `e39_general_reader.json`. Command: `python -m
src.t105.e59_three_family`.

## Claim 26 — A closed vocabulary does not fix the learned compiler

**Claim.** Giving Qwen3-VL-8B (8-bit, text-only) the statement's own line-item vocabulary and
values, and asking it to choose operands and a formula, answers only **2/25 (8.0%)** on the
T104 financial questions (14/25 executable, precision 14.3%), below T104's free-form 8/21
(38.1%) and far below the hand library 24/25 (96.0%). The model still chooses wrong
operands/formulas when labels cannot be invented (fixed-asset turnover 25.65 vs 24.26;
gross-profit/assets 0.168 vs 0.627). The learnable compiler component is template
**selection** (E54, 92%), not formula generation; the hand library's exact grounding is the
lever. Free-form compilation remains open.

Evidence: `e60_closed_vocab_compiler.json`. Command: `python -m
src.t105.e60_closed_vocab_compiler --load-bits 8`.

## Claim 27 — Full DocLens phase-2 (3B) on the financial 25

**Claim.** The official DocLens phase-2 pipeline (Qwen2.5-VL-3B, 2 answer candidates +
adjudicator, the compiler's statement pages) completes all 25 T104 financial questions in
5:21 and answers **0/25** under the standing judge; the 8B DocLens-style proxy is 3/25; the
obligation compiler is 24/25. The 3B predictions are wrong or "Not answerable" (sales/working
capital 2.47 vs 3.56; current ratio 3.02 vs 2.72; sales/equity 0.055 vs 3.049). The 9B full
run is blocked by the local vLLM/GLIBC environment, but this completed official pipeline
confirms the typed gap.

Evidence: `e61_doclens_3b_toeval.jsonl`, `e61_doclens_3b_judge.jsonl`, DocLens result
`1221_0346_fin25_phase2_3b.json`. Command: 3B OpenAI server + DocLens `main.py --phase_name
phase2 --phase2_candidate_num 2`; standing judge.

## Claim 28 — Cheap page text adds little to pre-read influence

**Claim.** Adding native page-text features (question-page token overlap, page length,
numeric/table words) to the pre-read predictor gives AUC **.777** on 151 counterfactual
operations versus **.745** for ColPali rank alone; it helps the drop case (.693 vs .678) but
hurts the add case (.571 vs .602). The gain is marginal and does not change the conclusion:
cheap text, like a VLM thumbnail preview (E57, .552 vs .616), does not materially beat
relevance for pre-read page influence at this scale. Semantic page decision value is a
reader-capability boundary.

Evidence: `e63_text_influence.json`; inputs `e49_lookup_large.json`,
`e53_semantic_large.json`, `page_text.jsonl`. Command: `python -m
src.t105.e63_text_influence`.

## Claim 29 — Same-backbone 9B does not close the typed gap

**Claim.** Qwen3.5-9B—the same backbone DocLens uses—run as a text reader on the compiler's
statement pages answers **11/25 (44.0%)** on the T104 financial questions (6/6 single-page,
7/19 multi-page), versus the compiler's **24/25 (96.0%)**. The 9B reader is stronger than the
3B/8B readers but still 52 points below the compiler, so the typed gain is not a model-scale
artifact: it is the obligation schema, question-aware grounding and programmatic composition.

Evidence: `e64_9b_text_fin.json`, `e64_9b_text_fin_judge.jsonl`. Command: `python -m
src.t105.e64_9b_text_fin --load-bits 8 --device cuda:1`; standing judge after
`fin_to_eval.resolve`.

## Threats to validity

- Controlled deletion is uniform at the cell level; natural missingness is page/part-level
  and parser-corrupted. E1–E9 isolate mechanisms, not end-to-end accuracy.
- The executor is perfect; no reader error. The financial and PubTables natural results use
  real readers/parsers, so they carry the end-to-end evidence.
- E2/E6 use exact/alias matching, not an LLM binder. The natural binding result may be
  optimistic or pessimistic depending on the binder; E8 is the pilot.
- E5 sum coverage is .856 vs the .90 target; do not claim calibrated sums until fixed.
- E7 AUC .649 is partial identifiability on synthetic deletion, not a guarantee on natural
  order-statistic questions.
- The template/operation compiler for arbitrary natural questions is still hand-designed
  for financial ratios and table operations; free-form compilation is 8/21 in T104.

## Paper sketch

**Title.** What Would Change the Answer? Influence-Identifiable Evidence Acquisition for
Long-Document Reasoning.

**Contributions.**
1. The answer-support / certificate-support distinction, the sensitivity law
   `1-(1-r)^k`, and the **necessity ≠ decision value** separation (E35): every cell can be
   necessary while few are pivotal, and the sound test cannot prune order statistics.
2. The influence-identifiability regimes and their **soundness boundary**: support-local and
   closed-mass operations are certifiable; order statistics are rankable (cross-column
   dependency AUC .688) but not certifiable; mass operations are diffuse; binding-limited
   operations are limited by role grounding, not value acquisition.
3. AIRA, a regime-aware acquisition and answering policy that routes a question to schema
   acquisition, parsed-column execution with closure/interval, ranked acquisition with a
   risk certificate, or abstention, and merges evidence only into named roles.
4. Mechanism evidence that row-cell failures are binding failures, that cell-level necessity
   selection loses to full-page reading even with a perfect reader (E37), and that
   unconditional acquisition harms through binding competition.
5. Natural evidence: a regime-routed policy at 49/116 (42.2%) vs 5/116 (4.3%) for the same
   general reader (E42); a matched-evidence financial compiler at 39/49 (79.6%) vs 7/49
   (14.3%) for the VLM on the same pages (E41); a 59%-coverage, 80%-precision scale-up to
   all 83 10-K questions (E40); plus the boundary on general semantic missingness and the
   non-significant evidence-space scaling at 10 pages (E38).

**What is still missing for submission.**
- The high-dose evidence-space result (K=16,24) to decide whether targeted reading's
  advantage emerges at genuinely long contexts.
- A learned operation/obligation compiler for free-form questions (T104's open problem);
  the current router is keyword-based and scoped to numeric questions.
- Fix the sum interval undercoverage at high missingness (E5) and report it as the
  calibrated-output boundary.
- A stronger agentic baseline with a scratchpad/tool loop; E39/E41 use a single general
  answer prompt, not a multi-step agent.
- General long-document QA (MMLongBench non-financial) remains a boundary: retrieval and
  sufficiency heuristics, not a sound decision-value test.